"""LoCoMo: question answering over very long two-person conversations.

    python -m eval.benchmarks.locomo                          # MemDream, all 10 conversations
    python -m eval.benchmarks.locomo --conversations 0 --max-questions 40   # a cheap pilot
    python -m eval.benchmarks.locomo --system rag             # baseline: vector search over raw turns
    python -m eval.benchmarks.locomo --system full-context    # baseline: whole conversation in the prompt

Dataset: Maharana et al., "Evaluating Very Long-Term Conversational Memory of
LLM Agents" (ACL 2024), https://github.com/snap-research/locomo. Ten
conversations, ~5.9k turns, 1,986 questions. Category 5 (adversarial, unanswerable)
is excluded, as is standard, leaving 1,540.

How MemDream is fed: each speaker gets their own memory scope. Every turn goes
through `add()` for the speaker who said it, with the session's date as the
timestamp and the other speaker's preceding line as context. At question time
both speakers' memories are searched and given to the fixed answer model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.benchmarks.common import (
    DATA_DIR,
    Models,
    OutOfCredit,
    Timer,
    f1,
    guarded,
    load_openai_key,
    percentile,
)

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}

#: The one benchmark-specific setting: MemDream's `{domain}` sentence, which a
#: user is expected to write for their product. Recorded in every report.
DOMAIN = (
    " The user is chatting with a close friend about their life. Also remember"
    " events and experiences with their date (what happened, when, with whom),"
    " and what the user says about family, friends, work, hobbies, pets and plans."
)


# --- dataset ------------------------------------------------------------------- #


def load(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or DATA_DIR / "locomo10.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading LoCoMo to {path}", file=sys.stderr)
        urllib.request.urlretrieve(URL, path)  # noqa: S310 - fixed https URL
    return json.loads(path.read_text(encoding="utf-8"))


def parse_date(text: str) -> datetime:
    return datetime.strptime(text.strip(), "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)


def sessions(sample: dict[str, Any]) -> list[tuple[datetime, list[dict[str, Any]]]]:
    conv = sample["conversation"]
    numbers = sorted(
        int(key.split("_")[1]) for key, value in conv.items()
        if key.startswith("session_") and isinstance(value, list) and value
    )
    return [(parse_date(conv[f"session_{n}_date_time"]), conv[f"session_{n}"]) for n in numbers]


def turn_text(turn: dict[str, Any]) -> str:
    text = turn.get("text", "").strip()
    if turn.get("blip_caption"):
        text += f" [shares a photo: {turn['blip_caption']}]"
    return text


def questions(sample: dict[str, Any]) -> list[dict[str, Any]]:
    return [q for q in sample["qa"] if q.get("category") in CATEGORIES and "answer" in q]


def day(when: datetime | None) -> str:
    return when.strftime("%d %B %Y").lstrip("0") if when else ""


# --- systems -------------------------------------------------------------------- #


class MemDreamSystem:
    name = "memdream"

    def __init__(self, args: argparse.Namespace, models: Models) -> None:
        from memdream import AsyncMemDream

        self.models = models
        self.k = args.k
        self.mem = AsyncMemDream(
            prompts=str(Path(__file__).resolve().parents[2] / "prompts"),
            llm=f"openai:{args.memory_model}",
            embeddings="openai:text-embedding-3-small",
            database=args.database,
            vector=args.vector,
            domain=DOMAIN,
            auto_dream=args.auto_dream,
        )
        self.actions: Counter = Counter()
        self.errors = 0
        self.add_ms: list[float] = []
        self.search_ms: list[float] = []
        self.scopes: list[str] = []
        self.reuse = args.reuse

    @staticmethod
    def scope(sample: dict[str, Any], speaker: str) -> str:
        return f"{sample['sample_id']}::{speaker}"

    async def _ingest_speaker(self, sample: dict[str, Any], speaker: str) -> None:
        user_id = self.scope(sample, speaker)
        self.scopes.append(user_id)
        for when, turns in sessions(sample):
            previous: dict[str, Any] | None = None
            for turn in turns:
                if turn["speaker"] == speaker:
                    text = turn_text(turn)
                    if previous is not None and previous["speaker"] != speaker:
                        message = (f'{previous["speaker"]} said: "{turn_text(previous)}"\n'
                                   f'{speaker} (the user) replied: "{text}"')
                    else:
                        message = f'{speaker} (the user) said: "{text}"'
                    try:
                        with Timer() as timer:
                            result = await self.mem.add(message[:20000], timestamp=when,
                                                        user_id=user_id)
                        self.add_ms.append(timer.ms)
                        for decision in result.results or []:
                            self.actions[decision.action] += 1
                        if not result.results:
                            self.actions["NOTHING_EXTRACTED"] += 1
                    except Exception as exc:  # noqa: BLE001 - one bad turn must not end a paid run
                        self.errors += 1
                        print(f"  add failed ({user_id}): {str(exc)[:160]}", file=sys.stderr)
                previous = turn

    async def ingest(self, samples: list[dict[str, Any]]) -> None:
        await self.mem.start()
        if self.reuse:
            self.scopes = [self.scope(s, s["conversation"][who]) for s in samples
                           for who in ("speaker_a", "speaker_b")]
            return
        jobs = []
        for sample in samples:
            for speaker in (sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]):
                jobs.append(self._ingest_speaker(sample, speaker))
        await asyncio.gather(*jobs)

    async def context(self, sample: dict[str, Any], question: str) -> str:
        blocks = []
        for speaker in (sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]):
            with Timer() as timer:
                found = await self.mem.search(question, limit=self.k,
                                              user_id=self.scope(sample, speaker))
            self.search_ms.append(timer.ms)
            lines = []
            for memory in found:
                when = memory.valid_from or memory.created_at
                status = "" if memory.status == "active" else f" (no longer current: {memory.status})"
                lines.append(f"- [{day(when)}] {memory.content}{status}")
            blocks.append(f"Memories about {speaker} (\"User\" means {speaker}):\n"
                          + ("\n".join(lines) or "- (none)"))
        return "\n\n".join(blocks)

    async def report(self) -> dict[str, Any]:
        tokens = {"inputTokens": 0, "outputTokens": 0, "estimatedCost": 0.0}
        counts: Counter = Counter()
        for user_id in self.scopes:
            stats = await self.mem.stats(user_id=user_id)
            totals = stats.get("tokens", {}).get("totals", {})
            for key in tokens:
                tokens[key] += totals.get(key, 0) or 0
            for status, n in (stats.get("counts") or {}).items():
                if isinstance(n, int):
                    counts[status] += n
        await self.mem.close()
        return {
            "decisions": dict(self.actions),
            "memoryCounts": dict(counts),
            "addErrors": self.errors,
            "memoryTokens": tokens,
            "addLatencyMs": {"p50": round(percentile(self.add_ms, .5)),
                             "p95": round(percentile(self.add_ms, .95))},
            "searchLatencyMs": {"p50": round(percentile(self.search_ms, .5)),
                                "p95": round(percentile(self.search_ms, .95))},
            "domainSentence": DOMAIN.strip(),
        }


class RagSystem:
    """Baseline: every raw turn embedded; top-k by cosine. No extraction, no decisions."""

    name = "rag"

    def __init__(self, args: argparse.Namespace, models: Models) -> None:
        self.models, self.k = models, args.k * 2
        self.index: dict[str, tuple[list[str], Any]] = {}
        self.search_ms: list[float] = []

    async def ingest(self, samples: list[dict[str, Any]]) -> None:
        import numpy as np

        for sample in samples:
            texts = [f"[{day(when)}] {turn['speaker']}: {turn_text(turn)}"
                     for when, turns in sessions(sample) for turn in turns]
            vectors = np.array(await self.models.embed(texts), dtype="float32")
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            self.index[sample["sample_id"]] = (texts, vectors)

    async def context(self, sample: dict[str, Any], question: str) -> str:
        import numpy as np

        with Timer() as timer:
            texts, vectors = self.index[sample["sample_id"]]
            query = np.array((await self.models.embed([question]))[0], dtype="float32")
            scores = vectors @ (query / np.linalg.norm(query))
            top = np.argsort(-scores)[: self.k]
        self.search_ms.append(timer.ms)
        return "Relevant lines from the conversation:\n" + "\n".join(texts[i] for i in sorted(top))

    async def report(self) -> dict[str, Any]:
        return {"retrievedLines": self.k,
                "searchLatencyMs": {"p50": round(percentile(self.search_ms, .5)),
                                    "p95": round(percentile(self.search_ms, .95))}}


class FullContextSystem:
    """Reference: the entire conversation in the prompt. The ceiling most memory
    systems try to approach at a fraction of the tokens."""

    name = "full-context"

    def __init__(self, args: argparse.Namespace, models: Models) -> None:
        self.models = models
        self.text: dict[str, str] = {}

    async def ingest(self, samples: list[dict[str, Any]]) -> None:
        for sample in samples:
            parts = []
            for when, turns in sessions(sample):
                parts.append(f"\n[Conversation on {day(when)}]")
                parts.extend(f"{t['speaker']}: {turn_text(t)}" for t in turns)
            self.text[sample["sample_id"]] = "\n".join(parts)

    async def context(self, sample: dict[str, Any], question: str) -> str:
        return "The full conversation:" + self.text[sample["sample_id"]]

    async def report(self) -> dict[str, Any]:
        return {}


SYSTEMS = {s.name: s for s in (MemDreamSystem, RagSystem, FullContextSystem)}


# --- run -------------------------------------------------------------------------- #


async def run(args: argparse.Namespace) -> dict[str, Any]:
    load_openai_key()
    data = load()
    picked = [data[i] for i in args.conversations] if args.conversations else data
    models = Models(answer_model=args.answer_model, judge_model=args.judge_model,
                    concurrency=args.concurrency)
    await models.preflight()
    system = SYSTEMS[args.system](args, models)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.system
    rows_path = out_dir / f"locomo-{tag}.jsonl"

    started = time.perf_counter()
    turns = sum(len(t) for s in picked for _, t in sessions(s))
    print(f"[{tag}] ingesting {len(picked)} conversation(s), {turns} turns", file=sys.stderr)
    await system.ingest(picked)
    ingest_s = time.perf_counter() - started
    print(f"[{tag}] ingested in {ingest_s:.0f}s", file=sys.stderr)

    async def one(sample: dict[str, Any], qa: dict[str, Any]) -> dict[str, Any]:
        question, gold = qa["question"], str(qa["answer"])
        speakers = f'{sample["conversation"]["speaker_a"]} and {sample["conversation"]["speaker_b"]}'
        context = await system.context(sample, question)
        answer = await models.answer(question, context, speakers)
        correct = await models.judge(question, gold, answer)
        return {"sample": sample["sample_id"], "category": CATEGORIES[qa["category"]],
                "question": question, "gold": gold, "answer": answer, "correct": correct,
                "f1": round(f1(answer, gold), 4), "contextChars": len(context)}

    jobs = []
    for sample in picked:
        qs = questions(sample)
        if args.max_questions:
            qs = qs[: args.max_questions]
        jobs.extend(one(sample, qa) for qa in qs)

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    stopped = ""
    with rows_path.open("w", encoding="utf-8") as handle:
        try:
            for index, task in enumerate(asyncio.as_completed([guarded(j, errors) for j in jobs]), 1):
                row = await task
                if row is not None:
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                if index % 100 == 0:
                    print(f"[{tag}] answered {index}/{len(jobs)}", file=sys.stderr)
        except OutOfCredit as exc:
            stopped = f"stopped early, out of API credit: {exc}"
            print(f"[{tag}] {stopped}", file=sys.stderr)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)

    def score(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {"n": len(group),
                "j": round(100 * sum(r["correct"] for r in group) / len(group), 1) if group else 0,
                "f1": round(100 * sum(r["f1"] for r in group) / len(group), 1) if group else 0}

    summary = {
        "benchmark": "LoCoMo",
        "system": args.system,
        "tag": tag,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "conversations": [s["sample_id"] for s in picked],
        "memoryModel": args.memory_model if args.system == "memdream" else None,
        "answerModel": args.answer_model,
        "judgeModel": args.judge_model,
        "k": args.k,
        "autoDream": args.auto_dream if args.system == "memdream" else None,
        "complete": not stopped and not errors and len(rows) == len(jobs),
        "questionsPlanned": len(jobs),
        "questionErrors": len(errors),
        "stopped": stopped or None,
        "overall": score(rows),
        "byCategory": {name: score(by_cat[name]) for name in CATEGORIES.values() if by_cat[name]},
        "meanContextChars": round(sum(r["contextChars"] for r in rows) / max(1, len(rows))),
        "ingestSeconds": round(ingest_s),
        "totalSeconds": round(time.perf_counter() - started),
        "answerAndJudgeUsage": models.usage.as_dict(),
        "system_details": await system.report(),
    }
    (out_dir / f"locomo-{tag}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    return summary


def print_summary(s: dict[str, Any]) -> None:
    print(f"\nLoCoMo · {s['tag']} · {len(s['conversations'])} conversation(s) · {s['overall']['n']} questions")
    print(f"{'category':<14}{'n':>6}{'J':>8}{'F1':>8}")
    for name, sc in s["byCategory"].items():
        print(f"{name:<14}{sc['n']:>6}{sc['j']:>8}{sc['f1']:>8}")
    print(f"{'overall':<14}{s['overall']['n']:>6}{s['overall']['j']:>8}{s['overall']['f1']:>8}")
    print(f"mean context: {s['meanContextChars']} chars · ingest {s['ingestSeconds']}s · total {s['totalSeconds']}s")
    print(f"answer+judge cost: ${s['answerAndJudgeUsage']['estimatedCostUsd']}")
    details = s.get("system_details") or {}
    if "memoryTokens" in details:
        print(f"memory cost: ${details['memoryTokens']['estimatedCost']:.4f} · decisions {details['decisions']}"
              f" · add errors {details['addErrors']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the LoCoMo benchmark")
    parser.add_argument("--system", choices=sorted(SYSTEMS), default="memdream")
    parser.add_argument("--conversations", type=int, nargs="*", help="indices 0-9 (default: all)")
    parser.add_argument("--max-questions", type=int, default=0, help="per conversation, for pilots")
    parser.add_argument("--k", type=int, default=10, help="memories retrieved per speaker")
    parser.add_argument("--memory-model", default="gpt-4o-mini")
    parser.add_argument("--answer-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--no-auto-dream", dest="auto_dream", action="store_false")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--database", default="memory",
                        help='"memory", or a MongoDB/PostgreSQL URL so ingestion survives a crash')
    parser.add_argument("--vector", default="memory", help='"memory" or e.g. "faiss:./eval/state/x"')
    parser.add_argument("--reuse", action="store_true",
                        help="skip ingestion; answer from memories already in --database")
    parser.add_argument("--out", default="eval/results")
    parser.add_argument("--tag", help="name for the output files")
    args = parser.parse_args()
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
