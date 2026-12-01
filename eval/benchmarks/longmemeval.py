"""LongMemEval: long-term memory for chat assistants (Wu et al., ICLR 2025).

    python -m eval.benchmarks.longmemeval                       # MemDream, oracle split, 500 questions
    python -m eval.benchmarks.longmemeval --limit 30            # a cheap pilot
    python -m eval.benchmarks.longmemeval --types knowledge-update
    python -m eval.benchmarks.longmemeval --system full-context # reference: the sessions in the prompt

Split: `longmemeval_oracle.json` (from the cleaned release), where each question
comes with only the sessions that contain its evidence. That isolates what this
library is responsible for (what gets stored, how changes are handled, what is
recalled) from searching a 115k-token haystack. Scores are therefore not
comparable with LongMemEval-S numbers.

Protocol follows the paper: the question's date is given to the answer model,
abstention questions must be declined, and a gpt-4o judge uses a rule for each
question type. MemDream stores facts about the *user*, so the
single-session-assistant type (recalling what the assistant said) is outside its
design; it is reported, and an overall score without it is reported as well.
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
    guarded,
    load_openai_key,
    percentile,
)

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"

DOMAIN = (
    " The user is chatting with an AI assistant about their life, plans, purchases,"
    " work and hobbies. Also remember events with their date, and the numbers,"
    " names, places and changes the user mentions."
)

ANSWER_SYSTEM = """You are a personal assistant answering the user's question from memories of your past conversations with them.

- Each memory starts with the date of the conversation it came from. Use the current date to resolve relative times and to compute durations or orderings.
- A memory marked "no longer current" was later replaced by newer information. Use the newest information unless the question asks about the past.
- Answer concisely.
- If the memories do not contain the information needed, say that you don't know."""

_JUDGE_BASE = """You grade a model's answer to a question, given the correct answer.

Reply CORRECT if the response contains the correct answer, or is equivalent to it, or contains all the intermediate steps needed to reach it. Reply WRONG if it gives a different answer or only part of the required answer.{rule}

Reply with JSON only: {{"label": "CORRECT"}} or {{"label": "WRONG"}}."""

JUDGE_RULES = {
    "temporal-reasoning": " Do not penalise off-by-one errors in numbers of days, weeks or months.",
    "knowledge-update": " If the response mentions earlier information as well as the updated answer, it is CORRECT as long as the updated answer is the one required.",
    "single-session-preference": " The correct answer is a rubric describing the desired personalised response. It is CORRECT if the response recalls and uses the user's personal information as the rubric describes; it need not cover every point.",
    "abstention": " The question cannot be answered from the conversation. It is CORRECT only if the response says it does not know or that the information is not available.",
}


def judge_system(question_type: str, abstention: bool) -> str:
    rule = JUDGE_RULES["abstention"] if abstention else JUDGE_RULES.get(question_type, "")
    return _JUDGE_BASE.format(rule=rule)


def load(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or DATA_DIR / "longmemeval_oracle.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading LongMemEval (oracle) to {path}", file=sys.stderr)
        urllib.request.urlretrieve(URL, path)  # noqa: S310 - fixed https URL
    return json.loads(path.read_text(encoding="utf-8"))


def parse_date(text: str) -> datetime:
    return datetime.strptime(text.strip(), "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc)


def day(when: datetime | None) -> str:
    return when.strftime("%Y-%m-%d") if when else ""


def ordered_sessions(item: dict[str, Any]) -> list[tuple[datetime, list[dict[str, Any]]]]:
    pairs = [(parse_date(d), s) for d, s in zip(item["haystack_dates"], item["haystack_sessions"], strict=True)]
    return sorted(pairs, key=lambda pair: pair[0])


# --- systems ----------------------------------------------------------------------- #


class MemDreamSystem:
    name = "memdream"

    def __init__(self, args: argparse.Namespace, models: Models) -> None:
        from memdream import AsyncMemDream

        self.k = args.k
        self.gate = asyncio.Semaphore(args.ingest_concurrency)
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

    async def _ingest_item(self, item: dict[str, Any]) -> None:
        user_id = item["question_id"]
        self.scopes.append(user_id)
        async with self.gate:
            for when, turns in ordered_sessions(item):
                previous = ""
                for turn in turns:
                    if turn["role"] != "user":
                        previous = turn["content"]
                        continue
                    text = turn["content"].strip()
                    message = (f'(Context: the assistant had just said "{previous[:300]}")\n'
                               f'User: "{text}"') if previous else text
                    try:
                        with Timer() as timer:
                            result = await self.mem.add(message[:20000], timestamp=when,
                                                        user_id=user_id)
                        self.add_ms.append(timer.ms)
                        for decision in result.results or []:
                            self.actions[decision.action] += 1
                        if not result.results:
                            self.actions["NOTHING_EXTRACTED"] += 1
                    except Exception as exc:  # noqa: BLE001 - keep a paid run going
                        self.errors += 1
                        print(f"  add failed ({user_id}): {str(exc)[:160]}", file=sys.stderr)
                    previous = ""

    async def ingest(self, items: list[dict[str, Any]]) -> None:
        await self.mem.start()
        if self.reuse:
            self.scopes = [item["question_id"] for item in items]
            return
        done = 0

        async def tracked(item: dict[str, Any]) -> None:
            nonlocal done
            await self._ingest_item(item)
            done += 1
            if done % 50 == 0:
                print(f"  ingested {done}/{len(items)} questions' sessions", file=sys.stderr)

        await asyncio.gather(*(tracked(item) for item in items))

    async def context(self, item: dict[str, Any]) -> str:
        with Timer() as timer:
            found = await self.mem.search(item["question"], limit=self.k,
                                          user_id=item["question_id"])
        self.search_ms.append(timer.ms)
        lines = []
        for memory in found:
            when = memory.valid_from or memory.created_at
            status = "" if memory.status == "active" else " (no longer current)"
            lines.append(f"- [{day(when)}] {memory.content}{status}")
        return "Memories about the user:\n" + ("\n".join(lines) or "- (none)")

    async def report(self) -> dict[str, Any]:
        tokens = {"inputTokens": 0, "outputTokens": 0, "estimatedCost": 0.0}
        for user_id in self.scopes:
            totals = (await self.mem.stats(user_id=user_id)).get("tokens", {}).get("totals", {})
            for key in tokens:
                tokens[key] += totals.get(key, 0) or 0
        await self.mem.close()
        return {
            "decisions": dict(self.actions),
            "addErrors": self.errors,
            "memoryTokens": tokens,
            "addLatencyMs": {"p50": round(percentile(self.add_ms, .5)),
                             "p95": round(percentile(self.add_ms, .95))},
            "searchLatencyMs": {"p50": round(percentile(self.search_ms, .5)),
                                "p95": round(percentile(self.search_ms, .95))},
            "domainSentence": DOMAIN.strip(),
        }


class FullContextSystem:
    """Reference: the question's evidence sessions, whole, in the prompt."""

    name = "full-context"

    def __init__(self, args: argparse.Namespace, models: Models) -> None:
        pass

    async def ingest(self, items: list[dict[str, Any]]) -> None:
        return None

    async def context(self, item: dict[str, Any]) -> str:
        parts = []
        for when, turns in ordered_sessions(item):
            parts.append(f"\n[Conversation on {day(when)}]")
            parts.extend(f"{t['role']}: {t['content']}" for t in turns)
        return "Past conversations with the user:" + "\n".join(parts)

    async def report(self) -> dict[str, Any]:
        return {}


SYSTEMS = {s.name: s for s in (MemDreamSystem, FullContextSystem)}


async def run(args: argparse.Namespace) -> dict[str, Any]:
    load_openai_key()
    items = load()
    if args.types:
        items = [i for i in items if i["question_type"] in args.types]
    if args.limit:
        # Spread a pilot across types rather than taking the first N of one.
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_type[item["question_type"]].append(item)
        per_type = max(1, args.limit // len(by_type))
        items = [i for group in by_type.values() for i in group[:per_type]]

    models = Models(answer_model=args.answer_model, judge_model=args.judge_model,
                    concurrency=args.concurrency)
    await models.preflight()
    system = SYSTEMS[args.system](args, models)
    tag = args.tag or args.system
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    print(f"[{tag}] {len(items)} questions", file=sys.stderr)
    await system.ingest(items)
    ingest_s = time.perf_counter() - started

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        abstention = item["question_id"].endswith("_abs")
        context = await system.context(item)
        answer = await models.answer(item["question"], context, system=ANSWER_SYSTEM,
                                     now=item["question_date"])
        correct = await models.judge(item["question"], str(item["answer"]), answer,
                                     system=judge_system(item["question_type"], abstention))
        return {"id": item["question_id"], "type": item["question_type"], "abstention": abstention,
                "question": item["question"], "gold": str(item["answer"]), "answer": answer,
                "correct": correct, "contextChars": len(context)}

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    stopped = ""
    with (out_dir / f"longmemeval-{tag}.jsonl").open("w", encoding="utf-8") as handle:
        try:
            jobs = [guarded(one(i), errors) for i in items]
            for index, task in enumerate(asyncio.as_completed(jobs), 1):
                row = await task
                if row is not None:
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                if index % 100 == 0:
                    print(f"[{tag}] answered {index}/{len(items)}", file=sys.stderr)
        except OutOfCredit as exc:
            stopped = f"stopped early, out of API credit: {exc}"
            print(f"[{tag}] {stopped}", file=sys.stderr)

    def acc(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {"n": len(group),
                "accuracy": round(100 * sum(r["correct"] for r in group) / len(group), 1) if group else 0}

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    summary = {
        "benchmark": "LongMemEval (oracle split)",
        "system": args.system,
        "tag": tag,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "memoryModel": args.memory_model if args.system == "memdream" else None,
        "answerModel": args.answer_model,
        "judgeModel": args.judge_model,
        "k": args.k,
        "complete": not stopped and not errors and len(rows) == len(items),
        "questionsPlanned": len(items),
        "questionErrors": len(errors),
        "stopped": stopped or None,
        "overall": acc(rows),
        "overallExcludingAssistantRecall": acc([r for r in rows if r["type"] != "single-session-assistant"]),
        "abstention": acc([r for r in rows if r["abstention"]]),
        "byType": {t: acc(group) for t, group in sorted(by_type.items())},
        "meanContextChars": round(sum(r["contextChars"] for r in rows) / max(1, len(rows))),
        "ingestSeconds": round(ingest_s),
        "totalSeconds": round(time.perf_counter() - started),
        "answerAndJudgeUsage": models.usage.as_dict(),
        "system_details": await system.report(),
    }
    (out_dir / f"longmemeval-{tag}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nLongMemEval (oracle) · {tag} · {len(rows)} questions")
    for t, sc in summary["byType"].items():
        print(f"  {t:<28}{sc['n']:>5}{sc['accuracy']:>8}")
    print(f"  {'overall':<28}{summary['overall']['n']:>5}{summary['overall']['accuracy']:>8}")
    print(f"  {'overall w/o assistant recall':<28}{summary['overallExcludingAssistantRecall']['n']:>5}"
          f"{summary['overallExcludingAssistantRecall']['accuracy']:>8}")
    print(f"  answer+judge ${summary['answerAndJudgeUsage']['estimatedCostUsd']}")
    details = summary["system_details"]
    if "memoryTokens" in details:
        print(f"  memory ${details['memoryTokens']['estimatedCost']:.4f} · {details['decisions']}"
              f" · errors {details['addErrors']}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LongMemEval (oracle split)")
    parser.add_argument("--system", choices=sorted(SYSTEMS), default="memdream")
    parser.add_argument("--types", nargs="*", help="question types to include")
    parser.add_argument("--limit", type=int, default=0, help="spread a pilot across types")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--memory-model", default="gpt-4o-mini")
    parser.add_argument("--answer-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--no-auto-dream", dest="auto_dream", action="store_false")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--ingest-concurrency", type=int, default=24)
    parser.add_argument("--database", default="memory",
                        help='"memory", or a MongoDB/PostgreSQL URL so ingestion survives a crash')
    parser.add_argument("--vector", default="memory", help='"memory" or e.g. "faiss:./eval/state/x"')
    parser.add_argument("--reuse", action="store_true",
                        help="skip ingestion; answer from memories already in --database")
    parser.add_argument("--out", default="eval/results")
    parser.add_argument("--tag")
    args = parser.parse_args()
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
