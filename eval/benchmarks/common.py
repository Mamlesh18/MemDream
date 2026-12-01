"""Answering, judging and accounting shared by every benchmark.

The protocol follows the one most memory papers and vendors use for LoCoMo, so
numbers can be compared:

* the system under test retrieves context for a question;
* a fixed answer model (gpt-4o-mini by default) answers from that context only;
* an LLM judge labels the answer CORRECT or WRONG against the gold answer,
  generous about wording and date format ("J" score);
* token-level F1 is reported too, as in the original LoCoMo paper.

Only the retrieval step differs between systems, so differences in the score
come from memory, not from a different answer prompt.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import string
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: USD per million tokens. Used only to estimate what a run cost.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "text-embedding-3-small": (0.02, 0.0),
}

DATA_DIR = Path(__file__).parent / "data"


def load_openai_key() -> str:
    """OPENAI_API_KEY from the environment, else from ./.env. Never printed."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key and Path(".env").is_file():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (environment or .env).")
    os.environ["OPENAI_API_KEY"] = key
    return key


def out_of_credit(exc: BaseException) -> bool:
    """True for the errors no amount of retrying fixes."""
    text = str(exc)
    return "insufficient_quota" in text or "credit_balance_exhausted" in text


class OutOfCredit(RuntimeError):
    """Raised to stop a run cleanly once the API account has no credit left."""


async def guarded(job, errors: list[str]):
    """Run one question; a failure becomes a recorded error, not a dead run.

    Running out of credit is the exception: every later question would fail
    too, so it stops the run (rows already written stay on disk)."""
    try:
        return await job
    except Exception as exc:  # noqa: BLE001
        if out_of_credit(exc) or out_of_credit(exc.__cause__ or exc):
            raise OutOfCredit(str(exc)[:300]) from exc
        errors.append(str(exc)[:200])
        return None


@dataclass
class Usage:
    """Token spend per model, so a run can say what it cost."""

    tokens: dict[str, list[int]] = field(default_factory=dict)

    def add(self, model: str, prompt: int, completion: int = 0) -> None:
        bucket = self.tokens.setdefault(model, [0, 0])
        bucket[0] += prompt
        bucket[1] += completion

    def cost(self) -> float:
        total = 0.0
        for model, (prompt, completion) in self.tokens.items():
            price_in, price_out = next(
                (p for name, p in PRICES.items() if model.startswith(name)), (0.0, 0.0)
            )
            total += prompt / 1e6 * price_in + completion / 1e6 * price_out
        return total

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokens": {m: {"prompt": p, "completion": c} for m, (p, c) in self.tokens.items()},
            "estimatedCostUsd": round(self.cost(), 4),
        }


class Models:
    """The fixed answer model and judge, plus an embedder for the RAG baseline."""

    def __init__(self, answer_model: str = "gpt-4o-mini", judge_model: str = "gpt-4o-mini",
                 concurrency: int = 16) -> None:
        from openai import AsyncOpenAI

        load_openai_key()
        self.client = AsyncOpenAI()
        self.answer_model = answer_model
        self.judge_model = judge_model
        self.usage = Usage()
        self.gate = asyncio.Semaphore(concurrency)

    async def _chat(self, model: str, system: str, user: str, json_mode: bool = False) -> str:
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(12):
            try:
                async with self.gate:
                    response = await self.client.chat.completions.create(
                        model=model,
                        temperature=0,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": user}],
                        **kwargs,
                    )
                if response.usage:
                    self.usage.add(model, response.usage.prompt_tokens,
                                   response.usage.completion_tokens)
                return response.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001 - rate limits and transient errors
                if out_of_credit(exc) or attempt == 11:
                    raise
                await asyncio.sleep(min(60, 2 ** attempt))
        return ""

    async def preflight(self) -> None:
        """One tiny call, so a run with no credit fails in seconds, not after an
        hour of paid ingestion."""
        try:
            await self.client.chat.completions.create(
                model=self.answer_model, max_tokens=1,
                messages=[{"role": "user", "content": "ok"}],
            )
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"OpenAI preflight failed, nothing was spent: {str(exc)[:300]}") from exc

    async def embed(self, texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 512):
            batch = texts[start:start + 512]
            async with self.gate:
                response = await self.client.embeddings.create(model=model, input=batch)
            self.usage.add(model, response.usage.prompt_tokens)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    async def answer(self, question: str, context: str, speakers: str = "",
                     system: str | None = None, now: str | None = None) -> str:
        dated = f"Current date: {now}\n\n" if now else ""
        return (await self._chat(
            self.answer_model, (system or ANSWER_SYSTEM).format(speakers=speakers),
            f"{context}\n\n{dated}Question: {question}\nAnswer:",
        )).strip()

    async def judge(self, question: str, gold: str, generated: str,
                    system: str | None = None) -> bool:
        raw = await self._chat(
            self.judge_model, system or JUDGE_SYSTEM,
            f"Question: {question}\nGold answer: {gold}\nGenerated answer: {generated}",
            json_mode=True,
        )
        try:
            return str(json.loads(raw).get("label", "")).upper() == "CORRECT"
        except json.JSONDecodeError:
            return "CORRECT" in raw.upper()


ANSWER_SYSTEM = """You answer questions about a long chat between {speakers}, using only the context provided.

- Each item may start with a date in brackets: the date of the conversation it came from. Use it to turn relative times ("last week", "yesterday", "next month") into absolute dates or periods.
- Memories may call a speaker "User"; the heading above each list says who that is.
- If items conflict, prefer the most recent one.
- Answer in a short phrase, under 10 words where possible. No explanation.
- If the context does not contain the answer, give your best guess from it."""

JUDGE_SYSTEM = """You grade an answer to a question about a conversation.

Label it CORRECT if it conveys the same information as the gold answer, even if worded differently, longer, or written in a different date format. For dates and periods, it is CORRECT if it refers to the same date or time period as the gold answer. Label it WRONG if it is missing the key information, contradicts the gold answer, or names a different date.

Reply with JSON only: {"label": "CORRECT"} or {"label": "WRONG"}."""


# --- metrics ------------------------------------------------------------------ #


def _normalise(text: str) -> list[str]:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return text.split()


def f1(prediction: str, gold: str) -> float:
    pred, ref = _normalise(prediction), _normalise(gold)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if not pred or not ref or same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self.start) * 1000
