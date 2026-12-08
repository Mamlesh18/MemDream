"""A deterministic offline reranker for tests and demos.

Scores each document by the share of the query's words it contains. Crude,
but it reads query and document together, which is what distinguishes a
reranker from embedding similarity, and it needs no network or model.
"""

from __future__ import annotations

import re

from memdream.engine.providers.rerank.base import Reranker

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class FakeReranker(Reranker):
    def __init__(self, model: str = "word-overlap") -> None:
        self._model = model
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return self._model

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        wanted = _words(query)
        if not wanted:
            return [0.0 for _ in documents]
        return [len(wanted & _words(document)) / len(wanted) for document in documents]
