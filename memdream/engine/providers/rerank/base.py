"""The reranker contract.

A reranker reads the query and each candidate memory *together* and scores how
well the memory answers the query. That is more accurate than comparing two
embeddings made separately, and far more expensive, so it runs only on the
few dozen candidates the vector index already found.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


class Reranker(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name, as in `rerank="<name>"`."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The model doing the scoring."""

    @abstractmethod
    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, **in the order given**, each in [0, 1].

        Order is the contract: services return results sorted by relevance,
        and implementations map them back by index. Callers rely on
        ``scores[i]`` belonging to ``documents[i]``.
        """

    async def close(self) -> None:
        """Release held connections or models. Safe to call more than once."""
        return None


def to_unit_interval(scores: list[float]) -> list[float]:
    """Put a response's scores on [0, 1].

    Cohere and Voyage already return [0, 1]. Some models (Jina's ColBERT,
    cross-encoders without an activation) return raw logits. When any score
    falls outside [0, 1], the whole response goes through a sigmoid, which
    keeps the order and treats every score the same. Mixing raw and squashed
    scores in one response would not.
    """
    if all(0.0 <= s <= 1.0 for s in scores):
        return list(scores)
    return [1.0 / (1.0 + math.exp(-max(min(s, 50.0), -50.0))) for s in scores]
