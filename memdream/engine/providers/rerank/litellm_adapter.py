"""Rerank through LiteLLM: Bedrock, Azure AI, Together, DeepInfra, Hugging Face
and other services LiteLLM supports.

    pip install "memdream[litellm]"
    rerank="litellm:bedrock/arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"

The model is named as LiteLLM names it. LiteLLM reads each service's own
credentials; MemDream passes a key only when DREAM_RERANKER_API_KEY is set.
"""

from __future__ import annotations

from typing import Any

from memdream.engine.providers.rerank.base import Reranker
from memdream.engine.providers.rerank.http import scores_in_order


def _row(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    return {"index": getattr(item, "index", None),
            "relevance_score": getattr(item, "relevance_score", None)}


class LiteLLMReranker(Reranker):
    def __init__(self, *, model: str, api_key: str = "", timeout: float = 8.0,
                 litellm: Any = None) -> None:
        if litellm is None:
            from memdream.engine.providers._litellm import load

            litellm = load()
        self._litellm = litellm
        self._model = model
        self._api_key = api_key
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "litellm"

    @property
    def model_name(self) -> str:
        return self._model

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        kwargs: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "timeout": self._timeout,
        }
        if self._api_key:
            kwargs["api_key"] = self._api_key
        response = await self._litellm.arerank(**kwargs)
        results = response.get("results") if isinstance(response, dict) else response.results
        return scores_in_order([_row(item) for item in results or []], len(documents))

    async def close(self) -> None:
        from memdream.engine.providers._litellm import stop_background_logging

        stop_background_logging()
