"""Local cross-encoder reranking: no API, no key, nothing leaves the machine.

    pip install "memdream[rerank-local]"
    rerank="local"                                  # cross-encoder/ms-marco-MiniLM-L-6-v2
    rerank="local:BAAI/bge-reranker-v2-m3"          # multilingual, larger

Any sentence-transformers CrossEncoder model works. The model is downloaded
from Hugging Face on first use and cached. Scoring runs on a worker thread so
the event loop keeps serving other requests.
"""

from __future__ import annotations

import asyncio
from typing import Any

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.providers.rerank.base import Reranker, to_unit_interval


class LocalCrossEncoderReranker(Reranker):
    def __init__(self, *, model: str, model_object: Any = None) -> None:
        if model_object is None:
            try:
                import sentence_transformers  # noqa: F401
            except ImportError as exc:  # pragma: no cover - optional extra
                raise ProviderError(
                    "sentence-transformers is required for rerank='local'. "
                    "Install with: pip install 'memdream[rerank-local]'"
                ) from exc
        self._model_name = model
        self._model = model_object
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "local"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def _load(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = await asyncio.to_thread(CrossEncoder, self._model_name)
        return self._model

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = await self._load()
        pairs = [(query, document) for document in documents]
        raw = await asyncio.to_thread(model.predict, pairs)
        return to_unit_interval([float(score) for score in raw])

    async def close(self) -> None:
        self._model = None
