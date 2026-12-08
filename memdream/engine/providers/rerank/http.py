"""Hosted rerank APIs: Cohere, Jina, Voyage.

The three share a shape (query + list of texts in, index + relevance_score
out) and differ in field names, so one client covers them. httpx is already a
dependency; no vendor SDK is needed.

    Cohere  POST https://api.cohere.com/v2/rerank   top_n   -> results[]
    Jina    POST https://api.jina.ai/v1/rerank      top_n   -> results[]
    Voyage  POST https://api.voyageai.com/v1/rerank top_k   -> data[]
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.providers.registry import RerankerSpec
from memdream.engine.providers.rerank.base import Reranker, to_unit_interval

logger = get_logger(__name__)

_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def request_body(spec_name: str, model: str, query: str, documents: list[str]) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "query": query, "documents": documents}
    if spec_name == "voyage":
        body["top_k"] = len(documents)
        body["truncation"] = True
    else:
        body["top_n"] = len(documents)
    if spec_name == "jina":
        # Only scores are needed; echoing every memory back doubles the payload.
        body["return_documents"] = False
    return body


def result_rows(payload: Any) -> list[dict[str, Any]]:
    """The result list, wherever this service puts it."""
    if isinstance(payload, dict):
        if isinstance(payload.get("results"), list):
            return payload["results"]
        data = payload.get("data")
        if isinstance(data, list):  # Voyage
            return data
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            return data["results"]
    raise ProviderError("Rerank response has no results list.", details={"payload": str(payload)[:300]})


def scores_in_order(rows: list[dict[str, Any]], count: int) -> list[float]:
    """Map results (sorted by relevance) back to the order documents were sent."""
    scores: list[float | None] = [None] * count
    for row in rows:
        index = row.get("index")
        if isinstance(index, int) and 0 <= index < count:
            scores[index] = float(row["relevance_score"])
    missing = [i for i, s in enumerate(scores) if s is None]
    if missing:
        raise ProviderError(
            f"Rerank response scored {count - len(missing)} of {count} documents.",
            details={"missing": missing[:10]},
        )
    return to_unit_interval([s for s in scores if s is not None])


class HTTPReranker(Reranker):
    def __init__(
        self,
        spec: RerankerSpec,
        *,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout: float = 8.0,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._spec = spec
        self._model = model
        self._url = base_url or spec.url
        self._max_retries = max_retries
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def model_name(self) -> str:
        return self._model

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        body = request_body(self._spec.name, self._model, query, documents)

        last: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(self._url, json=body, headers=self._headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = exc
            else:
                if response.status_code == 200:
                    return scores_in_order(result_rows(response.json()), len(documents))
                last = ProviderError(
                    f"{self._spec.label} rerank returned HTTP {response.status_code}.",
                    details={"body": response.text[:300]},
                )
                if response.status_code not in _RETRY_STATUS:
                    break
            if attempt < self._max_retries:
                await asyncio.sleep(0.25 * 2**attempt)

        if isinstance(last, ProviderError):
            raise last
        raise ProviderError(f"{self._spec.label} rerank failed: {last}") from last

    async def close(self) -> None:
        await self._client.aclose()
