"""LiteLLM: one adapter for 100+ services.

    pip install "memdream[litellm]"

    MemDream(llm="litellm:bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
             embeddings="litellm:cohere/embed-english-v3.0:1024", ...)

LiteLLM already speaks the OpenAI shapes (`choices[0].message.content`,
`usage.prompt_tokens`, `data[i].embedding`) and maps provider errors onto
exceptions that carry `status_code`. So rather than a parallel implementation,
this module wraps `litellm.acompletion` / `litellm.aembedding` in an object
that looks like the `openai` client, and the existing OpenAI-style providers
supply retries, JSON-mode negotiation, repair and metrics unchanged.

Credentials are deliberately not handled here: LiteLLM reads each service's
own variables (AWS_*, VERTEXAI_*, COHERE_API_KEY, VOYAGE_API_KEY, ...), so a
key is only ever sent to the service it belongs to. `DREAM_LLM_API_KEY` /
`DREAM_EMBEDDING_API_KEY`, when set, are passed through as `api_key`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from memdream.engine.core.exceptions import ProviderError


def load() -> Any:
    import os

    # LiteLLM otherwise downloads its model price list on import: a network
    # call at startup that can hang offline or behind a firewall. The copy
    # bundled with the package is enough for MemDream, which counts tokens
    # itself. Set the variable yourself to choose otherwise.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    try:
        import litellm
    except ImportError as exc:
        raise ProviderError(
            "LiteLLM is not installed. Install with: pip install 'memdream[litellm]'"
        ) from exc
    return litellm


class _Completions:
    def __init__(self, litellm: Any, defaults: dict[str, Any]) -> None:
        self._litellm = litellm
        self._defaults = defaults

    async def create(self, **kwargs: Any) -> Any:
        # drop_params: a service without JSON mode gets the request without
        # `response_format` instead of an error; the prompt still demands JSON
        # and every response is validated.
        return await self._litellm.acompletion(**self._defaults, **kwargs, drop_params=True)


class _Embeddings:
    def __init__(self, litellm: Any, defaults: dict[str, Any]) -> None:
        self._litellm = litellm
        self._defaults = defaults

    async def create(self, **kwargs: Any) -> Any:
        response = await self._litellm.aembedding(**self._defaults, **kwargs)
        # Items are dicts in some LiteLLM versions and objects in others.
        data = [
            item if hasattr(item, "embedding") else SimpleNamespace(
                index=item.get("index"), embedding=item.get("embedding")
            )
            for item in response.data
        ]
        return SimpleNamespace(data=data, usage=getattr(response, "usage", None))


class LiteLLMClient:
    """Duck-types the parts of `openai.AsyncOpenAI` MemDream uses."""

    def __init__(self, *, api_key: str = "", timeout: float | None = None) -> None:
        litellm = load()
        defaults: dict[str, Any] = {}
        if api_key:
            defaults["api_key"] = api_key
        if timeout:
            defaults["timeout"] = timeout
        self.chat = SimpleNamespace(completions=_Completions(litellm, defaults))
        self.embeddings = _Embeddings(litellm, defaults)

    async def close(self) -> None:
        await stop_background_logging()


async def stop_background_logging() -> None:
    """Stop LiteLLM's background logging task.

    LiteLLM queues success/failure callbacks on a task in the caller's event
    loop. Left running, `asyncio.run(...)` does not return after the last
    request. Pending log callbacks are dropped: MemDream records its own token
    usage and does not use LiteLLM's callbacks. Best effort, and bounded: the
    worker has moved between LiteLLM versions, and older ones have none.
    """
    import asyncio

    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER as worker
    except ImportError:
        return
    stop = getattr(worker, "stop", None)
    if stop is None:
        return
    import logging

    # The worker logs its own cancellation as an exception with a traceback;
    # that is expected here, not something for the user's logs.
    litellm_logger = logging.getLogger("LiteLLM")
    level = litellm_logger.level
    litellm_logger.setLevel(logging.CRITICAL)
    try:
        await asyncio.wait_for(stop(), timeout=5.0)
    except Exception:  # noqa: BLE001 - cleanup must not mask the caller's error
        pass
    finally:
        litellm_logger.setLevel(level)

    # Close the callbacks that never ran, so Python does not warn at exit
    # that they were "never awaited".
    queue = getattr(worker, "_queue", None)
    while queue is not None and not queue.empty():
        pending = queue.get_nowait()
        close = getattr(pending, "close", None)
        if close is not None:
            close()
