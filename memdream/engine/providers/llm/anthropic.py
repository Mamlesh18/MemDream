"""Anthropic Claude.

    pip install 'memdream[anthropic]'

What current Claude models (Opus 5.5, Sonnet 5.5, Haiku 5.5) require, and
what MemDream does about it:

* **No sampling parameters.** `temperature` returns a 400, so none is sent.
* **No assistant prefill.** Prefilling the reply with `{` (how older Claude
  models were held to JSON) returns a 400. The system prompt states the
  output contract, the reply is parsed leniently, and a reply that fails the
  schema gets one repair round-trip, as with every other provider.
* **Thinking is always on**, and thinking tokens count against `max_tokens`,
  so the ceiling is raised to `THINKING_HEADROOM`. Only tokens generated are
  billed. `DREAM_LLM__REASONING_EFFORT` (sent as `output_config.effort`) sets
  how hard it thinks; "low" suits MemDream's short structured decisions.
* **Refusals** are a stop reason, not an error. They are reported as such,
  and on models that support it Anthropic's server-side fallback reruns a
  declined request on another model (`fallbacks="default"`).

Note that Anthropic offers no embeddings API, so this provider serves chat only.
Pair it with OpenAI, Azure, Gemini or Ollama for embeddings — the two are
configured independently for exactly this reason.
"""

from __future__ import annotations

import asyncio
import time
from typing import TypeVar

from pydantic import BaseModel

from memdream.engine.core.config import LLMSettings, Settings
from memdream.engine.core.exceptions import LLMResponseError, ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.core.metrics import (
    LLM_CALLS,
    LLM_COMPLETION_TOKENS,
    LLM_ERRORS,
    LLM_LATENCY,
    LLM_PROMPT_TOKENS,
    LLM_TOKENS,
    current_operation,
    metrics,
)
from memdream.engine.providers.llm._openai_style import is_retryable
from memdream.engine.providers.llm.base import (
    LLMProvider,
    LLMResult,
    extract_json_object,
    repair_instruction,
    schema_hint,
    validate_response,
)

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-5-5"

#: Output ceiling: current Claude models always think, and thinking counts
#: against max_tokens.
THINKING_HEADROOM = 16000

#: Models that accept the server-side refusal fallback. Sending it to any
#: other model is a 400, so the list is explicit.
_FALLBACK_MODELS = frozenset({
    "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
    "claude-fable-5-2", "claude-fable-5-1",
})
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLMProvider(LLMProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        settings: LLMSettings | None = None,
    ) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "anthropic is required. Install with: pip install 'memdream[anthropic]'"
            ) from exc

        if not api_key:
            raise ProviderError(
                "Anthropic requires an API key. Set DREAM_ANTHROPIC_API_KEY or "
                "export ANTHROPIC_API_KEY."
            )

        self._settings = settings or LLMSettings()
        self._client = AsyncAnthropic(
            api_key=api_key,
            timeout=self._settings.timeout_seconds,
            # Retries are handled here so they can be counted and logged.
            max_retries=0,
        )
        self._model = model
        self._fallbacks = model in _FALLBACK_MODELS

    @property
    def model_name(self) -> str:
        return f"anthropic:{self._model}"

    # --- transport ------------------------------------------------------------ #

    def _request(self, system: str, messages: list[dict], max_tokens: int) -> dict:
        request: dict = {
            "model": self._model,
            "system": system,
            "messages": messages,
            "max_tokens": max(max_tokens, THINKING_HEADROOM),
        }
        if self._settings.reasoning_effort:
            request["output_config"] = {"effort": self._settings.reasoning_effort}
        if self._fallbacks:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    async def _call(
        self, system: str, messages: list[dict], max_tokens: int
    ) -> tuple[str, dict[str, int]]:
        request = self._request(system, messages, max_tokens)
        last_error: Exception | None = None
        for attempt in range(self._settings.max_retries):
            started = time.perf_counter()
            try:
                response = await self._client.beta.messages.create(**request)
            except Exception as exc:  # noqa: BLE001 - normalised below
                last_error = exc
                if self._fallbacks and "fallback" in str(exc).lower():
                    # The account or model does not take the fallback beta:
                    # carry on without it rather than failing every call.
                    logger.warning("anthropic_fallbacks_unavailable", model=self._model,
                                   detail=str(exc)[:200])
                    self._fallbacks = False
                    request.pop("betas", None)
                    request.pop("fallbacks", None)
                    continue
                if not is_retryable(exc) or attempt == self._settings.max_retries - 1:
                    break
                backoff = min(2.0**attempt, 8.0)
                logger.warning(
                    "llm_retry", provider="anthropic", attempt=attempt + 1,
                    backoff_seconds=backoff, error=str(exc)[:200],
                )
                await asyncio.sleep(backoff)
                continue

            labels = {"provider": "anthropic", "operation": current_operation()}
            metrics.observe(LLM_LATENCY, (time.perf_counter() - started) * 1000.0, labels)
            metrics.increment(LLM_CALLS, labels=labels)

            usage: dict[str, int] = {}
            raw_usage = getattr(response, "usage", None)
            if raw_usage is not None:
                usage = {
                    "prompt_tokens": int(getattr(raw_usage, "input_tokens", 0) or 0),
                    "completion_tokens": int(getattr(raw_usage, "output_tokens", 0) or 0),
                }
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                metrics.increment(LLM_PROMPT_TOKENS, float(usage["prompt_tokens"]), labels)
                metrics.increment(
                    LLM_COMPLETION_TOKENS, float(usage["completion_tokens"]), labels
                )
                metrics.increment(LLM_TOKENS, float(usage["total_tokens"]), labels)

            stop_reason = getattr(response, "stop_reason", None)
            if stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                raise LLMResponseError(
                    "Claude declined this request (stop_reason=refusal).",
                    details={"provider": "anthropic", "model": self._model,
                             "category": getattr(details, "category", None)},
                )
            if stop_reason == "max_tokens":
                # Truncated JSON never parses; name the cause rather than letting
                # it surface as "unterminated object".
                raise LLMResponseError(
                    "Model output was truncated by max_tokens. "
                    "Raise DREAM_LLM__MAX_OUTPUT_TOKENS.",
                    details={"max_tokens": request["max_tokens"], "provider": "anthropic"},
                )

            text = "".join(
                block.text for block in response.content if getattr(block, "type", "") == "text"
            )
            if not text:
                raise LLMResponseError("Anthropic returned no text content")
            return text, usage

        metrics.increment(LLM_ERRORS, labels={"provider": "anthropic"})
        raise ProviderError(
            f"Anthropic request failed: {last_error}", details={"model": self._model}
        ) from last_error

    # --- API -------------------------------------------------------------------- #

    async def generate_json(
        self,
        *,
        system: str,
        user: str,
        response_model: type[T],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult[T]:
        # `temperature` is accepted for interface compatibility and ignored:
        # current Claude models reject sampling parameters.
        max_tokens = max_tokens or self._settings.max_output_tokens

        system_message = (
            f"{system}\n\n"
            "## Output contract\n"
            "Reply with a single JSON object and nothing else — no prose, no code fences.\n"
            f"It must validate against this JSON Schema:\n{schema_hint(response_model)}"
        )
        messages = [{"role": "user", "content": user}]

        started = time.perf_counter()
        content, usage = await self._call(system_message, messages, max_tokens)

        try:
            data = validate_response(extract_json_object(content), response_model)
            return LLMResult(
                data=data,
                model=self.model_name,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                usage=usage,
                raw=content,
            )
        except LLMResponseError as exc:
            failure = str(exc)
            logger.warning(
                "llm_response_repair", provider="anthropic",
                schema=response_model.__name__, error=failure[:300],
            )

        repair_messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": content},
            {"role": "user", "content": repair_instruction(response_model, failure)},
        ]
        repaired_content, repair_usage = await self._call(
            system_message, repair_messages, max_tokens
        )

        for key, value in repair_usage.items():
            usage[key] = usage.get(key, 0) + value

        data = validate_response(extract_json_object(repaired_content), response_model)
        return LLMResult(
            data=data,
            model=self.model_name,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            usage=usage,
            raw=repaired_content,
            repaired=True,
        )

    async def close(self) -> None:
        await self._client.close()


def from_settings(settings: Settings) -> AnthropicLLMProvider:
    return AnthropicLLMProvider(
        api_key=settings.anthropic_api_key,
        model=settings.anthropic_model or DEFAULT_MODEL,
        settings=settings.llm,
    )
