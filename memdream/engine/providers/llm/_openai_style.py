"""Shared implementation for every provider that speaks the OpenAI wire format.

Azure OpenAI, OpenAI, Ollama, Together, Fireworks and most hosted
inference services expose the same `chat/completions` shape. Only two things
differ between them: how the client is constructed, and what the model is called.

Everything else — retry policy, JSON-mode negotiation, token accounting, the
schema-repair round-trip — is identical, so it lives here once. Two copies of
200 lines of retry logic is how the copies quietly drift apart, and the one that
gets fixed is never the one in production.

Subclasses supply a configured `AsyncOpenAI`-compatible client and a label.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, TypeVar

from pydantic import BaseModel

from memdream.engine.core.config import LLMSettings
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

#: Transient failures worth retrying: rate limits, timeouts, 5xx.
_RETRYABLE_MARKERS = (
    "rate limit",
    "429",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "overloaded",
    "500",
    "502",
    "503",
    "504",
)


#: Output ceiling given to a model that thinks before answering. Only tokens
#: actually generated are billed, so a high ceiling costs nothing by itself.
THINKING_HEADROOM = 16000
#: Parameter changes plus one truncation retry, per call.
_MAX_ADJUSTMENTS = 5


def is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    message = str(error).lower()
    return any(marker in message for marker in _RETRYABLE_MARKERS)


class OpenAIStyleLLMProvider(LLMProvider):
    """Chat completions with validated JSON output.

    JSON-object response format is requested when the endpoint supports it, and
    the requirement is also stated in the prompt so that endpoints without it
    still produce parseable output. Every response is validated against the
    caller's Pydantic model, with one repair round-trip before giving up.
    """

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        label: str,
        settings: LLMSettings | None = None,
        supports_json_mode: bool = True,
        sends_temperature: bool = True,
        token_param: str = "max_tokens",
    ) -> None:
        self._client = client
        self._model = model
        #: Used in metric labels and error messages, e.g. "ollama", "azure_openai".
        self._label = label
        self._settings = settings or LLMSettings()
        # Negotiated at runtime: an endpoint that rejects `response_format` has
        # it disabled permanently rather than failing every subsequent call.
        self._supports_json_mode = supports_json_mode
        #: False for services that fix sampling and reject a temperature.
        self._sends_temperature = sends_temperature
        #: "max_completion_tokens" for OpenAI itself, whose reasoning models
        #: reject "max_tokens". Negotiated at runtime for everyone else.
        self._token_param = token_param

    @property
    def model_name(self) -> str:
        return f"{self._label}:{self._model}"

    # --- transport ------------------------------------------------------------ #

    async def _call(
        self, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> tuple[str, dict[str, int]]:
        kwargs: dict[str, Any] = {"model": self._model, "messages": messages}
        kwargs[self._token_param] = max_tokens
        if self._sends_temperature:
            kwargs["temperature"] = temperature
        if self._supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self._settings.reasoning_effort:
            kwargs["reasoning_effort"] = self._settings.reasoning_effort

        last_error: Exception | None = None
        attempt = 0
        # Adapting to the endpoint (dropping a parameter it rejects, giving a
        # reasoning model room to finish) is not a failed attempt, so it does
        # not use up a retry. Bounded, so it cannot loop.
        adjustments = 0
        while attempt < self._settings.max_retries:
            started = time.perf_counter()
            try:
                response = await self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - normalised into ProviderError below
                last_error = exc
                if adjustments < _MAX_ADJUSTMENTS and self._adapt(kwargs, exc):
                    adjustments += 1
                    continue
                attempt += 1
                if not is_retryable(exc) or attempt >= self._settings.max_retries:
                    break
                backoff = min(2.0 ** (attempt - 1), 8.0)
                logger.warning(
                    "llm_retry",
                    provider=self._label,
                    attempt=attempt,
                    backoff_seconds=backoff,
                    error=str(exc)[:200],
                )
                await asyncio.sleep(backoff)
                continue

            latency_ms = (time.perf_counter() - started) * 1000.0
            labels = {"provider": self._label, "operation": current_operation()}
            metrics.observe(LLM_LATENCY, latency_ms, labels)
            metrics.increment(LLM_CALLS, labels=labels)

            usage: dict[str, int] = {}
            raw_usage = getattr(response, "usage", None)
            if raw_usage is not None:
                usage = {
                    "prompt_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(raw_usage, "total_tokens", 0) or 0),
                }
                # Split, because input and output are priced differently — an
                # aggregate cannot be turned back into a cost.
                metrics.increment(LLM_PROMPT_TOKENS, float(usage["prompt_tokens"]), labels)
                metrics.increment(
                    LLM_COMPLETION_TOKENS, float(usage["completion_tokens"]), labels
                )
                metrics.increment(LLM_TOKENS, float(usage["total_tokens"]), labels)

            if not response.choices:
                raise LLMResponseError(f"{self._label} returned no choices")

            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                limit = kwargs[self._token_param]
                if limit < THINKING_HEADROOM and adjustments < _MAX_ADJUSTMENTS:
                    # A reasoning model can spend the whole budget thinking and
                    # return nothing. One retry with room to finish, rather than
                    # asking every user to know which models think.
                    logger.warning("llm_output_truncated_retrying", provider=self._label,
                                   model=self._model, max_tokens=limit,
                                   retry_with=THINKING_HEADROOM)
                    kwargs[self._token_param] = THINKING_HEADROOM
                    adjustments += 1
                    continue
                # Truncated JSON never parses; say why rather than surfacing a
                # confusing "unterminated object" further down.
                raise LLMResponseError(
                    "Model output was truncated by max_tokens. "
                    "Raise DREAM_LLM__MAX_OUTPUT_TOKENS.",
                    details={"max_tokens": limit, "provider": self._label},
                )
            return (choice.message.content or ""), usage

        metrics.increment(LLM_ERRORS, labels={"provider": self._label})
        raise ProviderError(
            f"{self._label} chat request failed: {last_error}",
            details={"model": self._model},
        ) from last_error

    def _adapt(self, kwargs: dict[str, Any], exc: Exception) -> bool:
        """Drop or rename a parameter this endpoint rejects. True if changed.

        Each change lasts for the rest of the process: an endpoint that
        rejects a parameter once rejects it every time. Matched on the
        parameter's name in the error, since providers word it differently
        ("Unsupported parameter: 'temperature'", "temperature does not
        support 0.1 with this model", "use 'max_completion_tokens' instead").
        """
        message = str(exc).lower()
        if "response_format" in kwargs and "response_format" in message:
            # This endpoint predates JSON mode, or does not implement it.
            self._supports_json_mode = False
            kwargs.pop("response_format")
            change = "json_mode_off"
        elif "temperature" in kwargs and "temperature" in message:
            # Reasoning models fix sampling (OpenAI's GPT-6, Kimi K3).
            self._sends_temperature = False
            kwargs.pop("temperature")
            change = "temperature_off"
        elif "max_tokens" in kwargs and "max_completion_tokens" in message:
            self._token_param = "max_completion_tokens"
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            change = "max_completion_tokens"
        elif "reasoning_effort" in kwargs and "reasoning_effort" in message:
            kwargs.pop("reasoning_effort")
            change = "reasoning_effort_off"
        else:
            return False
        logger.warning("llm_parameter_adjusted", provider=self._label, model=self._model,
                       change=change, detail=str(exc)[:200])
        return True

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
        temperature = self._settings.temperature if temperature is None else temperature
        max_tokens = max_tokens or self._settings.max_output_tokens

        system_message = (
            f"{system}\n\n"
            "## Output contract\n"
            "Reply with a single JSON object and nothing else — no prose, no code fences.\n"
            f"It must validate against this JSON Schema:\n{schema_hint(response_model)}"
        )
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user},
        ]

        started = time.perf_counter()
        content, usage = await self._call(messages, temperature, max_tokens)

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
            # Bound to a local because Python unbinds an `except ... as` name
            # when the block exits — referring to it below would raise NameError
            # on exactly the path that is already going wrong.
            failure = str(exc)
            logger.warning(
                "llm_response_repair",
                provider=self._label,
                model=self.model_name,
                schema=response_model.__name__,
                error=failure[:300],
            )

        # One repair attempt, with the validation error fed back in.
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {"role": "user", "content": repair_instruction(response_model, failure)}
        )
        repaired_content, repair_usage = await self._call(messages, 0.0, max_tokens)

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
