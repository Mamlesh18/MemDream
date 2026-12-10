"""Every chat service that speaks the OpenAI wire format.

These are not separate integrations. They are one integration with different
base URLs: every service here implements the same `chat/completions` contract,
so the only things that vary are where to send the request, which model to
name and where the API key lives. Those live in
`memdream.engine.providers.registry`, one entry per service; point
`DREAM_OPENAI_BASE_URL` at anything else OpenAI-shaped and it works too.

Ollama matters disproportionately here: it means MemDream runs fully local, with
no API key and no per-token cost.
"""

from __future__ import annotations

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.providers.llm._openai_style import OpenAIStyleLLMProvider
from memdream.engine.providers.resolve import chat_endpoint

logger = get_logger(__name__)


class OpenAICompatibleLLMProvider(OpenAIStyleLLMProvider):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        label: str = "openai",
        settings: Settings | None = None,
        supports_json_mode: bool = True,
        sends_temperature: bool = True,
        token_param: str = "max_tokens",
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise ProviderError("The 'openai' package is required") from exc

        llm_settings = (settings or Settings()).llm
        client = AsyncOpenAI(
            base_url=base_url or None,
            # Local runtimes ignore the key but the SDK requires a non-empty one.
            api_key=api_key or "not-needed",
            timeout=llm_settings.timeout_seconds,
            # Retries are handled upstream so they can be counted and logged.
            max_retries=0,
        )
        super().__init__(
            client=client,
            model=model,
            label=label,
            settings=llm_settings,
            supports_json_mode=supports_json_mode,
            sends_temperature=sends_temperature,
            token_param=token_param,
        )


def from_settings(settings: Settings, provider: str) -> OpenAICompatibleLLMProvider:
    endpoint = chat_endpoint(provider, settings)
    logger.info(
        "llm_provider_configured",
        provider=provider,
        model=endpoint.model,
        base_url=endpoint.base_url,
    )
    return OpenAICompatibleLLMProvider(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        model=endpoint.model,
        label=provider,
        settings=settings,
        supports_json_mode=endpoint.provider.chat.json_mode,
        sends_temperature=not endpoint.provider.chat.fixed_sampling,
        token_param=endpoint.provider.chat.token_param,
    )
