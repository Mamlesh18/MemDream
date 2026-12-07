from __future__ import annotations

from memdream.engine.core.config import Settings, get_settings
from memdream.engine.core.exceptions import ConfigurationError
from memdream.engine.providers.llm.base import LLMProvider
from memdream.engine.providers.registry import BY_NAME


def build_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Construct the LLM provider named by ``DREAM_LLM_PROVIDER``."""
    settings = settings or get_settings()
    name = settings.llm_provider
    provider = BY_NAME.get(name)
    adapter = provider.adapter if provider is not None and provider.chat else None

    if adapter == "azure_openai":
        from memdream.engine.providers.llm.azure_openai import from_settings

        return from_settings(settings)

    if adapter == "openai":
        from memdream.engine.providers.llm.openai_compatible import from_settings

        return from_settings(settings, name)

    # Gemini and Anthropic each need their own SDK: neither speaks the OpenAI
    # wire format well enough for structured output to be guaranteed.
    if adapter == "gemini":
        from memdream.engine.providers.llm.gemini import from_settings

        return from_settings(settings)

    if adapter == "anthropic":
        from memdream.engine.providers.llm.anthropic import from_settings

        return from_settings(settings)

    if adapter == "litellm":
        from memdream.engine.providers.llm.litellm_adapter import from_settings

        return from_settings(settings)

    if adapter == "fake":
        from memdream.engine.providers.llm.fake import FakeLLMProvider

        return FakeLLMProvider()

    raise ConfigurationError(f"Unknown LLM provider: {name!r}")
