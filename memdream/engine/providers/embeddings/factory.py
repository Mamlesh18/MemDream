from __future__ import annotations

from memdream.engine.core.config import Settings, get_settings
from memdream.engine.core.exceptions import ConfigurationError
from memdream.engine.providers.embeddings.base import EmbeddingProvider
from memdream.engine.providers.registry import BY_NAME


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Construct the embedding provider named by ``DREAM_EMBEDDING_PROVIDER``."""
    settings = settings or get_settings()
    name = settings.embedding_provider
    provider = BY_NAME.get(name)
    adapter = provider.adapter if provider is not None else None

    if adapter == "azure_openai":
        from memdream.engine.providers.embeddings.azure_openai import from_settings

        return from_settings(settings)

    # Chat-only providers reach here too, and are refused with a clear message.
    if adapter == "openai" or (provider is not None and provider.embeddings is None):
        from memdream.engine.providers.embeddings.openai_compatible import from_settings

        return from_settings(settings, name)

    if adapter == "gemini":
        from memdream.engine.providers.embeddings.gemini import from_settings

        return from_settings(settings)

    if adapter == "litellm":
        from memdream.engine.providers.embeddings.litellm_adapter import from_settings

        return from_settings(settings)

    if adapter == "fake":
        from memdream.engine.providers.embeddings.fake import FakeEmbeddingProvider

        return FakeEmbeddingProvider()

    raise ConfigurationError(f"Unknown embedding provider: {name!r}")
