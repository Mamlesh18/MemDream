"""Embeddings from every service that speaks the OpenAI wire format.

Same one-integration-many-services reasoning as the LLM counterpart, with one
important difference: **not every chat provider does embeddings.** A provider
with no `embeddings` entry in the registry is refused at startup with a clear
message, rather than failing with a confusing 404 at the first write.

That asymmetry is why LLM and embedding providers are configured separately —
`DREAM_LLM_PROVIDER=anthropic` with `DREAM_EMBEDDING_PROVIDER=openai` is a
perfectly normal combination.
"""

from __future__ import annotations

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.providers.embeddings._openai_style import OpenAIStyleEmbeddingProvider
from memdream.engine.providers.resolve import embedding_endpoint

logger = get_logger(__name__)


class OpenAICompatibleEmbeddingProvider(OpenAIStyleEmbeddingProvider):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int = 1536,
        label: str = "openai",
        settings: Settings | None = None,
        supports_dimensions: bool = True,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise ProviderError("The 'openai' package is required") from exc

        embedding_settings = (settings or Settings()).embedding
        client = AsyncOpenAI(
            base_url=base_url or None,
            api_key=api_key or "not-needed",
            timeout=embedding_settings.timeout_seconds,
            max_retries=0,
        )
        super().__init__(
            client=client,
            model=model,
            label=label,
            dimensions=dimensions,
            settings=embedding_settings,
            send_dimensions=supports_dimensions,
        )


def from_settings(settings: Settings, provider: str) -> OpenAICompatibleEmbeddingProvider:
    endpoint = embedding_endpoint(provider, settings)
    logger.info(
        "embedding_provider_configured",
        provider=provider,
        model=endpoint.model,
        dimensions=endpoint.dimensions,
    )
    return OpenAICompatibleEmbeddingProvider(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key,
        model=endpoint.model,
        dimensions=endpoint.dimensions,
        label=provider,
        settings=settings,
        supports_dimensions=endpoint.provider.embeddings.send_dimensions,
    )
