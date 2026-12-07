"""Embeddings through LiteLLM: Bedrock Titan, Vertex AI, Cohere, Voyage, ...

The width must be stated, because it depends on the model and a vector index
is built for exactly one width.
"""

from __future__ import annotations

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.providers._litellm import LiteLLMClient
from memdream.engine.providers.embeddings._openai_style import OpenAIStyleEmbeddingProvider

logger = get_logger(__name__)


class LiteLLMEmbeddingProvider(OpenAIStyleEmbeddingProvider):
    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        api_key: str = "",
        settings: Settings | None = None,
    ) -> None:
        embedding_settings = (settings or Settings()).embedding
        super().__init__(
            client=LiteLLMClient(api_key=api_key, timeout=embedding_settings.timeout_seconds),
            model=model,
            label="litellm",
            dimensions=dimensions,
            settings=embedding_settings,
            # Most non-OpenAI embedding APIs reject `dimensions`; the width is
            # the model's own.
            send_dimensions=False,
        )


def from_settings(settings: Settings) -> LiteLLMEmbeddingProvider:
    model = settings.litellm_embedding_model
    dimensions = settings.litellm_embedding_dimensions
    if not model or not dimensions:
        raise ProviderError(
            "LiteLLM embeddings need a model and its width: "
            'embeddings="litellm:<provider>/<model>:<dimensions>", e.g. '
            '"litellm:cohere/embed-english-v3.0:1024".'
        )
    logger.info("embedding_provider_configured", provider="litellm", model=model,
                dimensions=dimensions)
    return LiteLLMEmbeddingProvider(
        model=model, dimensions=dimensions, api_key=settings.embedding_api_key, settings=settings
    )
