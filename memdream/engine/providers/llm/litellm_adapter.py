"""Chat through LiteLLM: Bedrock, Vertex AI, Cohere and 100+ more.

See `memdream.engine.providers._litellm` for why this is a thin client shim
over the OpenAI-style provider rather than a separate implementation.
"""

from __future__ import annotations

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.providers._litellm import LiteLLMClient
from memdream.engine.providers.llm._openai_style import OpenAIStyleLLMProvider

logger = get_logger(__name__)


class LiteLLMProvider(OpenAIStyleLLMProvider):
    def __init__(self, *, model: str, api_key: str = "", settings: Settings | None = None) -> None:
        llm_settings = (settings or Settings()).llm
        super().__init__(
            client=LiteLLMClient(api_key=api_key, timeout=llm_settings.timeout_seconds),
            model=model,
            label="litellm",
            settings=llm_settings,
            supports_json_mode=True,
        )


def from_settings(settings: Settings) -> LiteLLMProvider:
    model = settings.litellm_chat_model
    if not model:
        raise ProviderError(
            'LiteLLM needs a model in its "<provider>/<model>" form: '
            'llm="litellm:bedrock/<model-id>" or DREAM_LITELLM_CHAT_MODEL.'
        )
    logger.info("llm_provider_configured", provider="litellm", model=model)
    return LiteLLMProvider(model=model, api_key=settings.llm_api_key, settings=settings)
