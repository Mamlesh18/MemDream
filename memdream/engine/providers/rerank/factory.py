"""Build the configured reranker, or None when reranking is off."""

from __future__ import annotations

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ConfigurationError
from memdream.engine.providers.registry import RERANKER_BY_NAME, RerankerSpec
from memdream.engine.providers.rerank.base import Reranker
from memdream.engine.providers.resolve import env_value


def reranker_key(spec: RerankerSpec, settings: Settings) -> str:
    """DREAM_RERANKER_API_KEY, else the service's own variable. Never
    OPENAI_API_KEY: no reranker is OpenAI's."""
    if settings.reranker_api_key:
        return settings.reranker_api_key
    return env_value(spec.key_env) if spec.key_env else ""


def build_reranker(settings: Settings) -> Reranker | None:
    name = settings.reranker_provider
    if name == "none":
        return None
    spec = RERANKER_BY_NAME[name]
    model = settings.reranker_model or spec.model
    if not model:
        raise ConfigurationError(
            f"{spec.label} reranking needs a model: rerank=\"{name}:<model>\" or "
            "DREAM_RERANKER_MODEL."
        )

    if name == "fake":
        from memdream.engine.providers.rerank.fake import FakeReranker

        return FakeReranker(model)

    if name == "local":
        from memdream.engine.providers.rerank.local import LocalCrossEncoderReranker

        return LocalCrossEncoderReranker(model=model)

    key = reranker_key(spec, settings)

    if name == "litellm":
        from memdream.engine.providers.rerank.litellm_adapter import LiteLLMReranker

        return LiteLLMReranker(model=model, api_key=key,
                               timeout=settings.reranker_timeout_seconds)

    if not key:
        raise ConfigurationError(
            f"{spec.label} reranking needs an API key: export {spec.key_env}, or set "
            "DREAM_RERANKER_API_KEY. For reranking with no key, use rerank=\"local\"."
        )
    from memdream.engine.providers.rerank.http import HTTPReranker

    return HTTPReranker(spec, api_key=key, model=model,
                        base_url=settings.reranker_base_url,
                        timeout=settings.reranker_timeout_seconds)
