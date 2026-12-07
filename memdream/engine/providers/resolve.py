"""URL, model and key for a provider that speaks the OpenAI wire format.

Explicit configuration always wins over the registry's defaults. Keys follow
one rule, and it matters for security more than convenience:

1. `DREAM_LLM_API_KEY` / `DREAM_EMBEDDING_API_KEY`, when set — you named it
   for this provider;
2. the provider's own variable (`GROQ_API_KEY`), from the environment or `.env`;
3. `OPENAI_API_KEY` — **only** for OpenAI itself and for an `openai_compatible`
   endpoint you configured. Never for a named third party.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.providers.registry import BY_NAME, Provider, chat_only_message

#: Providers that may be sent OPENAI_API_KEY.
_OPENAI_KEY_OK = frozenset({"openai", "openai_compatible"})


@dataclass(frozen=True)
class Endpoint:
    provider: Provider
    base_url: str
    api_key: str
    model: str
    #: Embeddings only.
    dimensions: int = 0


def env_value(name: str) -> str:
    """A variable from the environment, else from `./.env` — where Settings
    reads its own values, so a key kept beside DREAM_* settings is found too."""
    value = os.environ.get(name, "")
    if value or not Path(".env").is_file():
        return value
    from dotenv import dotenv_values

    return (dotenv_values(".env").get(name) or "").strip()


def api_key(provider: Provider, settings: Settings, kind: Literal["llm", "embedding"]) -> str:
    explicit = settings.llm_api_key if kind == "llm" else settings.embedding_api_key
    if explicit:
        return explicit
    if provider.key_env:
        found = env_value(provider.key_env)
        if found:
            return found
    if provider.name in _OPENAI_KEY_OK:
        return settings.openai_api_key
    return ""


def _require(provider: Provider, key: str, kind: str) -> None:
    if not provider.requires_key or key:
        return
    setting = "DREAM_LLM_API_KEY" if kind == "llm" else "DREAM_EMBEDDING_API_KEY"
    where = f"export {provider.key_env}, or set {setting}" if provider.key_env else f"set {setting}"
    raise ProviderError(
        f"{provider.label} requires an API key: {where}. To run locally with no "
        "key, use 'ollama'."
    )


def chat_endpoint(name: str, settings: Settings) -> Endpoint:
    provider = BY_NAME.get(name)
    if provider is None or provider.chat is None or provider.adapter != "openai":
        raise ProviderError(f"Unknown OpenAI-compatible provider: {name!r}")

    base_url = settings.openai_base_url or provider.base_url
    model = settings.openai_chat_model or provider.chat.model
    if not base_url:
        raise ProviderError(f"{provider.label} needs a base URL. Set DREAM_OPENAI_BASE_URL.")
    if not model:
        raise ProviderError(
            f"{provider.label} needs a model name: llm=\"{name}:<model>\" or "
            "DREAM_OPENAI_CHAT_MODEL."
        )
    key = api_key(provider, settings, "llm")
    _require(provider, key, "llm")
    return Endpoint(provider, base_url, key, model)


def embedding_endpoint(name: str, settings: Settings) -> Endpoint:
    message = chat_only_message(name)
    if message:
        raise ProviderError(message)
    provider = BY_NAME.get(name)
    if provider is None or provider.embeddings is None or provider.adapter != "openai":
        raise ProviderError(f"Unknown embedding provider: {name!r}")

    base_url = settings.openai_base_url or provider.base_url
    model = settings.openai_embedding_model or provider.embeddings.model
    dimensions = settings.openai_embedding_dimensions or provider.embeddings.dimensions
    if not base_url or not model:
        raise ProviderError(
            f"{provider.label} needs DREAM_OPENAI_BASE_URL and an embedding model: "
            f"embeddings=\"{name}:<model>\" or DREAM_OPENAI_EMBEDDING_MODEL."
        )
    if not dimensions:
        raise ProviderError(
            f"{provider.label} embeddings need their width, which depends on the model: "
            f"embeddings=\"{name}:<model>:<dimensions>\" or DREAM_OPENAI_EMBEDDING_DIMENSIONS."
        )
    key = api_key(provider, settings, "embedding")
    _require(provider, key, "embedding")
    return Endpoint(provider, base_url, key, model, dimensions)
