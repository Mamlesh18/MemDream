"""OpenAI-compatible providers: configuration resolution and key safety.

These are one integration with many base URLs, not many integrations. The
tests here are about *resolution* — the right URL, model and key, and an
actionable message when something is missing. `test_provider_registry.py` runs
every registered provider over the wire against a fake HTTP server.
"""

from __future__ import annotations

import pytest

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.providers.embeddings.openai_compatible import (
    from_settings as embeddings_from_settings,
)
from memdream.engine.providers.registry import PROVIDERS
from memdream.engine.providers.resolve import chat_endpoint

pytestmark = pytest.mark.asyncio

CHAT_ONLY = sorted(p.name for p in PROVIDERS if p.chat and not p.embeddings)


def _settings(**overrides) -> Settings:
    base = {"env": "test", "identity_salt": "t", "openai_api_key": "sk-test",
            "_env_file": None}
    return Settings(**{**base, **overrides})


@pytest.fixture(autouse=True)
def _no_ambient_keys(monkeypatch, tmp_path):
    """Keys exported in the developer's shell, or a .env in the working
    directory, must not decide whether these tests pass."""
    monkeypatch.chdir(tmp_path)
    for provider in PROVIDERS:
        if provider.key_env:
            monkeypatch.delenv(provider.key_env, raising=False)


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("provider", "expected_host"),
    [
        ("openai", "api.openai.com"),
        ("ollama", "localhost:11434"),
        ("together", "api.together.xyz"),
        ("fireworks", "api.fireworks.ai"),
        ("openrouter", "openrouter.ai"),
    ],
)
async def test_each_named_provider_resolves_to_its_endpoint(provider, expected_host):
    endpoint = chat_endpoint(provider, _settings(llm_api_key="k"))
    assert expected_host in endpoint.base_url
    assert endpoint.model, "every preset must name a default model"


async def test_explicit_configuration_overrides_the_preset():
    settings = _settings(
        openai_base_url="https://my-proxy.internal/v1", openai_chat_model="my-model"
    )
    endpoint = chat_endpoint("openai", settings)

    assert endpoint.base_url == "https://my-proxy.internal/v1"
    assert endpoint.model == "my-model"


async def test_ollama_needs_no_api_key():
    """The reason this matters: MemDream runs fully local, no key, no cost."""
    endpoint = chat_endpoint("ollama", _settings(openai_api_key=""))

    assert "localhost" in endpoint.base_url
    assert endpoint.api_key == ""
    assert endpoint.model


async def test_the_providers_own_variable_is_picked_up(monkeypatch):
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-from-environment")
    assert chat_endpoint("together", _settings()).api_key == "tg-from-environment"


async def test_the_providers_own_variable_is_read_from_dotenv(tmp_path):
    """Settings read .env; a provider key kept beside them must be found too."""
    (tmp_path / ".env").write_text("TOGETHER_API_KEY=tg-from-dotenv\n", encoding="utf-8")
    assert chat_endpoint("together", _settings()).api_key == "tg-from-dotenv"


async def test_an_explicit_key_beats_the_environment(monkeypatch):
    monkeypatch.setenv("TOGETHER_API_KEY", "tg-from-environment")
    endpoint = chat_endpoint("together", _settings(llm_api_key="tg-explicit"))
    assert endpoint.api_key == "tg-explicit"


async def test_an_openai_key_is_never_sent_to_a_third_party():
    """OPENAI_API_KEY is exported almost everywhere. Sending it to OpenRouter
    or Together would hand an OpenAI credential to another company."""
    third_parties = [
        p.name for p in PROVIDERS
        if p.adapter == "openai" and p.requires_key and p.name != "openai"
    ]
    assert third_parties
    for name in third_parties:
        with pytest.raises(ProviderError):
            chat_endpoint(name, _settings(openai_api_key="sk-openai-secret"))


async def test_openai_compatible_endpoints_may_use_the_openai_key():
    """A self-hosted proxy you configured is yours to send it to."""
    endpoint = chat_endpoint(
        "openai_compatible",
        _settings(openai_base_url="http://vllm.internal/v1", openai_chat_model="m"),
    )
    assert endpoint.api_key == "sk-test"


async def test_missing_key_names_the_variable_and_the_local_alternative():
    with pytest.raises(ProviderError) as exc:
        chat_endpoint("together", _settings(openai_api_key=""))

    message = str(exc.value)
    assert "TOGETHER_API_KEY" in message
    assert "DREAM_LLM_API_KEY" in message
    assert "ollama" in message


async def test_the_generic_escape_hatch_requires_full_configuration():
    with pytest.raises(ProviderError, match="base URL"):
        chat_endpoint("openai_compatible", _settings())

    endpoint = chat_endpoint(
        "openai_compatible",
        _settings(openai_base_url="http://vllm.internal/v1", openai_chat_model="mistral"),
    )
    assert endpoint.base_url == "http://vllm.internal/v1"
    assert endpoint.model == "mistral"


async def test_unknown_provider_is_rejected():
    with pytest.raises(ProviderError, match="Unknown"):
        chat_endpoint("not-a-real-provider", _settings())


# --------------------------------------------------------------------------- #
# Chat-only services
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("provider", CHAT_ONLY)
async def test_chat_only_services_reject_embeddings_clearly(provider):
    """A puzzling 404 on the first write, turned into a clear startup message."""
    with pytest.raises(ProviderError) as exc:
        embeddings_from_settings(_settings(), provider)

    message = str(exc.value)
    assert "DREAM_EMBEDDING_PROVIDER" in message
    assert "does not have to match" in message


async def test_llm_and_embedding_providers_are_independent():
    """Claude for chat with OpenAI for embeddings is a normal pairing."""
    settings = _settings(llm_provider="anthropic", embedding_provider="openai")
    assert settings.llm_provider == "anthropic"
    assert settings.embedding_provider == "openai"


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


async def test_provider_reports_a_label_that_identifies_the_service():
    from memdream.engine.providers.llm.openai_compatible import OpenAICompatibleLLMProvider

    provider = OpenAICompatibleLLMProvider(
        base_url="https://api.together.xyz/v1",
        api_key="tg-test",
        model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        label="together",
    )
    # Metrics, audit rows and logs all key off this.
    assert provider.model_name == "together:meta-llama/Llama-3.3-70B-Instruct-Turbo"
    await provider.close()


async def test_embedding_provider_reports_its_dimensions():
    from memdream.engine.providers.embeddings.openai_compatible import (
        OpenAICompatibleEmbeddingProvider,
    )

    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://localhost:11434/v1",
        api_key="",
        model="nomic-embed-text",
        dimensions=768,
        label="ollama",
        supports_dimensions=False,
    )
    assert provider.dimensions == 768
    assert provider.model_name == "ollama:nomic-embed-text"
    await provider.close()
