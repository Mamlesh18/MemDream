"""The provider registry, and one contract every registered provider must pass.

Adding a provider is one registry entry. These tests are why that is safe: every
OpenAI-compatible provider is driven over the wire against a fake HTTP server —
the real `openai` client, the real request — and checked for the things that go
wrong when a provider is added by hand:

* the request goes to that service's host, at the right path;
* it carries that service's key, and never someone else's;
* it names the default model, and asks for JSON only where supported;
* embeddings come back at the advertised width.

Plus the wiring: every name is selectable in settings, usable in the SDK
shorthand, documented in docs/providers.md, and every vector store has a
factory branch. A new provider passes all of it with no new test code.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
from pydantic import BaseModel

from memdream.engine.core.config import Settings
from memdream.engine.core.shorthand import expand
from memdream.engine.providers import registry
from memdream.engine.providers.registry import PROVIDERS, VECTOR_STORES

OPENAI_STYLE = [p for p in PROVIDERS if p.adapter == "openai"]
OPENAI_CHAT = [p for p in OPENAI_STYLE if p.chat is not None]
OPENAI_EMBEDDINGS = [p for p in OPENAI_STYLE if p.embeddings is not None]

#: For the one provider that has no endpoint of its own.
CUSTOM = {"openai_base_url": "http://proxy.internal/v1",
          "openai_chat_model": "custom-chat", "openai_embedding_model": "custom-embed"}


def _settings(**overrides) -> Settings:
    return Settings(**{"env": "test", "identity_salt": "t", "openai_api_key": "",
                       "_env_file": None, **overrides})


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no stray .env
    for provider in PROVIDERS:
        if provider.key_env:
            monkeypatch.delenv(provider.key_env, raising=False)


class _Wire:
    """A fake OpenAI-compatible server that records what it was sent."""

    def __init__(self, dimensions: int = 8) -> None:
        self.requests: list[httpx.Request] = []
        self.dimensions = dimensions

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/embeddings"):
            inputs = json.loads(request.content)["input"]
            inputs = inputs if isinstance(inputs, list) else [inputs]
            return httpx.Response(200, json={
                "object": "list",
                "data": [{"object": "embedding", "index": i,
                          "embedding": [0.1] * self.dimensions} for i in range(len(inputs))],
                "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"answer": "ok"}'}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        })


@pytest.fixture
def wire(monkeypatch):
    """Route the real `openai` client through the fake server."""
    import openai

    server = _Wire()
    real = openai.AsyncOpenAI

    class Routed(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(server))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(openai, "AsyncOpenAI", Routed)
    return server


class Answer(BaseModel):
    answer: str


def _keyed(provider, monkeypatch) -> dict:
    """Give the provider its own key, plus an OpenAI key that must not leak."""
    overrides = dict(CUSTOM) if provider.name == "openai_compatible" else {}
    if provider.key_env and provider.key_env != "OPENAI_API_KEY":
        monkeypatch.setenv(provider.key_env, f"key-for-{provider.name}")
        overrides["openai_api_key"] = "sk-openai-must-not-leak"
    elif provider.name in ("openai", "openai_compatible"):
        overrides["openai_api_key"] = f"key-for-{provider.name}"
    # Providers that make you name a model (or an embedding width).
    if provider.chat is not None and not provider.chat.model:
        overrides.setdefault("openai_chat_model", "named-chat")
    if provider.embeddings is not None:
        if not provider.embeddings.model:
            overrides.setdefault("openai_embedding_model", "named-embed")
        if not provider.embeddings.dimensions:
            overrides["openai_embedding_dimensions"] = 8
    return overrides


def _chat_model(provider, overrides: dict) -> str:
    return provider.chat.model or overrides["openai_chat_model"]


# --------------------------------------------------------------------------- #
# Over the wire
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", OPENAI_CHAT, ids=lambda p: p.name)
async def test_every_chat_provider_speaks_to_its_own_endpoint(provider, wire, monkeypatch):
    from memdream.engine.providers.llm.factory import build_llm_provider

    overrides = _keyed(provider, monkeypatch)
    llm = build_llm_provider(_settings(llm_provider=provider.name, **overrides))
    result = await llm.generate_json(system="s", user="u", response_model=Answer)
    await llm.close()

    assert result.data.answer == "ok"
    request = wire.requests[0]
    expected = urlparse(provider.base_url or CUSTOM["openai_base_url"])
    assert request.url.host == expected.hostname
    assert request.url.path == f"{expected.path.rstrip('/')}/chat/completions"

    sent_key = request.headers["authorization"].removeprefix("Bearer ")
    if provider.requires_key or provider.name == "openai_compatible":
        assert sent_key == f"key-for-{provider.name}"
    assert "sk-openai-must-not-leak" not in sent_key

    body = json.loads(request.content)
    assert body["model"] == _chat_model(provider, overrides)
    assert ("response_format" in body) == provider.chat.json_mode
    # A service that fixes sampling rejects any temperature (Kimi K3).
    assert ("temperature" in body) == (not provider.chat.fixed_sampling)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", OPENAI_EMBEDDINGS, ids=lambda p: p.name)
async def test_every_embedding_provider_speaks_to_its_own_endpoint(provider, wire, monkeypatch):
    from memdream.engine.providers.embeddings.factory import build_embedding_provider

    overrides = _keyed(provider, monkeypatch)
    width = provider.embeddings.dimensions or overrides["openai_embedding_dimensions"]
    wire.dimensions = width
    embedder = build_embedding_provider(
        _settings(embedding_provider=provider.name, **overrides)
    )
    vector = await embedder.embed("hello")
    await embedder.close()

    assert len(vector) == width == embedder.dimensions
    request = wire.requests[0]
    expected = urlparse(provider.base_url or CUSTOM["openai_base_url"])
    assert request.url.host == expected.hostname
    assert request.url.path == f"{expected.path.rstrip('/')}/embeddings"
    assert "sk-openai-must-not-leak" not in request.headers["authorization"]

    body = json.loads(request.content)
    assert body["model"] == (provider.embeddings.model or overrides["openai_embedding_model"])
    assert ("dimensions" in body) == provider.embeddings.send_dimensions


# --------------------------------------------------------------------------- #
# The registry itself
# --------------------------------------------------------------------------- #


def test_names_are_unique_and_lowercase():
    names = [p.name for p in PROVIDERS]
    assert len(names) == len(set(names))
    assert all(n == n.lower() and " " not in n for n in names)


@pytest.mark.parametrize("provider", OPENAI_STYLE, ids=lambda p: p.name)
def test_every_hosted_service_names_its_key_and_uses_https(provider):
    if provider.requires_key:
        assert provider.key_env, "a key nobody can find is a key nobody can set"
    if provider.base_url and "localhost" not in provider.base_url:
        assert provider.base_url.startswith("https://")


def test_settings_accept_exactly_the_registered_names():
    def literal(field: str) -> set[str]:
        return set(Settings.model_fields[field].annotation.__args__)

    assert literal("llm_provider") == set(registry.LLM_PROVIDERS)
    assert literal("embedding_provider") == set(registry.EMBEDDING_PROVIDERS)
    assert literal("vector_provider") == set(registry.VECTOR_PROVIDERS)


@pytest.mark.parametrize("name", registry.LLM_PROVIDERS)
def test_every_chat_provider_works_in_the_shorthand(name):
    resolved = expand({"llm": f"{name}:some-model"})
    assert resolved["llm_provider"] == name
    field = registry.CHAT_MODEL_FIELD[registry.BY_NAME[name].adapter]
    if field:
        assert resolved[field] == "some-model"


@pytest.mark.parametrize("name", registry.EMBEDDING_PROVIDERS)
def test_every_embedding_provider_works_in_the_shorthand(name):
    resolved = expand({"embeddings": f"{name}:some-model:64"})
    assert resolved["embedding_provider"] == name


def test_a_chat_only_provider_in_embeddings_says_so():
    from memdream.engine.core.exceptions import ConfigurationError

    chat_only = next(p.name for p in PROVIDERS if p.chat and p.embeddings is None)
    with pytest.raises(ConfigurationError, match="does not have to match"):
        expand({"embeddings": f"{chat_only}:x"})


@pytest.mark.parametrize("spec", VECTOR_STORES, ids=lambda s: s.name)
def test_every_vector_store_has_a_factory_branch(spec):
    source = (Path(registry.__file__).parent / "vector_store" / "factory.py").read_text(
        encoding="utf-8"
    )
    assert f'name == "{spec.name}"' in source, f"{spec.name} is selectable but never built"


def test_native_adapter_defaults_match_settings():
    """The docs show the registry's defaults; they must be what actually runs."""
    defaults = Settings(_env_file=None)
    assert registry.BY_NAME["anthropic"].chat.model == defaults.anthropic_model
    assert registry.BY_NAME["gemini"].chat.model == defaults.gemini_chat_model
    gemini = registry.BY_NAME["gemini"].embeddings
    assert gemini.model == defaults.gemini_embedding_model
    assert gemini.dimensions == defaults.gemini_embedding_dimensions


def test_the_providers_page_is_up_to_date():
    from memdream.engine.providers.docs import DOC_PATH, render

    assert DOC_PATH.read_text(encoding="utf-8") == render(), (
        "docs/providers.md is stale: run python -m memdream.engine.providers.docs"
    )


@pytest.mark.parametrize(
    "provider", [p for p in OPENAI_CHAT if not p.chat.model and p.name != "openai_compatible"],
    ids=lambda p: p.name,
)
def test_a_provider_without_a_safe_default_asks_for_a_model(provider, monkeypatch):
    from memdream.engine.core.exceptions import ProviderError
    from memdream.engine.providers.resolve import chat_endpoint

    if provider.key_env:
        monkeypatch.setenv(provider.key_env, "k")
    with pytest.raises(ProviderError, match=f"{provider.name}:<model>"):
        chat_endpoint(provider.name, _settings())


@pytest.mark.parametrize(
    "provider", [p for p in OPENAI_EMBEDDINGS if not p.embeddings.dimensions],
    ids=lambda p: p.name,
)
def test_a_local_embedding_model_must_state_its_width(provider):
    from memdream.engine.core.exceptions import ProviderError
    from memdream.engine.providers.resolve import embedding_endpoint

    with pytest.raises(ProviderError, match="<dimensions>"):
        embedding_endpoint(provider.name, _settings(openai_embedding_model="m"))

    resolved = expand({"embeddings": f"{provider.name}:nomic:768"})
    endpoint = embedding_endpoint(provider.name, _settings(**{
        k: v for k, v in resolved.items() if k != "embedding_provider"
    }))
    assert (endpoint.model, endpoint.dimensions) == ("nomic", 768)


@pytest.mark.parametrize(("alias", "name"), [("grok", "xai"), ("hf", "huggingface"),
                                             ("lm-studio", "lmstudio"), ("mistralai", "mistral")])
def test_common_spellings_resolve(alias, name):
    assert expand({"llm": f"{alias}:m"})["llm_provider"] == name
