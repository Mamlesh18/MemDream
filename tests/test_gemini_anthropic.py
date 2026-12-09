"""Gemini and Anthropic: the two providers that need their own SDK.

Everything else in MemDream speaks the OpenAI wire format and shares one
implementation. These two do not, and the reason is the same in both cases —
**guaranteed structured output**. Every Dream decision has to satisfy a Pydantic
schema, so a provider that can only be *asked* for JSON costs a repair round-trip
on every malformed reply:

    gemini      response_mime_type="application/json" is a decoding constraint,
                which the OpenAI-compatible shim does not reliably expose (nor
                does it always populate token usage, and cost is reported per
                operation here).
    anthropic   current Claude models reject sampling parameters and assistant
                prefill, always think, and can refuse; the adapter is built
                around those rules (see llm/anthropic.py).

So the tests below concentrate on configuration resolution and on those two
mechanisms. The transport itself — retries, metrics, the repair round-trip — is
the same shape as the shared base and is covered by `test_llm_provider.py`.

The SDKs are optional extras, so anything needing one is skipped when it is not
installed rather than failing the suite.
"""

from __future__ import annotations

import pytest

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ConfigurationError, ProviderError
from memdream.engine.providers.embeddings.factory import build_embedding_provider
from memdream.engine.providers.llm.factory import build_llm_provider

pytestmark = pytest.mark.asyncio


def _settings(**overrides) -> Settings:
    return Settings(env="test", identity_salt="t", **overrides)


# --------------------------------------------------------------------------- #
# Configuration — no SDK needed
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
async def test_both_are_selectable_as_llm_providers(provider):
    assert _settings(llm_provider=provider).llm_provider == provider


async def test_gemini_is_selectable_for_embeddings_but_anthropic_is_not():
    """Anthropic has no embeddings API, so it must not be offerable as one."""
    assert _settings(embedding_provider="gemini").embedding_provider == "gemini"

    with pytest.raises(ValueError):
        _settings(embedding_provider="anthropic")


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("gemini_chat_model", "gemini-3.6-flash"),
        ("gemini_embedding_model", "gemini-embedding-001"),
        ("anthropic_model", "claude-opus-5-5"),
    ],
)
async def test_defaults_name_a_real_model(field, expected):
    """So a deployment that sets only an API key still boots."""
    assert getattr(_settings(), field) == expected


async def test_gemini_embeddings_default_to_a_narrower_vector():
    """768 rather than the maximum: every write runs a similarity search, and a
    narrower vector is cheaper to store and faster to compare."""
    assert _settings().gemini_embedding_dimensions == 768


@pytest.mark.parametrize(
    ("env_var", "field"),
    [
        ("GOOGLE_API_KEY", "gemini_api_key"),
        ("GEMINI_API_KEY", "gemini_api_key"),
        ("DREAM_GEMINI_API_KEY", "gemini_api_key"),
        ("ANTHROPIC_API_KEY", "anthropic_api_key"),
        ("DREAM_ANTHROPIC_API_KEY", "anthropic_api_key"),
    ],
)
async def test_conventional_env_vars_are_read(monkeypatch, env_var, field):
    """Someone who already exported ANTHROPIC_API_KEY should not have to
    redeclare it under a DREAM_ prefix."""
    monkeypatch.setenv(env_var, "key-from-environment")
    settings = Settings(env="test", identity_salt="t")
    assert getattr(settings, field) == "key-from-environment"


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
async def test_factory_has_a_branch_for_each(provider):
    """A selectable provider with no factory branch is dead configuration. The
    call is expected to fail — no key, possibly no SDK — but never with
    an unknown-provider error."""
    with pytest.raises(ProviderError) as exc:
        build_llm_provider(_settings(llm_provider=provider))

    assert not isinstance(exc.value, ConfigurationError)


async def test_gemini_embedding_factory_has_a_branch():
    with pytest.raises(ProviderError) as exc:
        build_embedding_provider(_settings(embedding_provider="gemini"))

    assert not isinstance(exc.value, ConfigurationError)


@pytest.mark.parametrize(
    ("provider", "module", "expected_variable"),
    [
        ("gemini", "google.genai", "GOOGLE_API_KEY"),
        ("anthropic", "anthropic", "ANTHROPIC_API_KEY"),
    ],
)
async def test_a_missing_key_names_the_variable_to_set(provider, module, expected_variable):
    """The error a first-time user is most likely to hit, so it must say what
    to do rather than only what went wrong."""
    pytest.importorskip(module, reason=f"{provider} SDK not installed")

    with pytest.raises(ProviderError) as exc:
        build_llm_provider(_settings(llm_provider=provider))

    assert expected_variable in str(exc.value)


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #


async def test_gemini_labels_itself_for_metrics_and_audit():
    pytest.importorskip("google.genai")
    from memdream.engine.providers.llm.gemini import GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k", model="gemini-3.6-flash")
    # Metrics, audit rows and logs all key off this.
    assert provider.model_name == "gemini:gemini-3.6-flash"


async def test_gemini_embeddings_report_the_configured_width():
    pytest.importorskip("google.genai")
    from memdream.engine.providers.embeddings.gemini import GeminiEmbeddingProvider

    provider = GeminiEmbeddingProvider(api_key="k", dimensions=1536)

    assert provider.dimensions == 1536
    assert provider.model_name == "gemini:gemini-embedding-001"


def _capture_gemini_config(monkeypatch, provider) -> dict:
    captured: dict = {}

    async def fake_generate(*, model, contents, config):
        captured["config"] = config
        raise RuntimeError("stop here - only the request is under test")

    monkeypatch.setattr(provider._client.aio.models, "generate_content", fake_generate)
    return captured


async def test_gemini_asks_for_json_as_a_decoding_constraint(monkeypatch):
    """The whole reason the native SDK is used instead of the OpenAI shim."""
    pytest.importorskip("google.genai")
    from memdream.engine.providers.llm.gemini import GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k")
    captured = _capture_gemini_config(monkeypatch, provider)

    with pytest.raises(ProviderError):
        await provider._call("system", "user", 100)

    assert captured["config"].response_mime_type == "application/json"
    assert captured["config"].system_instruction == "system"


async def test_gemini_3_gets_no_temperature_and_room_to_think(monkeypatch):
    """Gemini 3 ignores temperature (later models reject it) and bills
    thinking as output, so a small ceiling would cut the answer off."""
    pytest.importorskip("google.genai")
    from memdream.engine.providers.llm.gemini import THINKING_HEADROOM, GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k")
    captured = _capture_gemini_config(monkeypatch, provider)

    with pytest.raises(ProviderError):
        await provider._call("system", "user", 100)

    assert captured["config"].temperature is None
    assert captured["config"].max_output_tokens == THINKING_HEADROOM
    assert captured["config"].thinking_config is None  # the model's own default


async def test_gemini_reasoning_effort_becomes_thinking_level(monkeypatch):
    pytest.importorskip("google.genai")
    from google.genai import types

    if "thinking_level" not in types.ThinkingConfig.model_fields:
        pytest.skip("google-genai < 3.0 (memdream[gemini] requires 3.0+)")
    from memdream.engine.core.config import LLMSettings
    from memdream.engine.providers.llm.gemini import GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k", settings=LLMSettings(reasoning_effort="low"))
    captured = _capture_gemini_config(monkeypatch, provider)

    with pytest.raises(ProviderError):
        await provider._call("system", "user", 100)

    assert str(captured["config"].thinking_config.thinking_level).endswith("LOW")


async def test_gemini_embeddings_are_normalised(monkeypatch):
    """Matryoshka-truncated vectors are not unit length, and every vector store
    here uses inner product assuming they are — so an un-normalised vector would
    quietly distort every similarity score."""
    pytest.importorskip("google.genai")
    from memdream.engine.providers.embeddings.gemini import GeminiEmbeddingProvider

    provider = GeminiEmbeddingProvider(api_key="k", dimensions=3)

    class _Embedding:
        values = [3.0, 4.0, 0.0]  # length 5, deliberately not unit

    class _Response:
        embeddings = [_Embedding()]
        metadata = None

    async def fake_embed(*, model, contents, config):
        return _Response()

    monkeypatch.setattr(provider._client.aio.models, "embed_content", fake_embed)

    vector = await provider.embed("anything")

    assert vector == pytest.approx([0.6, 0.8, 0.0])


async def test_gemini_says_when_it_returned_nothing(monkeypatch):
    """A safety block produces an empty response. Saying so beats a
    no-JSON-found error several frames further down."""
    pytest.importorskip("google.genai")
    from memdream.engine.core.exceptions import LLMResponseError
    from memdream.engine.providers.llm.gemini import GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k")

    class _Blocked:
        text = ""
        usage_metadata = None
        candidates = []
        prompt_feedback = "BLOCKED_SAFETY"

    async def fake_generate(*, model, contents, config):
        return _Blocked()

    monkeypatch.setattr(provider._client.aio.models, "generate_content", fake_generate)

    with pytest.raises(LLMResponseError, match="BLOCKED_SAFETY"):
        await provider._call("system", "user", 100)


async def test_gemini_names_truncation(monkeypatch):
    pytest.importorskip("google.genai")
    from memdream.engine.core.exceptions import LLMResponseError
    from memdream.engine.providers.llm.gemini import GeminiLLMProvider

    provider = GeminiLLMProvider(api_key="k")

    class _Candidate:
        finish_reason = "FinishReason.MAX_TOKENS"

    class _Truncated:
        text = '{"decision": "AD'
        usage_metadata = None
        candidates = [_Candidate()]

    async def fake_generate(*, model, contents, config):
        return _Truncated()

    monkeypatch.setattr(provider._client.aio.models, "generate_content", fake_generate)

    with pytest.raises(LLMResponseError, match="truncated"):
        await provider._call("system", "user", 100)


# --------------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------------- #


class _Usage:
    input_tokens = 10
    output_tokens = 5


def _claude_response(text: str = "", *, stop_reason: str = "end_turn", thinking: bool = True):
    blocks = []
    if thinking:
        # Current models always think; the thinking block comes first and
        # carries no answer text.
        blocks.append(type("_Thinking", (), {"type": "thinking", "thinking": ""})())
    if text:
        blocks.append(type("_Text", (), {"type": "text", "text": text})())
    return type("_Response", (), {"content": blocks, "usage": _Usage(),
                                   "stop_reason": stop_reason, "stop_details": None})()


def _claude(monkeypatch, replies, **kwargs):
    pytest.importorskip("anthropic")
    from memdream.engine.providers.llm.anthropic import AnthropicLLMProvider

    provider = AnthropicLLMProvider(api_key="k", **kwargs)
    calls: list[dict] = []
    replies = list(replies)

    async def fake_create(**request):
        calls.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    # Patched on the client, so no request can reach the network.
    monkeypatch.setattr(provider._client.beta.messages, "create", fake_create)
    return provider, calls


def _decision_model():
    from pydantic import BaseModel

    class Decision(BaseModel):
        decision: str

    return Decision


async def test_anthropic_labels_itself_for_metrics_and_audit():
    pytest.importorskip("anthropic")
    from memdream.engine.providers.llm.anthropic import AnthropicLLMProvider

    provider = AnthropicLLMProvider(api_key="k", model="claude-sonnet-5-5")
    assert provider.model_name == "anthropic:claude-sonnet-5-5"
    await provider.close()


async def test_anthropic_request_follows_the_current_api(monkeypatch):
    """Current Claude models return a 400 for temperature and for an assistant
    prefill, and always think, so thinking needs room within max_tokens."""
    from memdream.engine.providers.llm.anthropic import THINKING_HEADROOM

    provider, calls = _claude(monkeypatch, [_claude_response('{"decision": "NOOP"}')])

    result = await provider.generate_json(
        system="decide", user="I like biryani.", response_model=_decision_model()
    )

    (request,) = calls
    assert "temperature" not in request
    assert request["messages"] == [{"role": "user", "content": "I like biryani."}]
    assert request["max_tokens"] == THINKING_HEADROOM
    assert "output_config" not in request  # the model's own effort default
    assert "JSON" in request["system"]
    # Thinking blocks are skipped; only the text answer is parsed.
    assert result.data.decision == "NOOP"
    assert result.usage["total_tokens"] == 15
    await provider.close()


async def test_anthropic_uses_server_side_fallback_where_supported(monkeypatch):
    opus, opus_calls = _claude(monkeypatch, [_claude_response('{"decision": "ADD"}')],
                               model="claude-opus-5-5")
    await opus.generate_json(system="s", user="u", response_model=_decision_model())
    assert opus_calls[0]["fallbacks"] == "default"
    assert opus_calls[0]["betas"] == ["server-side-fallback-2026-07-01"]

    haiku, haiku_calls = _claude(monkeypatch, [_claude_response('{"decision": "ADD"}')],
                                 model="claude-haiku-5-5")
    await haiku.generate_json(system="s", user="u", response_model=_decision_model())
    assert "fallbacks" not in haiku_calls[0]
    assert "betas" not in haiku_calls[0]


async def test_anthropic_drops_the_fallback_if_the_account_cannot_use_it(monkeypatch):
    rejected = RuntimeError("400 invalid_request_error: fallbacks is not available")
    provider, calls = _claude(monkeypatch, [rejected, _claude_response('{"decision": "ADD"}')])

    result = await provider.generate_json(system="s", user="u", response_model=_decision_model())

    assert result.data.decision == "ADD"
    assert "fallbacks" in calls[0] and "fallbacks" not in calls[1]


async def test_anthropic_reasoning_effort_is_sent_as_output_config(monkeypatch):
    from memdream.engine.core.config import LLMSettings

    provider, calls = _claude(monkeypatch, [_claude_response('{"decision": "ADD"}')],
                              settings=LLMSettings(reasoning_effort="low"))
    await provider.generate_json(system="s", user="u", response_model=_decision_model())

    assert calls[0]["output_config"] == {"effort": "low"}


async def test_anthropic_repairs_a_response_that_fails_validation(monkeypatch):
    """One repair round-trip, with the validation error fed back, ending on a
    user turn (prefill is a 400), and the tokens from both calls counted."""
    provider, calls = _claude(monkeypatch, [_claude_response('{"wrong_field": 1}'),
                                            _claude_response('{"decision": "ADD"}')])

    result = await provider.generate_json(
        system="decide", user="I like biryani.", response_model=_decision_model()
    )

    assert result.repaired is True
    assert result.data.decision == "ADD"
    assert result.usage["total_tokens"] == 30
    assert [m["role"] for m in calls[1]["messages"]] == ["user", "assistant", "user"]
    await provider.close()


async def test_anthropic_names_a_refusal(monkeypatch):
    from memdream.engine.core.exceptions import LLMResponseError

    provider, _ = _claude(monkeypatch, [_claude_response(stop_reason="refusal")])

    with pytest.raises(LLMResponseError, match="refusal"):
        await provider._call("system", [{"role": "user", "content": "hi"}], 100)


async def test_anthropic_names_truncation_rather_than_letting_json_fail(monkeypatch):
    """max_tokens truncation produces unterminated JSON. Naming the cause is
    actionable; a parse error at character 811 is not."""
    from memdream.engine.core.exceptions import LLMResponseError

    provider, _ = _claude(monkeypatch, [_claude_response(stop_reason="max_tokens")])

    with pytest.raises(LLMResponseError, match="MAX_OUTPUT_TOKENS"):
        await provider._call("system", [{"role": "user", "content": "hi"}], 100)

    await provider.close()
