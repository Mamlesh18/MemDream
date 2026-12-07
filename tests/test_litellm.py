"""LiteLLM: one optional adapter for Bedrock, Vertex AI, Cohere, Voyage and more.

A stand-in `litellm` module records each call, so these run offline and
without the extra installed. What matters: the model is passed through in
LiteLLM's own form, JSON mode is asked for but droppable, MemDream never
supplies a credential LiteLLM would not otherwise use, and both response
shapes LiteLLM has used for embeddings are read.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import BaseModel

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.shorthand import expand


class Answer(BaseModel):
    answer: str


def _settings(**overrides) -> Settings:
    return Settings(**{"env": "test", "identity_salt": "t", "openai_api_key": "sk-openai",
                       "_env_file": None, **overrides})


@pytest.fixture
def fake_litellm(monkeypatch):
    calls: list[tuple[str, dict]] = []
    module = ModuleType("litellm")

    async def acompletion(**kwargs):
        calls.append(("completion", kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content='{"answer": "ok"}'))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        )

    async def aembedding(**kwargs):
        calls.append(("embedding", kwargs))
        # Plain dicts, as older LiteLLM versions return.
        return SimpleNamespace(
            data=[{"index": i, "embedding": [0.5] * 4} for i in range(len(kwargs["input"]))],
            usage=SimpleNamespace(total_tokens=1),
        )

    module.acompletion = acompletion
    module.aembedding = aembedding
    monkeypatch.setitem(sys.modules, "litellm", module)
    return calls


@pytest.mark.asyncio
async def test_chat_passes_the_model_through_in_litellm_form(fake_litellm):
    from memdream.engine.providers.llm.factory import build_llm_provider

    settings = _settings(**expand({"llm": "litellm:bedrock/anthropic.claude-3-5-haiku-v1:0"}))
    llm = build_llm_provider(settings)
    result = await llm.generate_json(system="s", user="u", response_model=Answer)
    await llm.close()

    assert result.data.answer == "ok"
    assert llm.model_name == "litellm:bedrock/anthropic.claude-3-5-haiku-v1:0"
    kind, call = fake_litellm[0]
    assert kind == "completion"
    assert call["model"] == "bedrock/anthropic.claude-3-5-haiku-v1:0"
    assert call["response_format"] == {"type": "json_object"}
    assert call["drop_params"] is True


@pytest.mark.asyncio
async def test_no_credential_is_injected(fake_litellm):
    """LiteLLM finds each service's own key; handing it OPENAI_API_KEY would
    risk sending it to whichever service the model names."""
    from memdream.engine.providers.llm.factory import build_llm_provider

    llm = build_llm_provider(_settings(**expand({"llm": "litellm:cohere/command-r"})))
    await llm.generate_json(system="s", user="u", response_model=Answer)

    assert "api_key" not in fake_litellm[0][1]


@pytest.mark.asyncio
async def test_an_explicit_key_is_passed_through(fake_litellm):
    from memdream.engine.providers.llm.factory import build_llm_provider

    llm = build_llm_provider(
        _settings(llm_api_key="explicit", **expand({"llm": "litellm:cohere/command-r"}))
    )
    await llm.generate_json(system="s", user="u", response_model=Answer)

    assert fake_litellm[0][1]["api_key"] == "explicit"


@pytest.mark.asyncio
async def test_embeddings_read_dict_items_at_the_stated_width(fake_litellm):
    from memdream.engine.providers.embeddings.factory import build_embedding_provider

    settings = _settings(
        **expand({"embeddings": "litellm:bedrock/amazon.titan-embed-text-v2:0:4"})
    )
    embedder = build_embedding_provider(settings)
    vectors = await embedder.embed_batch(["a", "b"])

    assert embedder.dimensions == 4
    assert [len(v) for v in vectors] == [4, 4]
    kind, call = fake_litellm[0]
    assert kind == "embedding"
    assert call["model"] == "bedrock/amazon.titan-embed-text-v2:0"
    assert "dimensions" not in call


def test_chat_without_a_model_says_how_to_name_one():
    from memdream.engine.providers.llm.factory import build_llm_provider

    with pytest.raises(ProviderError, match="litellm:bedrock/"):
        build_llm_provider(_settings(llm_provider="litellm"))


def test_embeddings_without_a_width_say_so():
    from memdream.engine.providers.embeddings.factory import build_embedding_provider

    with pytest.raises(ProviderError, match="<dimensions>"):
        build_embedding_provider(
            _settings(embedding_provider="litellm", litellm_embedding_model="cohere/x")
        )


def test_missing_extra_names_the_install_command(monkeypatch):
    from memdream.engine.providers.llm.factory import build_llm_provider

    monkeypatch.setitem(sys.modules, "litellm", None)  # makes `import litellm` fail
    with pytest.raises(ProviderError, match=r"memdream\[litellm\]"):
        build_llm_provider(_settings(**expand({"llm": "litellm:cohere/command-r"})))


@pytest.mark.asyncio
async def test_close_stops_litellm_background_logging(monkeypatch):
    """LiteLLM's logging task otherwise keeps `asyncio.run` from returning."""
    import asyncio

    from memdream.engine.providers._litellm import stop_background_logging

    async def callback():
        return None

    pending = callback()
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(pending)
    stopped = []

    async def stop():
        stopped.append(True)

    worker = SimpleNamespace(stop=stop, _queue=queue)
    for name in ("litellm.litellm_core_utils", "litellm.litellm_core_utils.logging_worker"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["litellm.litellm_core_utils.logging_worker"].GLOBAL_LOGGING_WORKER = worker
    monkeypatch.setitem(sys.modules, "litellm", ModuleType("litellm"))

    await stop_background_logging()

    assert stopped == [True]
    assert queue.empty()
    assert pending.cr_frame is None  # closed, so no "never awaited" warning
