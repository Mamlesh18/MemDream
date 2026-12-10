"""OpenAI-style providers adapt to what each model accepts.

Reasoning models (OpenAI's GPT-6 line, Kimi K3, gpt-oss) reject parameters
older chat models took for granted, and spend output tokens thinking. Rather
than a table of which model rejects what (stale within months), the client
drops or renames a parameter the first time the endpoint rejects it, and gives
a truncated reasoning model one retry with room to finish.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from memdream.engine.core.config import LLMSettings
from memdream.engine.core.exceptions import LLMResponseError, ProviderError
from memdream.engine.providers.llm._openai_style import (
    THINKING_HEADROOM,
    OpenAIStyleLLMProvider,
)

pytestmark = pytest.mark.asyncio


class Decision(BaseModel):
    decision: str


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content, finish_reason="stop"):
        self.message = _Message(content)
        self.finish_reason = finish_reason


class _Response:
    def __init__(self, content='{"decision": "ADD"}', finish_reason="stop"):
        self.choices = [_Choice(content, finish_reason)]
        self.usage = None


class _Completions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(dict(kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class _Client:
    def __init__(self, replies):
        self.chat = type("_Chat", (), {})()
        self.chat.completions = _Completions(replies)


class _BadRequest(Exception):
    status_code = 400


def _provider(replies, **kwargs):
    client = _Client(replies)
    settings = kwargs.pop("settings", LLMSettings(max_retries=1))
    provider = OpenAIStyleLLMProvider(client=client, model="m", label="test",
                                      settings=settings, **kwargs)
    return provider, client.chat.completions


async def _decide(provider):
    return await provider.generate_json(system="s", user="u", response_model=Decision)


async def test_a_rejected_temperature_is_dropped_for_good():
    provider, api = _provider([
        _BadRequest("Unsupported value: 'temperature' does not support 0.1 with this model."),
        _Response(), _Response(),
    ])

    await _decide(provider)
    await _decide(provider)

    assert "temperature" in api.calls[0]
    assert "temperature" not in api.calls[1]
    assert "temperature" not in api.calls[2]  # remembered, not rediscovered


async def test_max_tokens_is_renamed_when_the_model_asks():
    provider, api = _provider([
        _BadRequest("Unsupported parameter: 'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead."),
        _Response(),
    ])

    await _decide(provider)

    assert "max_completion_tokens" in api.calls[1] and "max_tokens" not in api.calls[1]


async def test_openai_itself_starts_with_max_completion_tokens():
    provider, api = _provider([_Response()], token_param="max_completion_tokens")

    await _decide(provider)

    assert "max_completion_tokens" in api.calls[0] and "max_tokens" not in api.calls[0]


async def test_adapting_does_not_use_up_retries():
    """max_retries=1: three rejections in a row still end in a real answer."""
    provider, api = _provider([
        _BadRequest("'response_format' is not supported"),
        _BadRequest("'temperature' is not supported with this model"),
        _BadRequest("'max_tokens' is not supported; use 'max_completion_tokens'"),
        _Response(),
    ])

    result = await _decide(provider)

    assert result.data.decision == "ADD"
    assert set(api.calls[-1]) == {"model", "messages", "max_completion_tokens"}


async def test_a_truncated_reasoning_model_gets_one_retry_with_room():
    provider, api = _provider([_Response("", finish_reason="length"), _Response()])

    result = await _decide(provider)

    assert result.data.decision == "ADD"
    assert api.calls[0]["max_tokens"] == LLMSettings().max_output_tokens
    assert api.calls[1]["max_tokens"] == THINKING_HEADROOM


async def test_truncation_at_full_room_is_named_not_retried_forever():
    provider, api = _provider([_Response("", finish_reason="length")] * 2)

    with pytest.raises(LLMResponseError, match="truncated"):
        await _decide(provider)

    assert len(api.calls) == 2


async def test_an_unrelated_error_is_not_mistaken_for_a_parameter_problem():
    provider, api = _provider([_BadRequest("invalid api key")])

    with pytest.raises(ProviderError, match="invalid api key"):
        await _decide(provider)

    assert len(api.calls) == 1


async def test_reasoning_effort_is_sent_only_when_set():
    plain, plain_api = _provider([_Response()])
    await _decide(plain)
    assert "reasoning_effort" not in plain_api.calls[0]

    low, low_api = _provider([_Response()],
                             settings=LLMSettings(max_retries=1, reasoning_effort="low"))
    await _decide(low)
    assert low_api.calls[0]["reasoning_effort"] == "low"


async def test_an_endpoint_without_reasoning_effort_drops_it():
    provider, api = _provider(
        [_BadRequest("Unrecognized request argument supplied: reasoning_effort"), _Response()],
        settings=LLMSettings(max_retries=1, reasoning_effort="low"),
    )

    await _decide(provider)

    assert "reasoning_effort" not in api.calls[1]
