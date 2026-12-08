"""The LangChain integration, run inside real `create_agent` agents.

The chat model is a stand-in that records what it was sent and replies from a
script, so these tests check what the agent's model actually sees (memories in
the system prompt), what MemDream actually stores afterwards, and that one
user's memories never reach another's run. MemDream itself runs with its fake
providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

pytest.importorskip("langchain.agents.middleware", reason="LangChain 1.x not installed")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from memdream import AsyncMemDream, MemDream  # noqa: E402
from memdream.integrations.langchain import (  # noqa: E402
    MemDreamMiddleware,
    MemDreamRetriever,
    memdream_tools,
)

# MemDream's fake embeddings match on shared words, so each query below shares
# a word with the memory it should find. Real embeddings do not need that.
SETUP = {
    "llm": "fake", "embeddings": "fake", "vector": "memory", "database": "memory",
    "instructions": "Remember where the user lives and what they eat.", "auto_dream": False,
}


@dataclass
class Context:
    user_id: str


class ScriptedModel(BaseChatModel):
    """Replies from a script and records every prompt it was sent."""

    script: list[AIMessage] = []
    seen: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _reply(self, messages) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.script.pop(0) if self.script else AIMessage(content="ok")
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._reply(messages)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._reply(messages)

    def bind_tools(self, tools, **kwargs):
        return self


def _model(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(script=list(replies), seen=[])


def _system_text(messages) -> str:
    system = [m for m in messages if isinstance(m, SystemMessage)]
    if not system:
        return ""
    content = system[0].content
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] if isinstance(b, dict) else str(b) for b in content)


def _ask(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


@pytest.fixture
def mem():
    memory = MemDream(**SETUP)
    yield memory
    memory.close()


# --------------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------------- #


def test_the_model_sees_this_users_memories(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    model = _model()
    agent = create_agent(model, middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    agent.invoke(_ask("where do I live?"), context=Context(user_id="alice"))

    system = _system_text(model.seen[0])
    assert "What you remember about this user" in system
    assert "Bangalore" in system


def test_another_user_never_sees_them(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    model = _model()
    agent = create_agent(model, middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    agent.invoke(_ask("where do I live?"), context=Context(user_id="bob"))

    assert "Bangalore" not in _system_text(model.seen[0])


def test_the_users_message_is_remembered_after_the_run(mem):
    agent = create_agent(_model(), middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    agent.invoke(_ask("I am allergic to peanuts."), context=Context(user_id="alice"))

    found = mem.search("allergic to peanuts", user_id="alice")
    assert any("peanut" in m.content.lower() for m in found.memories)
    assert mem.search("allergic to peanuts", user_id="bob").memories == []


def test_an_existing_system_prompt_is_kept(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    model = _model()
    agent = create_agent(model, system_prompt="You are a travel agent.",
                         middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    agent.invoke(_ask("where do I live?"), context=Context(user_id="alice"))

    system = _system_text(model.seen[0])
    assert system.startswith("You are a travel agent.")
    assert "Bangalore" in system


def test_nothing_is_added_when_nothing_is_remembered(mem):
    model = _model()
    agent = create_agent(model, system_prompt="You are a travel agent.",
                         middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    agent.invoke(_ask("hello"), context=Context(user_id="alice"))

    assert _system_text(model.seen[0]) == "You are a travel agent."


def test_recall_and_remember_can_be_turned_off(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    model = _model()
    agent = create_agent(model, middleware=[MemDreamMiddleware(mem, recall=False, remember=False)],
                         context_schema=Context)

    agent.invoke(_ask("I am allergic to peanuts."), context=Context(user_id="alice"))

    assert "Bangalore" not in _system_text(model.seen[0])
    assert not any("peanut" in m.content.lower()
                   for m in mem.search("allergic to peanuts", user_id="alice").memories)


def test_memories_are_searched_once_per_run_not_per_model_call(mem):
    """A tool loop calls the model several times; the search should not repeat."""
    mem.add("I live in Bangalore.", user_id="alice")
    calls = []
    original = mem.search
    mem.search = lambda *a, **k: calls.append(a) or original(*a, **k)

    model = _model(
        AIMessage(content="", tool_calls=[{"name": "search_memory", "args": {"query": "home"},
                                           "id": "t1"}]),
        AIMessage(content="You live in Bangalore."),
    )
    agent = create_agent(model, tools=memdream_tools(mem), middleware=[MemDreamMiddleware(mem)],
                         context_schema=Context)
    agent.invoke(_ask("where do I live?"), context=Context(user_id="alice"))

    assert len(model.seen) == 2
    assert all("Bangalore" in _system_text(seen) for seen in model.seen)
    assert len(calls) == 2  # once by the middleware, once by the tool the model called


def test_scope_can_come_from_a_function(mem):
    mem.add("I live in Bangalore.", user_id="tenant-7:alice")
    model = _model()
    middleware = MemDreamMiddleware(
        mem, scope=lambda runtime: {"user_id": f"tenant-7:{runtime.context.user_id}"})
    agent = create_agent(model, middleware=[middleware], context_schema=Context)

    agent.invoke(_ask("where do I live?"), context=Context(user_id="alice"))

    assert "Bangalore" in _system_text(model.seen[0])


@pytest.mark.asyncio
async def test_async_agent_with_async_memdream():
    mem = AsyncMemDream(**SETUP)
    try:
        await mem.add("I live in Bangalore.", user_id="alice")
        model = _model()
        agent = create_agent(model, middleware=[MemDreamMiddleware(mem)], context_schema=Context)

        await agent.ainvoke(_ask("where do I live?"), context=Context(user_id="alice"))
        await agent.ainvoke(_ask("I eat vegetarian food."), context=Context(user_id="alice"))

        assert "Bangalore" in _system_text(model.seen[0])
        found = await mem.search("vegetarian", user_id="alice")
        assert any("vegetarian" in m.content.lower() for m in found.memories)
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_async_agent_with_sync_memdream(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    model = _model()
    agent = create_agent(model, middleware=[MemDreamMiddleware(mem)], context_schema=Context)

    await agent.ainvoke(_ask("where do I live?"), context=Context(user_id="alice"))

    assert "Bangalore" in _system_text(model.seen[0])


@pytest.mark.asyncio
async def test_a_sync_run_with_async_memdream_says_what_to_do():
    mem = AsyncMemDream(**SETUP)
    try:
        agent = create_agent(_model(), middleware=[MemDreamMiddleware(mem)],
                             context_schema=Context)
        with pytest.raises(TypeError, match="ainvoke"):
            agent.invoke(_ask("hi"), context=Context(user_id="alice"))
    finally:
        await mem.close()


def test_the_template_must_have_a_place_for_memories(mem):
    with pytest.raises(ValueError, match="memories"):
        MemDreamMiddleware(mem, template="Known facts:")


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


def test_the_agent_can_save_and_search_with_tools(mem):
    model = _model(
        AIMessage(content="", tool_calls=[{"name": "save_memory",
                                           "args": {"content": "I prefer window seats."},
                                           "id": "t1"}]),
        AIMessage(content="", tool_calls=[{"name": "search_memory",
                                           "args": {"query": "window seats"}, "id": "t2"}]),
        AIMessage(content="Noted."),
    )
    agent = create_agent(model, tools=memdream_tools(mem), context_schema=Context)

    result = agent.invoke(_ask("Remember that I like window seats."),
                          context=Context(user_id="alice"))

    tool_outputs = [m.content for m in result["messages"] if m.type == "tool"]
    assert tool_outputs[0] == "Saved."
    assert "window" in tool_outputs[1].lower()
    assert mem.search("window seats", user_id="bob").memories == []


@pytest.mark.asyncio
async def test_tools_work_in_async_agents_too():
    mem = AsyncMemDream(**SETUP)
    try:
        model = _model(
            AIMessage(content="", tool_calls=[{"name": "save_memory",
                                               "args": {"content": "I prefer window seats."},
                                               "id": "t1"}]),
            AIMessage(content="Noted."),
        )
        agent = create_agent(model, tools=memdream_tools(mem), context_schema=Context)
        await agent.ainvoke(_ask("window seats please"), context=Context(user_id="alice"))

        found = await mem.search("window seats", user_id="alice")
        assert any("window" in m.content.lower() for m in found.memories)
    finally:
        await mem.close()


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


def test_retriever_returns_documents_with_metadata(mem):
    mem.add("I live in Bangalore.", user_id="alice")
    retriever = MemDreamRetriever(memory=mem, scope={"user_id": "alice"}, k=3)

    (doc,) = retriever.invoke("where does the user live?")

    assert "Bangalore" in doc.page_content
    assert doc.metadata["memory_id"] == doc.id
    assert doc.metadata["status"] == "active"
    assert doc.metadata["source"] == "memdream"
    assert "semanticSimilarity" in doc.metadata["score_breakdown"]
    assert MemDreamRetriever(memory=mem, scope={"user_id": "bob"}).invoke("where") == []


@pytest.mark.asyncio
async def test_retriever_async():
    mem = AsyncMemDream(**SETUP)
    try:
        await mem.add("I live in Bangalore.", user_id="alice")
        docs = await MemDreamRetriever(memory=mem, scope={"user_id": "alice"}).ainvoke("where do I live?")
        assert any("Bangalore" in d.page_content for d in docs)
    finally:
        await mem.close()


def test_human_message_ids_are_passed_as_the_source(mem):
    seen = {}
    original = mem.add

    def spy(text, **kwargs):
        seen.update(kwargs)
        return original(text, **kwargs)

    mem.add = spy
    agent = create_agent(_model(), middleware=[MemDreamMiddleware(mem, recall=False)],
                         context_schema=Context)
    agent.invoke({"messages": [HumanMessage(content="I am vegetarian.", id="msg-42")]},
                 context=Context(user_id="alice"))

    assert seen == {"user_id": "alice", "message_id": "msg-42"}
