"""MemDream for LangChain (1.x).

    pip install "memdream[langchain]"

Three pieces, use any of them:

**Middleware**: memory with no extra code in the agent. Before each run it
searches memory for the user's message and adds what it finds to the system
prompt; after the run it hands the user's message to MemDream to remember.

    from langchain.agents import create_agent
    from memdream import MemDream
    from memdream.integrations.langchain import MemDreamMiddleware

    mem = MemDream(llm="openai:gpt-4o-mini", embeddings="openai:text-embedding-3-small",
                   instructions="A support assistant. Remember the user's plan and devices.")
    agent = create_agent("openai:gpt-4o-mini", middleware=[MemDreamMiddleware(mem)],
                         context_schema=Context)
    agent.invoke({"messages": [{"role": "user", "content": "My router is a TP-Link AX55."}]},
                 context=Context(user_id="alice"))

**Tools**: the agent decides when to save and look things up.

    agent = create_agent(model, tools=memdream_tools(mem), context_schema=Context)

**Retriever**: memories as Documents, for any chain.

    retriever = MemDreamRetriever(memory=mem, scope={"user_id": "alice"})

## Whose memory

Every piece needs to know which user it is serving. In order:

1. `scope=` on the piece: a dict (`{"user_id": "alice"}`) or, for the
   middleware and tools, a function of the LangGraph runtime returning one;
2. the run's `context`, read for `user_id`, `agent_id`, `namespace`,
   `phone_number`, `client_id` (attribute or key);
3. the scope set on the MemDream constructor.

## Any MemDream

`MemDream`, `AsyncMemDream`, `DreamClient` and `AsyncDreamClient` all work.
Sync clients run on a worker thread under `agent.ainvoke`; an async client
needs `ainvoke` (a sync `invoke` cannot await it, and says so).
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

try:
    from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
    from langchain.tools import ToolRuntime, tool
    from langchain_core.callbacks import (
        AsyncCallbackManagerForRetrieverRun,
        CallbackManagerForRetrieverRun,
    )
    from langchain_core.documents import Document
    from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import BaseTool
    from pydantic import ConfigDict, Field
    from typing_extensions import NotRequired
except ImportError as exc:  # pragma: no cover - optional extra
    raise ImportError(
        "The LangChain integration needs LangChain 1.x: pip install 'memdream[langchain]'"
    ) from exc

__all__ = ["MemDreamMiddleware", "MemDreamRetriever", "MemDreamState", "memdream_tools"]

#: Scope keys MemDream accepts on every call.
SCOPE_KEYS = ("user_id", "agent_id", "namespace", "phone_number", "client_id")

DEFAULT_TEMPLATE = (
    "## What you remember about this user\n"
    "{memories}\n\n"
    "These come from earlier conversations. If the user says something different "
    "now, believe the user."
)

ScopeSource = dict[str, Any] | Callable[[Any], dict[str, Any]] | None


# --------------------------------------------------------------------------- #
# Calling any MemDream from sync or async code
# --------------------------------------------------------------------------- #


def _is_async(memory: Any, method: str) -> bool:
    return inspect.iscoroutinefunction(getattr(memory, method))


def _call_sync(memory: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    if _is_async(memory, method):
        raise TypeError(
            f"{type(memory).__name__} is async: use agent.ainvoke / astream (or "
            "retriever.ainvoke), or pass the sync MemDream / DreamClient instead."
        )
    return getattr(memory, method)(*args, **kwargs)


async def _call_async(memory: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    if _is_async(memory, method):
        return await getattr(memory, method)(*args, **kwargs)
    # A sync client blocks; keep the event loop free for other runs.
    return await asyncio.to_thread(getattr(memory, method), *args, **kwargs)


# --------------------------------------------------------------------------- #
# Scope
# --------------------------------------------------------------------------- #


def _from_context(context: Any) -> dict[str, Any]:
    if context is None:
        return {}
    found = {}
    for key in SCOPE_KEYS:
        value = context.get(key) if isinstance(context, dict) else getattr(context, key, None)
        if value:
            found[key] = value
    return found


def _resolve_scope(source: ScopeSource, runtime: Any) -> dict[str, Any]:
    if callable(source):
        return dict(source(runtime) or {})
    if source:
        return dict(source)
    return _from_context(getattr(runtime, "context", None))


# --------------------------------------------------------------------------- #
# Messages
# --------------------------------------------------------------------------- #


def _text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(part for part in parts if part)


def _latest_user_message(messages: list[AnyMessage]) -> HumanMessage | None:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message
    return None


def _with_memories(system: SystemMessage | None, text: str) -> SystemMessage:
    if system is None:
        return SystemMessage(content=text)
    if isinstance(system.content, str):
        return SystemMessage(content=f"{system.content}\n\n{text}" if system.content else text)
    return SystemMessage(content=[*system.content, {"type": "text", "text": text}])


# --------------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------------- #


class MemDreamState(AgentState):
    #: Memories found for this run, rendered for the system prompt.
    memdream_memories: NotRequired[str]
    #: The user message this run will hand to MemDream afterwards.
    memdream_pending: NotRequired[dict[str, Any] | None]


class MemDreamMiddleware(AgentMiddleware):
    """Recall before the model runs, remember after the agent answers.

    Searching once per run (in `before_agent`) rather than once per model call
    keeps a tool-calling loop from repeating the same search, and the result is
    added to every model call in the run.

    Args:
        memory: a MemDream, AsyncMemDream, DreamClient or AsyncDreamClient.
        scope: whose memory; see the module docstring.
        limit: memories to add to the prompt.
        latest_only: only memories that are true now (default). False also
            shows superseded history, labelled as such by its status.
        recall: search and add memories to the prompt.
        remember: hand the user's message to MemDream after the run. MemDream
            decides what, if anything, is worth keeping.
        template: how memories are presented; `{memories}` is replaced.
        search_kwargs: anything else `search()` takes (`rerank=False`,
            `memory_types=[...]`, `min_score=`).
    """

    state_schema = MemDreamState

    def __init__(
        self,
        memory: Any,
        *,
        scope: ScopeSource = None,
        limit: int = 8,
        latest_only: bool = True,
        recall: bool = True,
        remember: bool = True,
        template: str = DEFAULT_TEMPLATE,
        search_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if "{memories}" not in template:
            raise ValueError("template must contain {memories}")
        self.memory = memory
        self.scope = scope
        self.limit = limit
        self.latest_only = latest_only
        self.recall = recall
        self.remember = remember
        self.template = template
        self.search_kwargs = dict(search_kwargs or {})

    # --- what to do, independent of sync/async --------------------------------- #

    def _search_args(self, query: str, scope: dict[str, Any]) -> dict[str, Any]:
        return {"limit": self.limit, "latest_only": self.latest_only,
                **self.search_kwargs, **scope}

    def _render(self, result: Any) -> str:
        context = result.as_context()
        return self.template.format(memories=context) if context else ""

    @staticmethod
    def _pending(message: HumanMessage | None) -> dict[str, Any] | None:
        if message is None:
            return None
        text = _text(message).strip()
        if not text:
            return None
        # Recorded as the memory's source, so a memory can be traced back to the
        # LangChain message it came from. (A repeated message is not stored
        # twice either way: Dream's duplicate check answers NOOP.)
        return {"text": text[:20000], "message_id": message.id}

    def _add_args(self, pending: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
        args: dict[str, Any] = dict(scope)
        if pending.get("message_id"):
            args["message_id"] = pending["message_id"]
        return args

    # --- sync ------------------------------------------------------------------ #

    def before_agent(self, state: MemDreamState, runtime: Any) -> dict[str, Any] | None:
        message = _latest_user_message(state["messages"])
        update: dict[str, Any] = {"memdream_memories": "",
                                  "memdream_pending": self._pending(message) if self.remember else None}
        if self.recall and message is not None and _text(message).strip():
            scope = _resolve_scope(self.scope, runtime)
            result = _call_sync(self.memory, "search", _text(message),
                                **self._search_args(_text(message), scope))
            update["memdream_memories"] = self._render(result)
        return update

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Any]) -> Any:
        memories = request.state.get("memdream_memories")
        if memories:
            request = request.override(system_message=_with_memories(request.system_message, memories))
        return handler(request)

    def after_agent(self, state: MemDreamState, runtime: Any) -> dict[str, Any] | None:
        pending = state.get("memdream_pending")
        if pending:
            scope = _resolve_scope(self.scope, runtime)
            _call_sync(self.memory, "add", pending["text"], **self._add_args(pending, scope))
        return {"memdream_pending": None}

    # --- async ----------------------------------------------------------------- #

    async def abefore_agent(self, state: MemDreamState, runtime: Any) -> dict[str, Any] | None:
        message = _latest_user_message(state["messages"])
        update: dict[str, Any] = {"memdream_memories": "",
                                  "memdream_pending": self._pending(message) if self.remember else None}
        if self.recall and message is not None and _text(message).strip():
            scope = _resolve_scope(self.scope, runtime)
            result = await _call_async(self.memory, "search", _text(message),
                                       **self._search_args(_text(message), scope))
            update["memdream_memories"] = self._render(result)
        return update

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[Any]]
    ) -> Any:
        memories = request.state.get("memdream_memories")
        if memories:
            request = request.override(system_message=_with_memories(request.system_message, memories))
        return await handler(request)

    async def aafter_agent(self, state: MemDreamState, runtime: Any) -> dict[str, Any] | None:
        pending = state.get("memdream_pending")
        if pending:
            scope = _resolve_scope(self.scope, runtime)
            await _call_async(self.memory, "add", pending["text"], **self._add_args(pending, scope))
        return {"memdream_pending": None}


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #

_OUTCOMES = {
    "ADD": "Saved.",
    "SUPERSEDE": "Saved. It replaces an older memory, which is kept as history.",
    "MERGE": "Merged into an existing memory.",
    "NOOP": "Nothing new to save: already known, or not worth keeping.",
}


def _outcome(result: Any) -> str:
    return _OUTCOMES.get(str(getattr(result, "action", "")).upper(), "Saved.")



def memdream_tools(
    memory: Any,
    *,
    scope: ScopeSource = None,
    limit: int = 8,
    latest_only: bool = True,
    search_kwargs: dict[str, Any] | None = None,
) -> list[BaseTool]:
    """`save_memory` and `search_memory`, for an agent that manages its own memory.

    Scope comes from `scope=` or the run's context, as for the middleware;
    the model never chooses whose memory it reads.
    """
    extra = dict(search_kwargs or {})

    @tool
    async def save_memory(content: str, runtime: ToolRuntime[Any]) -> str:
        """Save something the user said that is worth remembering in future
        conversations: a preference, a fact about them, a decision. Write it as
        the user said it. Contradicting an earlier memory is fine; the newer one
        wins and the old one is kept as history."""
        return _outcome(await _call_async(memory, "add", content, **_resolve_scope(scope, runtime)))

    @tool
    async def search_memory(query: str, runtime: ToolRuntime[Any]) -> str:
        """Look up what you remember about the user from earlier conversations.
        Use a natural question, e.g. "what is the user's dietary preference?"."""
        result = await _call_async(memory, "search", query, limit=limit, latest_only=latest_only,
                                   **extra, **_resolve_scope(scope, runtime))
        return result.as_context() or "Nothing remembered about that."

    # Sync agents (agent.invoke) call these too: give each a sync body.
    def _save(content: str, runtime: ToolRuntime[Any]) -> str:
        return _outcome(_call_sync(memory, "add", content, **_resolve_scope(scope, runtime)))

    def _search(query: str, runtime: ToolRuntime[Any]) -> str:
        result = _call_sync(memory, "search", query, limit=limit, latest_only=latest_only,
                            **extra, **_resolve_scope(scope, runtime))
        return result.as_context() or "Nothing remembered about that."

    save_memory.func = _save
    search_memory.func = _search
    return [save_memory, search_memory]


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


class MemDreamRetriever(BaseRetriever):
    """A user's memories as LangChain Documents.

        retriever = MemDreamRetriever(memory=mem, scope={"user_id": "alice"}, k=5)
        docs = retriever.invoke("where does the user live?")

    Each Document's metadata carries the memory id, type, status, score and
    score breakdown, so a chain can filter or cite them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    memory: Any
    scope: dict[str, Any] = Field(default_factory=dict)
    k: int = 8
    latest_only: bool = True
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    def _args(self) -> dict[str, Any]:
        return {"limit": self.k, "latest_only": self.latest_only,
                **self.search_kwargs, **self.scope}

    @staticmethod
    def _documents(result: Any) -> list[Document]:
        return [
            Document(
                page_content=record.content,
                id=record.memory_id,
                metadata={
                    "memory_id": record.memory_id,
                    "memory_type": record.memory_type,
                    "status": record.status,
                    "score": record.score,
                    "score_breakdown": dict(record.score_breakdown),
                    "created_at": record.created_at.isoformat() if record.created_at else None,
                    "updated_at": record.updated_at.isoformat() if record.updated_at else None,
                    "source": "memdream",
                },
            )
            for record in result.memories
        ]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self._documents(_call_sync(self.memory, "search", query, **self._args()))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self._documents(await _call_async(self.memory, "search", query, **self._args()))
