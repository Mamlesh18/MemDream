# LangChain

```bash
pip install "memdream[langchain]"
```

For LangChain 1.x (`create_agent`). There are three pieces. Use whichever fits:

| | What it does | Use it when |
|---|---|---|
| `MemDreamMiddleware` | Before each run, searches memory for the user's message and adds what it finds to the system prompt. After the run, gives the user's message to MemDream to remember. | You want memory with no change to the agent or its prompt. |
| `memdream_tools(mem)` | `save_memory` and `search_memory` tools. | You want the model to decide when to save and look things up. |
| `MemDreamRetriever` | A user's memories as `Document`s. | You're building a chain rather than an agent. |

## Middleware

```python
from dataclasses import dataclass

from langchain.agents import create_agent
from memdream import MemDream
from memdream.integrations.langchain import MemDreamMiddleware

mem = MemDream(
    llm="openai:gpt-4o-mini",
    embeddings="openai:text-embedding-3-small",
    instructions="A travel assistant. Remember home city, dietary needs and seat preferences.",
)

@dataclass
class Context:
    user_id: str

agent = create_agent(
    "openai:gpt-4o-mini",
    system_prompt="You are a travel assistant.",
    middleware=[MemDreamMiddleware(mem)],
    context_schema=Context,
)

agent.invoke(
    {"messages": [{"role": "user", "content": "I'm vegetarian, by the way."}]},
    context=Context(user_id="alice"),
)
# Days later, in a new conversation:
agent.invoke(
    {"messages": [{"role": "user", "content": "Book me a dinner place in Lisbon."}]},
    context=Context(user_id="alice"),
)
# The model's system prompt now ends with:
#   ## What you remember about this user
#   - User is vegetarian.
```

**What happens in a run**

1. **Before the agent starts**, the middleware searches the user's memories for their latest message, once per run. It searches with `latest_only=True`, so a fact the user has since changed isn't shown.
2. **On every model call in that run**, including calls after tool use, the memories it found are added to the end of the system prompt. If none are found, the prompt is left unchanged.
3. **After the agent answers**, the user's message goes to `mem.add()`. MemDream decides what, if anything, to keep. A new fact is added, a changed fact replaces the old one, and small talk is ignored. The message's LangChain id is recorded as the memory's source.

Remembering happens after the answer has been produced, so it doesn't delay a streamed reply. It does add an LLM call to the end of `invoke()`. Set `remember=False` to only read memory, for example when an upstream system already writes it.

**Options**

| | Default | |
|---|---|---|
| `scope` | from the run's context | Whose memory. See below. |
| `limit` | `8` | How many memories to add to the prompt. |
| `latest_only` | `True` | `False` also shows superseded history. |
| `recall`, `remember` | `True` | Turn either half off. |
| `template` | "What you remember about this user…" | How memories are presented. It must contain `{memories}`. |
| `search_kwargs` | | Anything else `search()` takes: `rerank=False`, `memory_types=[...]`, `min_score=`. |

## Tools

```python
from memdream.integrations.langchain import memdream_tools

agent = create_agent("openai:gpt-4o-mini", tools=memdream_tools(mem), context_schema=Context)
```

`save_memory(content)` returns a short result the model can act on:
- "Saved."
- "Saved. It replaces an older memory…"
- "Merged into an existing memory."
- "Nothing new to save…"

`search_memory(query)` returns the matching memories as lines. The model chooses what to save and search for, never whose memory it uses: the user comes from `scope=` or the run's context.

You can combine both: the middleware for automatic recall, plus the tools so the model can look up more mid-task.

## Retriever

```python
from memdream.integrations.langchain import MemDreamRetriever

retriever = MemDreamRetriever(memory=mem, scope={"user_id": "alice"}, k=5)
docs = retriever.invoke("what does the user eat?")
docs[0].page_content          # "User is vegetarian."
docs[0].metadata              # memory_id, memory_type, status, score, score_breakdown, ...
```

## Whose memory

The middleware and tools look for the user in this order:

1. `scope=`: a dict such as `{"user_id": "alice", "agent_id": "travel"}`, or a function of the LangGraph runtime that returns one. For example, `scope=lambda rt: {"user_id": f"{rt.context.org}:{rt.context.user_id}"}`.
2. The run's `context`: `user_id`, `agent_id`, `namespace`, `phone_number` or `client_id`, read as attributes or dict keys.
3. The scope set on the `MemDream(...)` constructor.

The retriever has no run context, so give it `scope=`.

## Which MemDream

Any of these clients works:
- `MemDream` (in-process),
- `AsyncMemDream`,
- `DreamClient` (a MemDream server),
- `AsyncDreamClient`.

| Client | `agent.invoke` | `agent.ainvoke` |
|---|---|---|
| `MemDream`, `DreamClient` | yes | yes, on a worker thread so the event loop isn't blocked |
| `AsyncMemDream`, `AsyncDreamClient` | no; raises `TypeError` saying to use `ainvoke` | yes |

## LangGraph checkpointers

This is separate from a LangGraph checkpointer and works alongside one. A checkpointer keeps one conversation thread. MemDream keeps what is true about the user across all threads, and decides what to keep and when a fact has changed.
