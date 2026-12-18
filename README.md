<div align="center">

<img src="https://raw.githubusercontent.com/Mamlesh18/MemDream/main/assets/banner.png" alt="MemDream" width="720" />

# MemDream

**A Python library that gives your AI agent long-term memory that maintains itself.**

[![CI](https://github.com/Mamlesh18/MemDream/actions/workflows/ci.yml/badge.svg)](https://github.com/Mamlesh18/MemDream/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/Mamlesh18/MemDream/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mamlesh18/MemDream/blob/main/CONTRIBUTING.md)

[Install](#install) · [Quick start](#quick-start) · [The whole API](#the-whole-api) · [Dream](#dream-runs-on-its-own) · [Instructions](#tell-it-what-to-remember) · [How it works](#how-it-works)

</div>

---

## What is MemDream?

MemDream is a library you import into your own code. There is no server to run
and nothing to deploy: your agent calls `mem.add(...)` and `mem.search(...)`, and
MemDream keeps the memory correct over time.

Most "agent memory" is a vector database with an `add()` call. That works right up
until the user contradicts themselves. Tell it *"I live in Chennai"*, then later
*"I moved to Bangalore"*, and a plain vector store now holds **both** — and
answers with whichever is worded closer to the question.

MemDream reasons about every new fact against what it already knows, guided by
**instructions you write** about what matters in your product, and one of four
things happens:

| | When | What happens to the old memory |
|---|---|---|
| **ADD** | Genuinely new fact | — |
| **SUPERSEDE** | Contradicts something stored | Kept as history, marked `superseded`, points at its replacement |
| **MERGE** | Same fact, said better | Kept as history, marked `merged`, points at the canonical version |
| **NOOP** | Adds nothing | Nothing changes — and the reason is recorded |

Then, in the background, **Dream** reads across a user's memories, writes down the
patterns none of them state individually, and retires facts that are no longer
true. You do not have to schedule anything.

---

## Install

```bash
pip install memdream
```

Add extras for the providers you use:

```bash
pip install "memdream[anthropic]"          # Claude
pip install "memdream[litellm]"           # Bedrock, Vertex AI, Cohere, Voyage, 100+ more
pip install "memdream[lancedb]"           # embedded vector store, shareable via S3
pip install "memdream[rerank-local]"      # rerank search results on your machine
pip install "memdream[langchain]"         # LangChain middleware, tools, retriever
pip install "memdream[gemini,postgres]"    # several at once
```

Pin a version (`memdream==0.4.0`) in anything that matters. Releases and upgrade
notes: [`CHANGELOG.md`](https://github.com/Mamlesh18/MemDream/blob/main/CHANGELOG.md). The latest unreleased code:
`pip install "memdream @ git+https://github.com/Mamlesh18/MemDream.git"`.

Python 3.10+. Every provider that speaks the OpenAI API (OpenAI, Azure, Ollama,
Groq, Mistral, DeepSeek, OpenRouter, Together, …) needs no extra; Anthropic and
Gemini do.

---

## Quick start

**1. Set your model key** in the environment (keys never go in code):

```bash
export OPENAI_API_KEY=sk-...
```

**2. Use it.** MemDream decides *how* to remember; `instructions` (required)
tell it *what* is worth remembering in your product:

```python
from memdream import MemDream

mem = MemDream(
    user_id="alice",                          # whose memory this is
    instructions="""
    A travel assistant. Remember: home city, seat and meal preferences,
    loyalty programmes. Ignore: payment details, small talk.
    """,
    llm="openai:gpt-6-luna",
    embeddings="openai:text-embedding-3-small",
    database="memory",                        # no database needed to try it
)

mem.add("I live in Chennai.")
mem.add("I moved to Bangalore last month.")   # -> SUPERSEDE: Chennai becomes history

print(mem.search("Where does the user live?", latest_only=True).as_context())
# - User lives in Bangalore.
```

`database="memory"` keeps everything in your process and forgets it when the
process exits — ideal for trying MemDream and for tests. For real use, point it
at MongoDB or PostgreSQL and nothing else changes:

```python
mem = MemDream(user_id="alice", instructions=INSTRUCTIONS,
               llm="openai:gpt-6-luna", embeddings="openai:text-embedding-3-small",
               database="mongodb://localhost:27017/memdream")
# or database="postgresql://user:pass@localhost/memdream"
```

**No API key yet?** `python examples/quickstart.py` (from a clone) runs the whole
system on offline stand-ins for the model, the embedder and the database.

---

## The whole API

Every method is on the `mem` object. Scope (`user_id`) is set once in the
constructor; pass `user_id=...` on any call to act for someone else.

### Remember

```python
result = mem.add("I'm vegetarian and I work at Acme.")   # your instructions decide what to keep
result.action                  # "ADD" | "SUPERSEDE" | "MERGE" | "NOOP"
result.memory_id               # the memory written or kept
result.superseded_memory_ids   # what it replaced, if anything

mem.preview("I'm vegan now.")  # the same result, but nothing is stored
```

### Recall

```python
found = mem.search("What does the user eat?", latest_only=True, limit=5)
found.as_context()             # "- User is vegetarian." — ready to drop into a prompt
for m in found:
    m.content, m.score, m.memory_type
```

For sharper recall, add a reranker: `MemDream(..., rerank="cohere")` (or `"jina"`,
`"voyage"`, `"local"` with no key). It rereads the best candidates against the
question before ranking. Off by default; if it fails, search falls back to the
normal ranking. Details in [`docs/providers.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/providers.md#rerankers-rerank).

### Add, edit and delete by hand

When you already know exactly what to store, skip the model entirely:

```python
m = mem.create("User is allergic to peanuts.", memory_type="constraint")
mem.update(m.memory.memory_id, content="User has a severe peanut allergy.")

mem.forget(memory_id)          # retire it: out of search, still in history — reversible
mem.delete(memory_id)          # erase it for good — not reversible
mem.purge(confirm=True)        # erase everything about this user (e.g. a GDPR request)
```

### Inspect

```python
mem.get(memory_id)             # one memory, with what it replaced and what it came from
mem.list()                     # active memories, no query needed
mem.history(memory_id)         # the chain of facts it superseded: "where did they live before?"
mem.audit()                    # every decision and why — including the NOOPs
mem.stats()                    # counts, token spend, estimated cost
```

Or from the terminal, with no code: `python -m memdream inspect --user alice`
prints a user's memories, what replaced the old ones, and the recent decisions
with their reasons.

### Dream, on demand

```python
mem.synthesize(wait=True)      # look for patterns across this user's memories now
mem.consolidate()              # dry run: what would be retired, changing nothing
mem.consolidate(dry_run=False) # do it
```

Full reference, every argument: [`docs/sdk.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/sdk.md).

### In an agent turn loop

Works with any framework:

```python
memories = mem.search(user_message, latest_only=True)            # recall
reply = your_llm(system_prompt + memories.as_context(), user_message)
mem.add(user_message)                                            # remember
```

**Recall before responding, remember after** — otherwise the current message
becomes context for answering itself. In a web server, use `AsyncMemDream` (the
same methods, awaited) and do the `add` in the background so the user is not
waiting on it.

**LangChain** has it built in. One middleware does both halves:

```python
from memdream.integrations.langchain import MemDreamMiddleware

agent = create_agent("openai:gpt-6-luna", middleware=[MemDreamMiddleware(mem)],
                     context_schema=Context)          # Context carries user_id
```

There are also `save_memory`/`search_memory` tools and a retriever:
[`docs/langchain.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/langchain.md).

Working examples: [`examples/custom_agent.py`](https://github.com/Mamlesh18/MemDream/blob/main/examples/custom_agent.py) (any
framework) · [`examples/semantic_kernel_agent.py`](https://github.com/Mamlesh18/MemDream/blob/main/examples/semantic_kernel_agent.py)
(Semantic Kernel) · [`examples/embedded.py`](https://github.com/Mamlesh18/MemDream/blob/main/examples/embedded.py).

**Create one `MemDream` per process and reuse it** — it holds the database and
model connections. Close it on shutdown (`mem.close()`, or use `with MemDream(...) as mem:`).

---

## Dream runs on its own

You do not need a cron job, a worker or a queue. With the default
`auto_dream=True`, as long as your process is running:

| What | When | Costs a model call? |
|---|---|---|
| **Synthesis** — writes pattern memories ("User usually orders vegetarian on weekdays") with links to their evidence | after a user gains 20 new memories, at most every 6 hours | yes, one per cluster |
| **Expiry** — retires memories whose validity has ended ("on leave until Friday", or a fact that was superseded) | once a day, 00:00 UTC | no |
| **Compaction** — folds piles of low-value memories into one summary | off by default | yes |
| **Decay** — retires what nothing has recalled in a long time | off by default | no |

Retiring is a status change, never a deletion, so a wrong call is reversible.
Running synthesis twice over the same evidence produces one pattern, not two.

Turn it off and call `synthesize()` / `consolidate()` yourself instead:

```python
mem = MemDream(user_id="alice", ..., auto_dream=False)
```

Every threshold above is configurable — see [`config/dream.yaml`](https://github.com/Mamlesh18/MemDream/blob/main/config/dream.yaml).

---

## Tell it what to remember

`instructions` is the one required argument. Write it in code, in plain words:
what your product is, what to remember, what to ignore, and an example or two.

```python
mem = MemDream(
    user_id="alice",
    instructions="""
    A dental clinic's booking assistant.
    Remember: appointments, allergies, preferred dentist, anxiety about treatment.
    Ignore: payment details, insurance numbers, small talk.
    Example: "I'm allergic to penicillin" -> "User is allergic to penicillin."
    """,
    ...
)
```

MemDream asks the model several questions: what facts a message holds, whether
each is new, an update or a duplicate, and what patterns appear over time. It
has built-in, tested rules for *how* to answer each one. Your instructions,
the *what*, are added to every one of them.

**Try it before you ship it.** `preview()` shows what would be stored and why,
and stores nothing:

```python
for fact in mem.preview("I'm allergic to penicillin. Mornings suit me best.").results:
    print(fact.action, "|", fact.content, "|", fact.reason)

print(mem.prompts["extraction"])   # the exact text sent to the model
```

**Need full control of one step?** Replace its prompt and keep the rest:
`MemDream(instructions=..., prompts={"extraction": MY_PROMPT})`.
`python -m memdream prompts ./prompts` copies the built-in prompts out to start
from.

Full guide: [`docs/prompts.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/prompts.md).

---

## Models and storage

Pick each piece in the constructor. API keys always come from the environment.

```python
MemDream(
    user_id="alice",
    llm="anthropic:claude-opus-5-5",          # or "openai:...", "groq:...", "openrouter:...", "ollama:..."
    embeddings="openai:text-embedding-3-small", # or "gemini:...", "mistral:...", "ollama:..."
    database="postgresql://localhost/memdream", # or "mongodb://...", or "memory"
    vector="faiss:./data/faiss",                # the default; or "qdrant:http://...", "memory", ...
    instructions=INSTRUCTIONS,
)
```

| Piece | Options | Key from |
|---|---|---|
| LLM (20 + LiteLLM) | OpenAI · Azure OpenAI · Anthropic · Gemini · Ollama · Groq · DeepSeek · Mistral · Moonshot (Kimi) · Qwen (Alibaba) · xAI · Together · Fireworks · Cerebras · DeepInfra · SambaNova · OpenRouter · Hugging Face · LM Studio · vLLM · any OpenAI-compatible endpoint · **Bedrock, Vertex AI, Cohere and 100+ more via LiteLLM** | each provider's own variable: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, … |
| Embeddings (10 + LiteLLM) | OpenAI · Azure OpenAI · Gemini · Ollama · Mistral · Jina · Together · DeepInfra · LM Studio · vLLM · any OpenAI-compatible endpoint · Bedrock, Vertex AI, Cohere, Voyage via LiteLLM | same |
| Database | `memory` (no server, for trying it) · MongoDB · PostgreSQL | — |
| Vector index | FAISS (default, local files) · in-memory · LanceDB (local or S3, shareable) · MongoDB Atlas Vector Search · Qdrant · pgvector · Chroma · Pinecone · Milvus · Azure AI Search | — |
| Reranker (optional) | Cohere · Jina · Voyage · local cross-encoder (no key) · Bedrock and more via LiteLLM | `COHERE_API_KEY`, `JINA_API_KEY`, `VOYAGE_API_KEY` |

Every provider, its default model, key variable and install extra: [`docs/providers.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/providers.md).

Chat and embeddings are chosen independently: Claude for chat with OpenAI
embeddings is a normal setup. Ollama, LM Studio or vLLM give a fully local setup
with no key and no per-token cost. Each hosted service is sent only its own key —
never `OPENAI_API_KEY`.

The same settings can come from environment variables instead of code
(`DREAM_LLM_PROVIDER=openai`, `DREAM_DATABASE_PROVIDER=postgres`, …), and every
tuning threshold lives in [`config/dream.yaml`](https://github.com/Mamlesh18/MemDream/blob/main/config/dream.yaml). The database
is the source of truth; the vector index is derived from it and can be rebuilt
at any time with `scripts/rebuild_index.py`.

Before changing similarity thresholds, **measure** them for your embedding
model — `python -m scripts.calibrate` — rather than guessing.

---

## How it works

<div align="center">
<img src="https://raw.githubusercontent.com/Mamlesh18/MemDream/main/assets/how-it-works.png" alt="How MemDream works" width="820" />
</div>

On `add()`, the cheap deterministic checks run first and the model runs last, on
as little as possible:

```
your message
   ↓
triage                    "hi", "thanks", "ok" never reach the model
   ↓
extraction (LLM)          pull out durable facts, using YOUR extraction prompt
   ↓
policy                    confidence / importance floors, sensitivity rules
   ↓
exact-duplicate check     hash lookup — costs nothing if the user repeats themselves
   ↓
embed + find candidates   scoped to THIS user only
   ↓
decision (LLM)            ADD / SUPERSEDE / MERGE / NOOP, using YOUR decision prompt
   ↓
validation                drop invented ids, protect permanent facts
   ↓
state change              done by code, never by the model
   ↓
vector index + audit log
```

And in the background (Dream):

```
enough new memories, or the daily clock
   ↓
candidate selection       1000 memories → ~200, deterministic
   ↓
clustering                → ~20 clusters
   ↓
synthesis (LLM)           one call per cluster
   ↓
idempotency check         source overlap, then semantic similarity
   ↓
pattern memory + links to its evidence
```

### Design commitments

**History is kept unless you delete it.** Superseded and merged memories stay,
with pointers to what replaced them, so *"where did they live before, and when
did that change?"* stays answerable. Nothing MemDream does on its own ever
deletes; only your explicit `delete()` or `purge()` does.

**The model proposes, the code decides.** The model's answer is checked against
the memories it was actually shown, its scores are clamped, and it cannot retire
protected memories. A model cannot reach a memory it was never given.

**Users are isolated by construction.** Every storage call takes the user's
scope; there is no way to read a memory without one, and each user's vectors
live in their own partition.

**Explainable.** Every decision writes an audit row, `NOOP` included. *"Why was
nothing remembered?"* is the question you will actually have, and `mem.audit()`
answers it.

More: [`docs/concepts.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/concepts.md) · [`docs/how-it-works.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/how-it-works.md) ·
[`docs/diagrams.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/diagrams.md) · [`docs/architecture.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/architecture.md)

---

## What it costs

Measured with `gpt-4o-mini` + `text-embedding-3-small`:

| Action | LLM calls | Approx. cost |
|---|---|---|
| Message with a new fact | 2 (extract + decide) | ~$0.0007 |
| Message, nothing related yet | 1 (extract only) | ~$0.0003 |
| Greeting / small talk | **0** — triage | **$0** |
| Exact repeat | **0** — hash lookup | **$0** |
| Search | **0** | ~$0.0000001 |
| `create` / `update` by hand | **0** | ~$0.0000001 |
| `forget` / `delete` | **0** | **$0** |
| Dream synthesis | 1 per cluster | ~$0.0004 |

`mem.stats()` reports live token spend and estimated cost per user.

---

## How it compares

Keeping memory correct over time is not a new idea. Mem0's hosted platform has a
feature called Dream, and Claude Managed Agents has "dreaming". What MemDream
adds is doing it in open source, inside your own process, with any model.

| | MemDream | Mem0 open source | Mem0 platform | Claude memory + dreaming |
|---|---|---|---|---|
| Runs | in your process | your infrastructure | hosted | hosted by Anthropic |
| Licence | Apache 2.0 | Apache 2.0 | paid plans | research preview |
| Contradiction ("I moved") | decided when the fact arrives; old fact kept as linked history | both facts kept; your code calls `update`/`delete` | old fact flagged superseded | fixed when a dream job runs |
| Background consolidation | built in, automatic | not available | Dream | dreams (API-triggered job) |
| Prompts | your `instructions` plus built-in rules; any step replaceable | custom instructions | custom instructions | an `instructions` string |
| Audit of every decision | yes, with reasons, NOOPs included | per-memory history | events feed | memory versions |
| Models | 20 chat providers incl. OpenAI, Anthropic, Gemini, Groq, Mistral, Ollama | many | managed | Claude only |
| Languages | Python | Python, TypeScript | Python, TypeScript, REST | any (API) |

Mem0 has a far larger ecosystem (TypeScript, integrations, MCP, a graph over
entities) and publishes benchmark results. Compiled from each project's
documentation in December 2026; check theirs for current details.

---

## Testing and evaluation

```bash
git clone https://github.com/Mamlesh18/MemDream.git && cd MemDream
pip install -e ".[dev]"
pytest                 # fully offline, no credentials needed
python -m eval.run     # 250 hand-written cases: 50 each of ADD, MERGE, SUPERSEDE, NOOP, SYNTHESIS
python -m eval.run --provider openai                 # the same cases on gpt-4o-mini
python -m eval.benchmarks.locomo                     # public benchmark: LoCoMo
python -m eval.benchmarks.longmemeval                # public benchmark: LongMemEval
```

On `gpt-4o-mini` with the default configuration, the decision step scores
**ADD 94% · MERGE 98% · SUPERSEDE 98% · NOOP 100%**. Public benchmark runs
(LoCoMo, LongMemEval) are in progress. Full numbers, partial runs and how to
reproduce them: [`docs/benchmarks.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/benchmarks.md).

The evaluation set includes the cases that must *not* fire: added detail that
looks like a contradiction, two pets that look like duplicates, patterns already
covered by an existing one. The default run uses a deterministic offline stand-in
for the model, so it tests the pipeline, not model quality — run it with a real
provider to measure your prompts.

---

## Optional: running it as a shared service

You do not need this to use MemDream. It exists for when several apps — or
apps not written in Python — should share one memory. The same engine is
available as an HTTP API:

```bash
git clone https://github.com/Mamlesh18/MemDream.git && cd MemDream
cp .env.example .env            # model keys and database
docker compose up --build       # or: uvicorn memdream.engine.main:app
```

Your code then swaps one line and keeps every method:

```python
from memdream import DreamClient
mem = DreamClient("http://localhost:8000", user_id="alice")   # instead of MemDream(...)
```

`console.html` is a single-file web console for a running service: live
decisions, memory inspector, audit trail and token costs. Deployment, scaling and
the REST endpoints: [`docs/self-hosting.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/self-hosting.md) · [`docs/api.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/api.md).

---

## Documentation

| | |
|---|---|
| [`docs/sdk.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/sdk.md) | Every method and argument — start here |
| [`docs/troubleshooting.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/troubleshooting.md) | Common first-run errors and how to fix them |
| [`docs/benchmarks.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/benchmarks.md) | Evaluation results and how to reproduce them |
| [`docs/prompts.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/prompts.md) | Instructions, and replacing a step's prompt |
| [`docs/providers.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/providers.md) | Every LLM, embedding and vector store provider |
| [`docs/langchain.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/langchain.md) | LangChain middleware, tools and retriever |
| [`docs/concepts.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/concepts.md) | Scope, the memory lifecycle, ranking and Dream |
| [`config/dream.yaml`](https://github.com/Mamlesh18/MemDream/blob/main/config/dream.yaml) | Every tunable, annotated |
| [`examples/`](https://github.com/Mamlesh18/MemDream/blob/main/examples/) | Runnable integrations |
| [`docs/how-it-works.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/how-it-works.md) | Technical walkthrough with code references |
| [`docs/architecture.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/architecture.md) | Why each design decision went the way it did |
| [`docs/self-hosting.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/self-hosting.md) · [`docs/api.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/api.md) | The optional HTTP service |
| [`CONTRIBUTING.md`](https://github.com/Mamlesh18/MemDream/blob/main/CONTRIBUTING.md) | How to contribute |

---

## Status

Alpha. The interfaces are settled; the tuning is not.

- **Extraction quality dominates everything downstream.** A fact extracted
  ambiguously will be consolidated ambiguously — tune `extraction.md` first.
- **The default FAISS index is local files.** Fine for one machine. If several
  machines share one memory, use LanceDB on S3 or a vector server (Qdrant,
  pgvector, …).
- **Sensitivity is a single flag.** `allow_sensitive` covers credentials, health,
  financial and address data together, so you cannot yet keep allergies while
  refusing API keys. Per-category policy is planned.

---

## Contributing

Contributions are very welcome — see [`CONTRIBUTING.md`](https://github.com/Mamlesh18/MemDream/blob/main/CONTRIBUTING.md). Good
first issues: [a new provider](https://github.com/Mamlesh18/MemDream/issues?q=is%3Aopen+label%3A%22good+first+issue%22)
(most are one registry entry — see [`docs/providers.md`](https://github.com/Mamlesh18/MemDream/blob/main/docs/providers.md#adding-a-provider)),
starter prompts for a new vertical, or evaluation cases that expose a failure
mode we do not handle.

## License

[Apache License 2.0](https://github.com/Mamlesh18/MemDream/blob/main/LICENSE) — free for commercial and private use, with an
explicit patent grant.
