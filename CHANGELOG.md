# Changelog

All notable changes to MemDream are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) — while MemDream is `0.x`, a minor
version may contain breaking changes, and they are always listed.

Install a specific release:

```bash
pip install memdream==0.4.0
```

## [Unreleased]

### Added

- Perplexity Sonar for web-grounded answers via `llm="perplexity:sonar"` and `PERPLEXITY_API_KEY`.

## [0.4.0] - 2026-12-18

**Upgrade if you use Claude or Gemini:** on 0.3.0 neither works with current
models (see Fixed). Also recommended for OpenAI users: 0.3.0's default,
`gpt-4o-mini`, shuts down on 2027-01-14.

New: LanceDB, rerankers, a LangChain integration, Qwen, and a troubleshooting
guide.

### Fixed

- **Claude works with current models.** Opus 5.5, Sonnet 5.5 and Haiku 5.5
  return a 400 for `temperature` and for an assistant prefill, both of which
  MemDream sent on every call. Neither is sent now. Current models always
  think and thinking counts against `max_tokens`, so the ceiling leaves room
  for it. Refusals are reported as refusals, and on models that support it
  Anthropic's server-side fallback reruns a declined request. Requires
  `anthropic>=2.18`.
- **Gemini works again.** The default `gemini-2.0-flash` was shut down on
  2026-06-01. Gemini 3 ignores `temperature`, so none is sent, and thinking
  gets room. `DREAM_LLM__REASONING_EFFORT` (as `thinking_level`)
  needs `google-genai>=3`, which needs Python 3.11+; older SDKs still work
  without it.
- **OpenAI-style providers adapt to reasoning models.** A model that rejects
  `temperature`, wants `max_completion_tokens` or rejects `reasoning_effort`
  has that parameter dropped or renamed on the first rejection. This doesn't
  use up a retry. A reply cut off by the token limit gets one retry with room
  to finish.

### Changed

- New default models:

  | Provider | Old default | New default | Why |
  |---|---|---|---|
  | `openai` | `gpt-4o-mini` | `gpt-6-luna` | gpt-4o-mini shuts down on 2027-01-14; gpt-6-luna is OpenAI's named replacement and cheaper |
  | `openrouter` | `openai/gpt-4o-mini` | `openai/gpt-6-luna` | same |
  | `anthropic` | `claude-sonnet-4-5` | `claude-opus-5-5` | current model |
  | `gemini` | `gemini-2.0-flash` | `gemini-3.6-flash` | old default shut down |
  | `xai` | none | `grok-4.3` | — |
  | `deepseek` | none | `deepseek-flash` | — |

  `llm="xai"` and `llm="deepseek"` now work without naming a model. Naming a
  model still overrides the default.

### Added

- Alibaba Cloud Model Studio (Qwen) chat provider: `llm="qwen"` (default
  `qwen-plus`, international endpoint, `DASHSCOPE_API_KEY`). China-region
  setup is in docs/providers.md. Contributed by @AryaLolusare2712 (#64).

- LangChain 1.x integration, `pip install "memdream[langchain]"`
  ([docs/langchain.md](docs/langchain.md)):
  - `MemDreamMiddleware` for `create_agent`: searches memory once per run
    and adds what it finds to the system prompt on every model call, then
    gives the user's message to MemDream after the run.
  - `memdream_tools()`: `save_memory` and `search_memory`.
  - `MemDreamRetriever`: memories as Documents.
  - The user comes from `scope=` or the run's context, never from the model.
  - Works with `MemDream`, `AsyncMemDream`, `DreamClient` and
    `AsyncDreamClient`, under `invoke` and `ainvoke`.

- Rerankers: `MemDream(..., rerank="cohere")`, also `"jina"`, `"voyage"`,
  `"local"` (a cross-encoder on your machine, `pip install
  "memdream[rerank-local]"`, no key) and `"litellm:<model>"` (Bedrock and
  more). The best vector candidates (`DREAM_RERANKER_CANDIDATES`, 30) are
  rescored against the query; that score replaces similarity in the hybrid
  ranking, so importance, recency and status still apply and superseded
  memories stay demoted. Off by default. A failing or slow reranker falls back
  to the normal ranking (`DREAM_RERANKER_FAIL_OPEN`,
  `DREAM_RERANKER_TIMEOUT_SECONDS`). `search(..., rerank=False)` skips it per
  call, also as `rerank` on `POST /v1/memories/search`. Results carry
  `scoreBreakdown.rerank`; `health()` reports the reranker. Keys come from each
  service's own variable or `DREAM_RERANKER_API_KEY`, never `OPENAI_API_KEY`.

- `vector="lancedb:<path>"` (`pip install "memdream[lancedb]"`): an embedded
  vector store like FAISS, with no server, but one table can be shared by
  several processes, or by several machines when the path is `s3://`, `gs://`
  or `az://`. Scope is a pre-filter; by default every read sees other
  processes' writes (`DREAM_LANCEDB_READ_CONSISTENCY_SECONDS`). Runs in the
  conformance suite on every CI run.
- `DREAM_LLM__REASONING_EFFORT` (`low`, `medium`, `high`, …) controls how hard
  thinking models think. It's sent as `reasoning_effort` (OpenAI-style),
  `output_config.effort` (Claude) or `thinking_level` (Gemini). Empty keeps
  the model's own default.
- [docs/troubleshooting.md](docs/troubleshooting.md): common first-run errors,
  each quoted exactly with its fix. Contributed by @syed7-crypto (#67).

### Upgrading

- `memdream[anthropic]` now needs `anthropic>=2.18`, the SDK release that
  removed `temperature`.
- If you relied on the old defaults, name the model explicitly, e.g.
  `llm="openai:gpt-4o-mini"` until 2027-01-14.

## [0.3.0] - 2026-12-08

Cloud platforms through LiteLLM (Bedrock, Vertex AI, Cohere, Voyage and 100+
more), MongoDB Atlas Vector Search with no extra service, and two community
providers: Moonshot (Kimi) and Jina embeddings.

### Added

- Jina AI embeddings through `embeddings="jina"`, using `JINA_API_KEY`.
  Tested against the live API. Contributed by @AryaLolusare2712 (#57).
- `vector="mongodb_atlas"`: MongoDB Atlas Vector Search, in the MongoDB
  deployment MemDream already uses, with no extra install. Works on Atlas and on
  local Atlas deployments (`mongodb/mongodb-atlas-local`). Scope is a
  pre-filter in the index. Writes wait until the index reflects them, so the
  duplicate check right after a write sees it (`DREAM_ATLAS_VECTOR_WAIT_SECONDS`,
  0 to skip). Scores are converted back from Atlas's 0-1 scale to cosine, so
  similarity thresholds mean the same as on every other store. Tested in CI
  against a real local Atlas deployment.
- Moonshot AI (Kimi) as an LLM provider: `llm="moonshot:<model>"` (default
  `kimi-k3.1-pro`), key from `MOONSHOT_API_KEY`, OpenAI-compatible endpoint at
  `https://api.moonshot.ai/v1`. K3 models fix temperature and reject any
  other value, so a registry flag (`Chat(fixed_sampling=True)`) stops
  MemDream sending one. Contributed by @coderanik (#56).
- `pip install "memdream[litellm]"`: one optional adapter for 100+ services,
  including AWS Bedrock, Google Vertex AI, Cohere and Voyage, for chat and
  embeddings. Name the model as LiteLLM does:
  `llm="litellm:bedrock/<model-id>"`,
  `embeddings="litellm:cohere/embed-english-v3.0:1024"`. LiteLLM reads each
  service's own credentials; MemDream passes none unless you set
  `DREAM_LLM_API_KEY` / `DREAM_EMBEDDING_API_KEY`.

### Changed

- `llm="litellm"` used to be an alias for `openai_compatible`; it is now the
  LiteLLM adapter.
- In `embeddings="provider:model:dimensions"` the width is read from the last
  colon, so model ids containing colons (Bedrock's `...-v2:0`) work.

## [0.2.0] - 2026-12-07

18 chat and 9 embedding providers (plus any OpenAI-compatible endpoint), defined
in one registry, and a security fix:
third-party providers are never sent `OPENAI_API_KEY`. Read **Security** before
upgrading if you use Together, Fireworks or OpenRouter.

### Added

- [`docs/providers.md`](docs/providers.md): every chat, embedding and vector
  store provider with its default model, key variable and install extra,
  generated from one registry so it cannot go stale.
- `DREAM_LLM_API_KEY` / `DREAM_EMBEDDING_API_KEY`: a key for whichever provider
  is chosen.
- `python -m memdream inspect --user <id>`: a user's active memories, what
  replaced the old ones, and the recent decisions with their reasons (NOOPs
  included). Read-only; `--json` for scripts. Closes #12.
- Ten more providers, each one registry entry: Groq, DeepSeek, Mistral (chat
  and embeddings), xAI, Cerebras, DeepInfra (chat and embeddings), SambaNova,
  Hugging Face Inference Providers, and local LM Studio and vLLM (chat and
  embeddings). Together AI gains embeddings. Aliases: `grok`, `hf`, `lm-studio`, `mistralai`.
- Benchmarks: LoCoMo and LongMemEval runners and real-model decision suites
  under `eval/`, with results and how to reproduce them in
  [`docs/benchmarks.md`](docs/benchmarks.md).

### Changed

- Providers are defined once, in `memdream/engine/providers/registry.py`.
  Settings, the SDK shorthand, the factories and the docs are all derived from
  it, and one shared test suite runs every provider against a fake server. An
  OpenAI-compatible provider is now a single registry entry.
- `llm="vllm"` is now the vLLM provider (localhost:8000) rather than an alias
  for `openai_compatible`.
- `embeddings="anthropic"` (or any chat-only provider) now says that provider
  has no embeddings, instead of "unknown provider".

### Security

- Together, Fireworks and OpenRouter no longer fall back to `OPENAI_API_KEY`.
  Before, an exported OpenAI key was sent to them whenever their own key was
  missing, or even when it was set (the OpenAI key won). Each third-party
  provider now reads only its own variable (`TOGETHER_API_KEY`, …) or
  `DREAM_LLM_API_KEY`. If you relied on `DREAM_OPENAI_API_KEY` holding a
  Together or Fireworks key, move it to that provider's variable.

## [0.1.2] - 2026-12-04

Say what to remember in code instead of prompt files. `instructions=` is now
required, except for setups that already supply every prompt (0.1.1
`prompts="./prompts"`, the Docker image), which start unchanged.

### Added

- OpenRouter as an LLM provider: `llm="openrouter:<model>"` with
  `OPENROUTER_API_KEY` ([#29](https://github.com/Mamlesh18/MemDream/pull/29)).
- `instructions=`: say what is worth remembering in your product, in code. It is
  added to MemDream's built-in rules for every step, so no prompt files are
  needed. `DREAM_INSTRUCTIONS` for a server.
- `mem.preview(message)`: what `add()` would store and why, without storing
  anything. Embedded SDK only.
- `mem.prompts`: each step's prompt exactly as sent to the model.

### Changed

- **`instructions` is required**, and a missing one fails on the constructor
  line, not on the first `add()`. Deployments that supply every prompt
  themselves (`prompts="./prompts"`, `DREAM_PROMPTS_DIR`) start as before and
  need no change.
- The repository's `prompts/` are now the built-in rules, used for any step
  you do not replace, rather than templates you had to copy first.
  `prompts={"extraction": "..."}` replaces one step and keeps the rest.
- `{domain}` in a prompt now carries your instructions as well as `DREAM_DOMAIN`.
  The built-in compaction prompt gained the placeholder.
- Docs: the default setup needs three prompts (`extraction`, `decision`,
  `synthesis`), not two as previously stated.

## [0.1.1] - 2026-11-23

First release on PyPI: `pip install memdream`. No API changes from 0.1.0.

### Changed

- Install instructions and missing-dependency hints now use PyPI
  (`pip install "memdream[qdrant]"`) instead of a GitHub URL.
- README links are absolute, so they work on the PyPI project page.

### Fixed

- The wheel declared a `memdream-eval` command pointing at the `eval` package,
  which is not shipped; installing created a command that always failed. The
  evaluation harness is run from a checkout: `python -m eval.run`.

## [0.1.0] - 2026-11-07

First tagged release.

### Added

- **A library first.** `MemDream` / `AsyncMemDream` run the whole engine inside
  your process — no server, no worker. `DreamClient` / `AsyncDreamClient` offer
  the same methods over HTTP for the optional shared service.
- **Contradiction-aware memory.** Every new fact is decided as ADD, SUPERSEDE,
  MERGE or NOOP against what is already known, using prompts you write.
  Superseded and merged memories are kept as history with pointers to their
  replacements.
- **Dream, automatically** (`auto_dream=True`): synthesis of pattern memories
  with links to their evidence, and a daily pass that retires memories whose
  validity has ended. Compaction and decay are available, off by default.
- **Manual control:** `create`, `update`, `forget` (reversible), `delete`
  (permanent), `purge` (everything for one user).
- **Inspection:** `get`, `list`, `history`, `audit` (every decision, NOOPs
  included), `stats` (counts, tokens, estimated cost).
- `database="memory"`: an in-process store, to try MemDream with no database.
- Providers: OpenAI, Azure OpenAI, Anthropic, Gemini, Ollama, Together,
  Fireworks and any OpenAI-compatible endpoint; MongoDB or PostgreSQL; FAISS,
  Qdrant, pgvector, Chroma, Pinecone, Milvus or Azure AI Search.
- `python -m memdream prompts ./prompts` copies a working starter prompt set.
- Security policy, code of conduct, issue templates and CI (Python 3.10–3.13,
  integration suites against real MongoDB, pgvector and Qdrant).

### Upgrade notes — if you used MemDream from `main` before this release

- **The engine moved from `app` to `memdream.engine`.** Installing MemDream no
  longer creates a top-level `app` package. Update direct imports
  (`from app.core.config import Settings` →
  `from memdream.engine.core.config import Settings`) and commands
  (`uvicorn app.main:app` → `uvicorn memdream.engine.main:app`;
  `python -m app.workers.synthesis_worker` →
  `python -m memdream.engine.workers.synthesis_worker`). Code using only
  `from memdream import ...` is unaffected.
- **Phone-number identity needs a private salt.** Deriving a user id from a phone
  number now fails while `DREAM_IDENTITY_SALT` is unset or a published
  placeholder (including the old built-in default). If you already stored
  memories under ids derived with the default salt, setting a real salt gives
  those users new ids, so their existing memories would need re-keying to stay
  reachable. Callers passing `user_id` are unaffected.
- **The Groq provider was removed.** Use another OpenAI-compatible provider, or
  `openai_compatible` with Groq's base URL.
- **`delete()` now redacts the audit log.** Rows referencing a permanently
  deleted memory keep their ids and timestamps but lose `inputContent` and
  `reason`.
- Library mode now logs warnings only, to stderr; pass `log_level="INFO"` for
  the previous detail.

[Unreleased]: https://github.com/Mamlesh18/MemDream/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Mamlesh18/MemDream/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Mamlesh18/MemDream/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Mamlesh18/MemDream/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/Mamlesh18/MemDream/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Mamlesh18/MemDream/releases/tag/v0.1.1
[0.1.0]: https://github.com/Mamlesh18/MemDream/releases/tag/v0.1.0
