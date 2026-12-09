# Troubleshooting

Common errors on first run, with the exact message you will see and how to fix it.
Each message is copied from the current code. The entries marked *from source* have
not been reproduced on a running install; the rest were reproduced on Windows with
Python 3.14 and the `memdream` package installed in editable mode.

- [MemDream needs instructions](#memdream-needs-instructions)
- [Missing API key for a provider](#missing-api-key-for-a-provider)
- [Missing key for the reranker](#missing-key-for-the-reranker)
- [Phone numbers need a salt](#phone-numbers-need-a-salt)
- [Optional extra not installed](#optional-extra-not-installed)
- [Default embeddings need Azure settings](#default-embeddings-need-azure-settings)
- [Can't connect to MongoDB](#cant-connect-to-mongodb)
- [LangChain: async client called with invoke](#langchain-async-client-called-with-invoke)
- [Nothing was remembered](#nothing-was-remembered)
- [Old pyarrow with LanceDB (from source)](#old-pyarrow-with-lancedb-from-source)
- [Built-in prompts not found (from source)](#built-in-prompts-not-found-from-source)

## MemDream needs instructions

```
memdream.engine.core.exceptions.ConfigurationError: MemDream needs instructions: what is worth remembering in your product.
```

Since version 0.1.2, `instructions` is required. The built-in rules ship with
MemDream, so you only describe your product. Older guides showed a "missing prompt"
error; that is this error now.

**Fix:** pass `instructions=` when you create `MemDream`:

```python
mem = MemDream(
    user_id="alice",
    instructions="A dental clinic's booking assistant. Remember: appointments, allergies.",
    ...
)
```

On a server, set `DREAM_INSTRUCTIONS` in the environment instead. To replace one step's
prompt entirely, see [`docs/prompts.md`](prompts.md).

## Missing API key for a provider

```
DreamAPIError: Groq requires an API key: export GROQ_API_KEY, or set DREAM_LLM_API_KEY. To run locally with no key, use 'ollama'. (code=provider_error, status=502)
```

The message names the provider you chose. The key is read when MemDream first needs the
model, so the error appears on the first `add()` or `search()`, not when you create the
object.

**Fix:** set the key your provider reads. In PowerShell:

```powershell
$env:GROQ_API_KEY = "your-key-here"
```

The variable name differs by provider; see [`docs/providers.md`](providers.md). To run
with no key at all, use a local provider such as `llm="ollama:llama3.2"`.

## Missing key for the reranker

```
DreamAPIError: Cohere reranking needs an API key: export COHERE_API_KEY, or set DREAM_RERANKER_API_KEY. For reranking with no key, use rerank="local". (code=configuration_error, status=500)
```

This is raised when MemDream starts, so it stops `add()` and `search()` before any
search runs. The reranker's fail-open setting only applies to failures during a search,
not to a missing key.

**Fix:** either set the key, or use the local reranker, which needs no key:

```powershell
python -m pip install "memdream[rerank-local]"
```

```python
mem = MemDream(..., rerank="local")
```

Remove the `rerank=` argument to turn reranking off entirely.

## Phone numbers need a salt

```
DreamAPIError: Deriving user ids from phone numbers needs a private salt, and DREAM_IDENTITY_SALT is unset or still a published placeholder. Set it to a long random value once and never change it (changing it later re-partitions every user):
```

When you pass `phone_number=` instead of `user_id=`, MemDream derives the user id from
the number using a private salt, so the stored data cannot be matched by guessing
numbers. Callers that pass `user_id` do not need a salt.

**Fix:** generate a salt once and set it in your environment. In PowerShell:

```powershell
$env:DREAM_IDENTITY_SALT = python -c "import secrets; print(secrets.token_urlsafe(32))"
```

On macOS or Linux, use `export DREAM_IDENTITY_SALT=$(python -c "import secrets; print(secrets.token_urlsafe(32))")`.
Keep the value somewhere safe. Changing it later gives every phone number a new user id,
so existing memories become unreachable. You can also pass `identity_salt=` to the
constructor instead of using the environment.

## Optional extra not installed

Some providers need a package that is not installed by default. The error says which
one.

Qdrant:

```
DreamAPIError: qdrant-client is required. Install with: pip install 'memdream[qdrant]' (code=provider_error, status=502)
```

LangChain:

```
ImportError: The LangChain integration needs LangChain 1.x: pip install 'memdream[langchain]'
```

**Fix:** install the extra named in the message. In PowerShell, use double quotes:

```powershell
python -m pip install "memdream[qdrant]"
python -m pip install "memdream[langchain]"
```

If you are working from a clone of the repository, run `python -m pip install -e ".[qdrant]"`
from the folder that contains `pyproject.toml`. Running `pip install -e` from any other
folder fails with `does not appear to be a Python project`.

## Default embeddings need Azure settings

```
ValueError: Azure OpenAI is selected but AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY is not set. Set them in .env, or switch DREAM_LLM_PROVIDER / DREAM_EMBEDDING_PROVIDER to 'fake' for offline development.
```

If you set `llm=` but not `embeddings=`, MemDream uses Azure OpenAI for embeddings. The
message names both variables, so check both.

**Fix:** choose the embeddings provider yourself:

```python
mem = MemDream(
    llm="openai:gpt-6-luna",
    embeddings="openai:text-embedding-3-small",
    ...
)
```

Or, for offline testing, `embeddings="fake"`. The README's quick start shows the full
set of options.

## Can't connect to MongoDB

```
pymongo.errors.ServerSelectionTimeoutError: localhost:27017: [WinError 10061] No connection could be made because the target machine actively refused it
```

MemDream stores memories in MongoDB unless told otherwise, and `python -m memdream inspect`
always connects to it. On macOS or Linux the wording of the last part differs, but the
error is the same: nothing is listening on port 27017.

**Fix:** start MongoDB. From a clone of the repository, `docker compose up` starts MongoDB
and the API. Or, to try MemDream without a database, pass `database="memory"`. Memories
are kept only while the process runs.

## LangChain: async client called with invoke

```
TypeError: AsyncMemDream is async: use agent.ainvoke / astream (or retriever.ainvoke), or pass the sync MemDream / DreamClient instead.
```

The LangChain integration cannot await an async client from a synchronous `invoke()`.

**Fix:** use one of the two options the message gives:

```python
# Keep the async client and call the async method
docs = await retriever.ainvoke("where does the user live?")

# Or use the synchronous client
from memdream import MemDream
mem = MemDream(...)
```

## Nothing was remembered

MemDream records every decision, including the ones that store nothing. Read them with
`audit()`:

```python
for d in mem.audit(limit=10):
    print(d.get("action"), "-", d.get("reason"))
```

A repeated message is a `NOOP`, with the reason:

```
NOOP - exact duplicate of mem_93a7d57b4edf4c2fadb12540
```

The reason explains each decision. `ADD` with `no related memory exists for this user`
means the message was stored as new. To see what is stored, and what replaced what, use
the CLI, which needs the database to be running:

```powershell
python -m memdream inspect --user alice
```

## Old pyarrow with LanceDB (from source)

*Not reproduced on a running install.* This warning is written to the log when LanceDB
is used with pyarrow older than 19:

```
pyarrow < 19 with lancedb can crash the process when onnxruntime is also loaded. pip install 'pyarrow>=19'.
```

The log line uses the event name `lancedb_old_pyarrow`. On Windows, an older pyarrow can
crash the Python process without any traceback once `onnxruntime` is imported. Packages
that pull in `onnxruntime` include `qdrant-client`, `chromadb` and `fastembed`.

**Fix:**

```powershell
python -m pip install "pyarrow>=19"
```

## Built-in prompts not found (from source)

*Not reproduced on a running install.* The `prompts` command reports this if the built-in
prompt files are missing from your installation:

```
The built-in prompts are not bundled with this install. Copy them from
https://github.com/Mamlesh18/MemDream/tree/main/prompts
```

**Fix:** copy the prompt files from that folder, then point MemDream at them:

```python
mem = MemDream(..., prompts="./prompts")
```

Running `python -m memdream prompts ./prompts` copies the built-in prompts into a folder
you can edit. It never overwrites a file you have already changed. If you run it again,
it reports:

```
kept    ./prompts/extraction.md  (already there; --force to replace)
```

Add `--force` only when you want to replace your edits with the built-in versions.
