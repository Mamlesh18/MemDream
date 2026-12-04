# Troubleshooting

Common first-run problems, with the exact error and the fix. Each entry quotes the
message MemDream actually raises, so you can search for it directly.

## "No prompt configured for: ..."

**What you see**

```
No prompt configured for: extraction, decision.

MemDream ships no prompts; each deployment writes its own, because what is
worth remembering depends on your product.

  extraction - Turns a conversation into candidate memories
  decision - Chooses ADD, SUPERSEDE, MERGE or NOOP for each candidate

Supply them in any of these ways:
  1. python -m memdream prompts ./prompts   (copy the starter set, then edit)
     and set DREAM_PROMPTS_DIR=./prompts
  2. MemDream(prompts='./prompts')  or  MemDream(prompts={'extraction': '...'})
  3. DREAM_PROMPTS__EXTRACTION='...' for a single prompt

See docs/prompts.md for what each prompt must return.
```

**Fix** - MemDream ships no prompts; you must supply them. Copy the starter set and point
MemDream at it:

```bash
python -m memdream prompts ./prompts
```

then either set `DREAM_PROMPTS_DIR=./prompts`, pass `prompts='./prompts'` to
`MemDream(...)`, or set a single prompt with `DREAM_PROMPTS__<NAME>`. See
[docs/prompts.md](prompts.md) for what each prompt must return.

## Missing API key

**What you see**

```
The API key was missing or rejected.
```

That is `DreamAuthError`. It means the provider the client is configured with did
not receive a key it accepted. The key belongs in the environment, not in source
(keys are deliberately excluded from the shorthand arguments).

**Fix** - set the key for the provider you are using, then start again:

| Provider | Environment variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google / Gemini | `GEMINI_API_KEY` (or the configured `api_key_env`) |
| OpenAI-compatible | the `api_key_env` you passed, if any |

Only the provider in use is needed. If you use `database="memory"` with the `fake`
provider for a quick try, no key is required.

## DREAM_IDENTITY_SALT is unset or a published placeholder

**What you see**

```
Deriving user ids from phone numbers needs a private salt, and
DREAM_IDENTITY_SALT is unset or still a published placeholder. Set it
to a long random value once and never change it (changing it later
re-partitions every user):
    DREAM_IDENTITY_SALT=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
or MemDream(..., identity_salt=...). Callers that pass user_id
instead of phone_number do not need a salt.
```

**Fix** - set a private salt once, before deriving any phone-number ids, and keep it
stable. Changing it later re-partitions every user.

```bash
export DREAM_IDENTITY_SALT=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
```

If you never pass a phone number and always pass an explicit `user_id`, you do not
need a salt. The default value is public and is refused on purpose.

## Optional extra not installed

**What you see** - one of these, depending on the backend:

```
qdrant-client is required. Install with: pip install 'memdream[qdrant]'
```
```
asyncpg is required. Install with: pip install 'memdream[pgvector]'
```
```
faiss-cpu is required for the FAISS vector store. Install it, or set DREAM_VECTOR_PROVIDER=memory for local runs.
```
```
pinecone is required. Install with: pip install 'memdream[pinecone]'
```
```
google-genai is required. Install with: pip install 'memdream[gemini]'
```

**Fix** - install the extra for the backend you selected. The example here is Qdrant:

```bash
pip install "memdream[qdrant]"
```

Other extras: `[pgvector]`, `[pinecone]`, `[gemini]`, and the vector-store extras
in `pyproject.toml`. For local runs without a server, set
`DREAM_VECTOR_PROVIDER=memory` (or `database="memory"`) and you need no vector
extra at all.

## Why was nothing remembered?

If `mem.add(...)` returns a `NOOP` and you expected a memory, the input was judged
redundant with what is already stored, or the prompt/model judged it not worth
keeping. That is a decision, not a failure. Nothing is lost: the decision and its
reason are recorded.

**Fix** - inspect the audit trail with `mem.audit()`:

```python
for op in mem.audit(limit=50):
    print(op.action, op.reason)
```

`mem.audit()` returns every Dream decision for the user, NOOPs included, and with a
`memory_id` returns only the decisions that touched that one memory. Use the `action`
and `reason` to see why a candidate was ignored. If a memory you expected is
superseded or merged, it is in the history, not gone.

---

Still stuck? Check [docs/architecture.md](architecture.md) for how a decision is
made and [docs/how-it-works.md](how-it-works.md) for the pipeline, then open an
issue with the exact message above.
