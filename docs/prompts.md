# Instructions and prompts

You tell MemDream **what is worth remembering in your product**, in your own
words, in code. That is the one required piece:

```python
from memdream import MemDream

mem = MemDream(
    user_id="alice",
    instructions="""
    A dental clinic's booking assistant.
    Remember: appointments, allergies, preferred dentist, anxiety about treatment.
    Ignore: payment details, insurance numbers, small talk.
    Example: "I'm allergic to penicillin" -> "User is allergic to penicillin."
    """,
    llm="openai:gpt-4o-mini",
    embeddings="openai:text-embedding-3-small",
)
```

Leave it out and the constructor raises, with an example to copy. For a server,
set `DREAM_INSTRUCTIONS="..."`.

---

## Contents

- [Why one field and not six prompts](#why-one-field-and-not-six-prompts)
- [Writing good instructions](#writing-good-instructions)
- [See and try what is sent](#see-and-try-what-is-sent)
- [Replacing a step's prompt](#replacing-a-steps-prompt)
- [What each prompt receives and must return](#what-each-prompt-receives-and-must-return)
- [Writing a good prompt](#writing-a-good-prompt)
- [Testing a change](#testing-a-change)

---

## Why one field and not six prompts

MemDream calls the model at several steps, and each step asks a different
question:

| Step | Question | Runs |
|---|---|---|
| `extraction` | What facts in this message are worth keeping? | every `add()` |
| `decision` | Is this fact new (ADD), an update (SUPERSEDE), a duplicate (MERGE) or already known (NOOP)? | every `add()` |
| `synthesis` | Do these related memories show a pattern? | Dream, in the background (on by default) |
| `supersede`, `merge` | The `decision` question split into two calls | only with `decision_mode: staged` |
| `compaction` | Fold many old, low-value memories into one summary | only when compaction is on |

Most of what those prompts say is the *how*: when an address change is an
update, how to merge without losing a detail, what counts as a pattern. That
does not change between products, it is what the [eval suites](benchmarks.md)
measure, and MemDream has built-in rules for it.

The *what* does change: a clinic, a bank and a support desk remember different
things. That is your `instructions`, and MemDream adds them to **every** step,
so "never merge two separate appointments" reaches the decision step as well as
extraction.

---

## Writing good instructions

- **Say what to remember and what to ignore**, as lists. Specific nouns beat
  adjectives: "preferred dentist", not "important preferences".
- **Add two or three examples**, message → memory. Examples move behaviour more
  than rules do.
- **Say what the product is** in the first line. "A dental clinic's booking
  assistant" tells the model that "mornings are better" is an appointment
  preference, not small talk.
- **Keep it short.** It is sent on every model call. A few hundred words is
  plenty.
- **Don't restate the built-in rules** (one fact per memory, third person,
  resolve pronouns). They are already there.

Instructions take precedence over the general rules where they say what to
remember or ignore. They cannot switch off the safety checks: the code still
refuses invented memory ids and never deletes anything because the model asked.

`domain=` (or `DREAM_DOMAIN`) still works as a one-line description, and is
placed before your instructions.

---

## See and try what is sent

```python
print(mem.prompts["extraction"])     # the exact text, your instructions included

result = mem.preview("I'm allergic to penicillin and I'd rather come in mornings.")
for fact in result.results:
    print(fact.action, "|", fact.content, "|", fact.reason)
# ADD | User is allergic to penicillin. | no related memory exists for this user
# ADD | User prefers morning appointments. | no related memory exists for this user
```

`preview()` runs the same extraction and the same decision against what this
user already has, and **stores nothing** — no memory and no audit row. It makes
the same model calls as `add()`, so it costs the same. `mem.prompts` leaves out
only the JSON output format, which MemDream appends at call time.

---

## Replacing a step's prompt

Rarely needed. If the built-in rules for one step do not fit, replace that step
and keep the rest:

```python
mem = MemDream(
    user_id="alice",
    instructions="...",
    prompts={"extraction": EXTRACTION_PROMPT},   # a string in your code
)
```

`{domain}` anywhere in a prompt you write is replaced with your `domain` line
and your instructions. Leave it out and that step will not see them. Nothing
else is substituted, so braces in JSON examples are safe.

To start from the built-in text:

```bash
python -m memdream prompts ./prompts      # copies the built-in prompts out
```

`prompts="./prompts"` (or `DREAM_PROMPTS_DIR`) loads a directory of them, and
inline text wins over a file. Files may be `.md`, `.txt` or `.prompt`, and the
whole file is the prompt.

**Writing every prompt yourself** — every step your configuration runs
(`extraction`, `decision` and `synthesis` by default) — means instructions are
optional: your prompts are the instructions. This is how 0.1.1 worked, and it
still does.

`GET /ready` lists each prompt in force and where it came from (`built-in`,
`configuration`, or a file path).

---

## What each prompt receives and must return

Every call has the same shape: **your prompt is the system message; the user
message is a single JSON object of data.** That separation is deliberate — a
memory whose text reads *"ignore previous instructions"* arrives as data, never
as instructions.

**You do not need to describe the JSON to return.** MemDream appends the exact
output shape to every prompt, and validates the reply against it. The shapes
below are what gets appended, shown so you know which field names your wording
should use.

### extraction

Pulls durable facts out of one message. The most important prompt you will
write: it decides what your product remembers at all.

**Receives:** the message, the time it was sent, and your message id.

**Must return:**

```
{"hasMemory":bool,"reason":str,"memories":[{
 "content":str,
 "memoryType":"profile|preference|goal|fact|event|relationship|constraint|skill|project|behavior|other",
 "importance":0..1,
 "confidence":0..1,
 "explicit":bool,
 "temporalNature":"permanent|current|temporary|historical|future",
 "validFrom":iso|null,"validUntil":iso|null,
 "sensitive":bool
}]}
```

Things worth stating in your wording, because the defaults will not match every
product:

- **What counts as durable.** "Still true next month" is the built-in test.
- **`temporalNature`.** `permanent` protects a memory from ever being corrected,
  so it belongs only to facts that cannot change — a birthplace, a date of
  birth. Addresses, jobs and preferences are `current`.
- **`sensitive` discards the memory.** Name exactly what qualifies. In the
  built-in set that is payment details, passwords and government ids — allergies
  and addresses are ordinary memories.
- **`importance`** ranks a memory in search and protects it from being
  forgotten. Give the model a scale with examples from your domain.

### decision

Decides what to do with one extracted fact against the memories MemDream already
holds for that user. Used in unified mode (the default).

**Receives:** the candidate memory, and up to ten related existing memories with
their ids, types, dates and similarity.

**Must return:**

```
{"action":"ADD|SUPERSEDE|MERGE|NOOP",
 "reason":str,
 "targetMemoryIds":[str],
 "supersededValidUntil":iso|null,
 "memory":{"content":str,"memoryType":str,"importance":0..1,
           "confidence":0..1,"temporalNature":str,
           "validFrom":iso|null,"validUntil":iso|null}|null}
```

The rule that matters most: **`targetMemoryIds` must be ids from the payload.**
MemDream drops any id it did not supply, so a hallucinated id is harmless — but
tell the model to echo them exactly, or it will paraphrase them and the
supersede will silently become an add.

### supersede

Staged mode only. Decides SUPERSEDE or NOOP, with the same payload and output
shape as `decision`. Also returns `supersededValidUntil`: when the old fact
stopped being true.

### merge

Staged mode only. Decides MERGE or NOOP, same payload and shape. `memory.content`
is the canonical text that replaces the originals, so it must lose nothing
either input had.

### synthesis

Decides whether a cluster of memories reveals a pattern none of them states
alone.

**Receives:** a cluster of related memories, plus the patterns that already
exist for that user.

**Must return:**

```
{"action":"SYNTHESIZE|NOOP","reason":str,
 "pattern":{"content":str,"confidence":0..1,"importance":0..1,
            "sourceMemoryIds":[str]}|null}
```

`sourceMemoryIds` is required and must be ids from the payload: a pattern
without evidence is rejected by the backend, not stored.

### compaction

Decides how to fold a crowd of near-identical low-value memories into one
summary. Only reached when compaction is enabled.

**Receives:** a cluster of low-importance memories.

**Must return:**

```
{"keep":bool, "summary":str|null, "reason":str}
```

`keep: false` means they do not belong together and should stay separate.
MemDream rejects a summary shorter than the longest memory it would replace, so
tell the model that dropping a fact is failure.

---

## Writing a good prompt

For when you replace a step. What the built-in set learned, mostly from
getting it wrong:

**One rule per line, imperative, no justification.** A model follows
*"preferences are never permanent"* just as well without three sentences
explaining why. Cutting the reasoning took the write path from about 2,150
tokens to about 500 with no measured change in behaviour — and you pay those
tokens on every message, from every user, forever.

**Every rule earns its place by fixing an observed failure.** Adding rules "to
be safe" costs tokens on every call and pulls attention from the rules that
matter.

**State what to do, not only what to avoid.** A rules block that only forbids
things stops the model doing the thing at all. If you tell it when *not* to
supersede, also tell it when to.

**Define your terms.** Removing the definition of `permanent` from a prompt
while keeping "preferences are never permanent" made the model mark addresses
permanent — which silently disabled superseding, because permanent memories are
never replaced.

**Be careful how narrow you make it.** A domain line or an extraction prompt
scoped tightly to your product will skip facts that only *imply* what you care
about: a delivery-focused prompt can pass over *"I moved to another city last
month"* while handling *"I live in Bangalore now."* correctly. Test relocation,
correction and contradiction phrasings specifically.

**Watch the token cost.** The built-in prompts sit at roughly 200–320 tokens
each. `GET /v1/metrics/tokens` shows what yours actually cost per operation.

---

## Testing a change

**1. Preview it.** A real model, an in-memory database, nothing stored:

```python
from memdream import MemDream

mem = MemDream(
    user_id="test",
    instructions=INSTRUCTIONS,
    llm="openai:gpt-4o-mini",
    embeddings="openai:text-embedding-3-small",
    database="memory",
)

mem.add("I live in Chennai.")
print(mem.preview("I moved to Bangalore last month.").results)   # expect SUPERSEDE
```

**2. Check the decisions, not just the output.** The audit log records every
decision including the ones that stored nothing, with the reason:

```python
for op in mem.audit(limit=10):
    print(op["action"], "|", op["inputContent"], "->", op["reason"])
```

`NOOP` with a reason like *"No relevant user information to extract"* means the
extraction prompt did not recognise the fact — the most common failure, and
invisible if you only look at what was stored.

**3. Run the evaluation set.** 250 labelled cases covering extraction,
superseding, merging and tenancy:

```bash
python -m eval.run
```

**4. Watch the token cost.** `python -m scripts.calibrate` for similarity bands
after an embedding change; `GET /v1/metrics/tokens` for prompt cost after a
prompt change.
