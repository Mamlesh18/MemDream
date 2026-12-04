# Built-in prompts

These are the rules MemDream uses for each step when you pass `instructions=`.
You do not need to copy or edit them to use MemDream:

```python
MemDream(user_id="alice", instructions="What to remember in your product ...", ...)
```

Copy them out to read exactly what is sent to the model, or to replace a step:

```bash
python -m memdream prompts ./prompts     # copy them into your project
```

```python
MemDream(prompts={"extraction": open("my_extraction.md").read()}, instructions=...)
MemDream(prompts="./prompts", instructions=...)   # a whole edited directory
```

| File | Decides |
|---|---|
| `extraction.md` | what is worth remembering in a message |
| `decision.md` | ADD / SUPERSEDE / MERGE / NOOP for one fact against what is already known |
| `supersede.md` | SUPERSEDE or NOOP — only used in staged decision mode |
| `merge.md` | MERGE or NOOP — only used in staged decision mode |
| `synthesis.md` | whether a cluster of memories reveals a pattern |
| `compaction.md` | how to fold a crowd of low-value memories into one summary |

A step you do not replace keeps the built-in rules. If you give no
instructions at all, you must replace every step your configuration runs:
`extraction`, `decision` and `synthesis` by default.

## Editing them

**The whole file is the prompt.** There is no front matter and no comment
syntax: anything you write here is sent to the model, including this line if you
paste it in. (This README is not a prompt — only files named after a prompt are
loaded.)

`{domain}` anywhere in a file is replaced with your context: the `domain`
sentence and your `instructions`, or nothing when neither is set. Keep it in a
prompt you write if you want your instructions to reach that step.

You do **not** need to describe the JSON to return: MemDream appends the exact
output shape to every prompt. Keep the field names the prompt mentions
(`temporalNature`, `targetMemoryIds`, `sourceMemoryIds`) — those are the
contract.

Full guide, including what each prompt receives and must return:
[`docs/prompts.md`](../docs/prompts.md).
