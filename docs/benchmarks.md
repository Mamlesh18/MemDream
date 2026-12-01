# Benchmarks

Everything here is reproducible from a clone with an `OPENAI_API_KEY`. Result
files live in [`eval/results/`](../eval/results/). Every number names its
model, date and run size. Partial runs are labelled as partial.

## 1. Decision layer: MemDream's own suites

250 hand-written cases, 50 each: ADD, MERGE, SUPERSEDE, NOOP and SYNTHESIS.
They include the cases that must *not* fire, such as added detail that looks
like a contradiction, or two pets that look like duplicates.

```bash
python -m eval.run --provider openai                  # the decision step alone
python -m eval.run --provider openai --mode pipeline  # extraction from the raw message first
```

`gpt-4o-mini` + `text-embedding-3-small`, MemDream 0.1.1 default configuration, December 2026:

| Suite | Decision mode | Pipeline mode |
|---|---|---|
| ADD | 94% | 84% |
| MERGE | 98% | 86% |
| SUPERSEDE | 98% (100% right action) | 80% |
| NOOP | 100% | 98% |
| SYNTHESIS | 76%¹ | — |

Pipeline mode is lower mainly because extraction sometimes finds nothing to
store in the message (`NO_EXTRACTION`: 21 of 250 cases). That is the first
thing to tune for a new domain.

¹ Synthesis normally waits until a user has 20 memories, and a case holds 3–6.
The suite lowers only that gate. All 20 must-not-synthesise cases pass. It
creates 18 of 30 expected patterns; the misses are related memories that did
not cluster at the shipped threshold
([#11](https://github.com/Mamlesh18/MemDream/issues/11)).

## 2. LoCoMo

Maharana et al., ACL 2024: 10 long two-person conversations (5,882 turns) and
1,540 scored questions. The adversarial category is excluded, as is standard.
Every system uses the same answer model and judge (`gpt-4o-mini`, LLM-judge
"J" score plus token F1). Only how context is retrieved differs.

```bash
python -m eval.benchmarks.locomo                        # MemDream
python -m eval.benchmarks.locomo --system rag           # vector search over raw turns
python -m eval.benchmarks.locomo --system full-context  # whole conversation in the prompt
# keep ingestion if anything fails later (needs MongoDB):
python -m eval.benchmarks.locomo --database mongodb://localhost:27017/locomo --vector faiss:./eval/state/locomo
python -m eval.benchmarks.locomo --database mongodb://localhost:27017/locomo --vector faiss:./eval/state/locomo --reuse
```

| System | Questions | J | F1 | Status |
|---|---|---|---|---|
| RAG over raw turns (top 20) | 1,540 | 62.8 | 54.3 | complete |
| MemDream 0.1.1 | 40 (1 conversation) | 40.0 | 27.5 | **pilot only** |
| Full context | — | — | — | not yet run |

The pilot is too small to quote as a score, but it showed a real problem.
In casual conversation, MemDream chose MERGE in 329 of 726 decisions, folding
separate events ("camped at the beach", "camped in the mountains") into one
memory and losing detail. Fixing over-merging is the first improvement to
measure here.

## 3. LongMemEval (oracle split)

Wu et al., ICLR 2025: 500 questions. Each comes with only the sessions that
hold its evidence, so this measures what is stored and how changes are
handled, not haystack search. The question date is given to the answer model,
unanswerable questions must be declined, and a `gpt-4o` judge applies a rule
for each question type, as in the paper.

```bash
python -m eval.benchmarks.longmemeval
python -m eval.benchmarks.longmemeval --types knowledge-update
```

| Run | Questions | Accuracy | Status |
|---|---|---|---|
| MemDream 0.1.1 | 30 (5 per type) | 66.7% overall · 76.0% without assistant recall | **pilot only** |

Pilot by type, 5 questions each: knowledge-update 5/5, single-session-user
5/5, temporal-reasoning 4/5, multi-session 3/5, preference 2/5,
single-session-assistant 1/5. MemDream stores facts about the *user*, so
recalling what the assistant said is outside its design.

## Cost

Measured cost of storing memories with `gpt-4o-mini`: about $0.20 per LoCoMo
conversation (~590 turns), and about $0.0035 per LongMemEval question's
sessions. A full LoCoMo run costs roughly $3. A full LongMemEval oracle run
costs roughly $2, plus about $0.50 for the `gpt-4o` judge.
