# agent-checkpoint-resume

A pure-stdlib demonstration of why crashed AI agents cannot simply be
restarted the way databases are — and how checkpoint-and-resume fixes it.

## The problem: decision drift

When a database crashes, it replays its write-ahead log and reconstructs
the exact pre-crash state. Recovery is deterministic.

A long-running agent is different. Suppose it spends day 1 normalizing
thousands of financial records, and one record carries an ambiguous date
like `03/04/2026`. The agent (an LLM) reads it as March 4th, and every
downstream step — cross-referencing on day 2, anomaly detection on day 3 —
builds on that judgment. If the agent crashes on day 3 and you restart it
from scratch, a fresh LLM session may read the same date as April 3rd.
One flipped judgment call silently changes the whole final report. That is
**decision drift**: recovered state that is *plausible* but not *identical*.

## The fix: checkpoint-and-resume

After each completed step, the agent serializes its full state — progress,
accumulated decisions, and the reasoning log — to a JSON checkpoint. On
resume, completed steps are skipped and their decisions reload verbatim, so
no earlier judgment is ever re-sampled. This repo simulates the LLM with a
seeded stand-in so the drift is reproducible and the whole demo runs
offline in under a second.

Production platforms are starting to ship this as infrastructure — see
Google's [Agent Development Kit (ADK)](https://github.com/google/adk-python),
whose runtime supports pausing/resuming agents with their full context.

## Code map

| File | Responsibility |
|------|----------------|
| `records.py` | Generates synthetic financial records, ~40% with genuinely ambiguous `A/B/2026` dates |
| `interpreter.py` | `SimulatedLLM` — deterministic within a session, may flip ambiguous readings in a new session |
| `agent.py` | `ResumableAgent` — 3-step pipeline (normalize, cross-reference, detect anomalies), JSON checkpoint after each step, `resume()` loader, simulated `CrashError` |
| `demo.py` | Runs baseline vs. stateless-restart vs. checkpointed-resume and diffs the results |
| `requirements.txt` | Empty — standard library only |

## Architecture

```mermaid
flowchart TD
    R[records.py<br/>synthetic batch] --> A[ResumableAgent]
    L[SimulatedLLM<br/>session-seeded judgments] --> A
    A -->|day 1: normalize| S1[interpreted dates + reasoning log]
    S1 -->|day 2: cross-reference| S2[monthly statement buckets]
    S2 -->|day 3: detect anomalies| S3[anomaly report]
    A -->|after every step| CK[(JSON checkpoint)]
    CK -->|resume: reload decisions verbatim| A
    X[CrashError on day 3] -.interrupts.-> A
```

## Run it

```bash
python demo.py
```

Expected output (shape, not exact numbers):

```
[A] Baseline (session 1): N anomalies flagged
!!! Agent crashed on day 3: infrastructure failure while processing 2026-xx
[B] Stateless restart (fresh session 2):
    k of M ambiguous dates re-interpreted differently ...
    anomaly report drifted: x lost, y new vs. baseline
[C] Checkpoint resume (session 2 continues session 1's state):
    date interpretations identical to baseline: True
    anomaly report identical to baseline:       True
```

## What to take away

- Agent memory is usually framed as a *retrieval* problem (RAG, vector
  stores, context windows). Crash recovery is a *consistency* problem.
- LLM non-determinism means "re-run from scratch" is not a recovery
  strategy — it is a different execution.
- Explicit state serialization plus resume-from-checkpoint restores the
  guarantee databases have had for decades: recovered state == pre-crash
  state. The same machinery also enables indefinite human-in-the-loop
  pauses without burning compute.
