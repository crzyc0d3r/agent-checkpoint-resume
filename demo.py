"""Decision drift vs. checkpoint-and-resume, side by side.

Three scenarios over the same batch of records:

  A. Baseline      — session 1 runs the full pipeline without incident.
  B. Stateless     — session 1 crashes on day 3; a *fresh* session 2
     restart         re-runs everything from scratch. Ambiguous judgment
                     calls get re-sampled and the final report drifts.
  C. Checkpointed  — the same crash, but session 2 resumes from the last
     resume          checkpoint. Every prior decision is reloaded verbatim
                     and the final report matches the baseline exactly.

Run:  python demo.py
"""

import copy
import os

from agent import CrashError, ResumableAgent
from interpreter import SimulatedLLM
from records import generate_records, is_ambiguous

CKPT = os.path.join("checkpoints", "agent_state.json")


def anomaly_ids(state: dict) -> set[str]:
    return {a["id"] for a in state["anomalies"]}


def date_map(state: dict) -> dict[str, str]:
    return {r["id"]: r["date_iso"] for r in state["normalized"]}


def main() -> None:
    records = generate_records(n=40, seed=7)
    n_ambiguous = sum(is_ambiguous(r["date"]) for r in records)
    print(f"Generated {len(records)} records ({n_ambiguous} with ambiguous dates)\n")

    # --- A. Baseline: session 1, no crash ------------------------------- #
    baseline = ResumableAgent(copy.deepcopy(records), SimulatedLLM(session_seed=1))
    base_state = baseline.run()
    print(f"[A] Baseline (session 1): {len(anomaly_ids(base_state))} anomalies flagged")

    # --- Crash: session 1 dies on day 3, after checkpointing days 1-2 --- #
    crashing = ResumableAgent(copy.deepcopy(records), SimulatedLLM(session_seed=1),
                              checkpoint_path=CKPT)
    try:
        crashing.run(crash_in="detect_anomalies")
    except CrashError as exc:
        print(f"\n!!! Agent crashed on day 3: {exc}")
        print(f"    Last checkpoint: {CKPT} "
              f"(completed: {crashing.state['completed']})\n")

    # --- B. Stateless restart: fresh session 2 re-runs everything ------- #
    stateless = ResumableAgent(copy.deepcopy(records), SimulatedLLM(session_seed=2))
    drift_state = stateless.run()

    base_dates, drift_dates = date_map(base_state), date_map(drift_state)
    flipped = [rid for rid in base_dates if base_dates[rid] != drift_dates[rid]]
    print(f"[B] Stateless restart (fresh session 2):")
    print(f"    {len(flipped)} of {n_ambiguous} ambiguous dates re-interpreted "
          f"differently, e.g. {flipped[:4]}")
    only_base = anomaly_ids(base_state) - anomaly_ids(drift_state)
    only_drift = anomaly_ids(drift_state) - anomaly_ids(base_state)
    print(f"    anomaly report drifted: {len(only_base)} lost, "
          f"{len(only_drift)} new vs. baseline")

    # --- C. Checkpointed resume: session 2 continues from the checkpoint - #
    resumed = ResumableAgent.resume(copy.deepcopy(records),
                                    SimulatedLLM(session_seed=2), CKPT)
    resumed_state = resumed.run()
    identical_dates = date_map(resumed_state) == base_dates
    identical_anoms = anomaly_ids(resumed_state) == anomaly_ids(base_state)
    print(f"\n[C] Checkpoint resume (session 2 continues session 1's state):")
    print(f"    date interpretations identical to baseline: {identical_dates}")
    print(f"    anomaly report identical to baseline:       {identical_anoms}")

    print("\nTakeaway: agent recovery is a consistency problem, not a retrieval")
    print("problem. Nondeterministic judgment calls make 'just re-run it'")
    print("unsafe — explicit checkpointing is what restores database-grade")
    print("crash recovery guarantees.")


if __name__ == "__main__":
    main()
