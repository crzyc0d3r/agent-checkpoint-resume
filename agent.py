"""A resumable multi-day agent pipeline with JSON checkpointing.

The agent runs three "days" of work over a batch of financial records:

1. ``normalize``         — interpret every date field (the LLM-judgment step)
2. ``cross_reference``   — bucket records into monthly statements
3. ``detect_anomalies``  — flag records that are outliers within their month

After every completed step, the full agent state — progress, accumulated
decisions, and the reasoning log — is serialized to a JSON checkpoint.
On resume, completed steps are skipped and their decisions are reloaded
verbatim, so no earlier judgment call is ever re-sampled.
"""

import json
import os
from statistics import mean


class CrashError(RuntimeError):
    """Simulated infrastructure failure mid-step."""


class ResumableAgent:
    STEPS = ["normalize", "cross_reference", "detect_anomalies"]

    def __init__(self, records: list[dict], llm, checkpoint_path: str | None = None):
        self.records = records
        self.llm = llm
        self.checkpoint_path = checkpoint_path
        self.state = {
            "completed": [],
            "normalized": [],
            "buckets": {},
            "anomalies": [],
            "decision_log": [],
        }

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def checkpoint(self) -> None:
        if not self.checkpoint_path:
            return
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        with open(self.checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)

    @classmethod
    def resume(cls, records: list[dict], llm, checkpoint_path: str) -> "ResumableAgent":
        """Reload the last checkpoint: prior decisions come back verbatim."""
        agent = cls(records, llm, checkpoint_path)
        with open(checkpoint_path, encoding="utf-8") as f:
            agent.state = json.load(f)
        return agent

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #
    def run(self, crash_in: str | None = None) -> dict:
        for step in self.STEPS:
            if step in self.state["completed"]:
                continue  # already done before the crash — skip, keep decisions
            getattr(self, f"_{step}")(crash=(step == crash_in))
            self.state["completed"].append(step)
            self.checkpoint()
        return self.state

    def _normalize(self, crash: bool = False) -> None:
        self.state["normalized"] = []
        for rec in self.records:
            iso, why = self.llm.interpret_date(rec["id"], rec["date"])
            self.state["normalized"].append({**rec, "date_iso": iso})
            self.state["decision_log"].append(why)

    def _cross_reference(self, crash: bool = False) -> None:
        buckets: dict[str, list[str]] = {}
        for rec in self.state["normalized"]:
            month = rec["date_iso"][:7]  # YYYY-MM
            buckets.setdefault(month, []).append(rec["id"])
        self.state["buckets"] = buckets

    def _detect_anomalies(self, crash: bool = False) -> None:
        self.state["anomalies"] = []
        by_id = {r["id"]: r for r in self.state["normalized"]}
        months = sorted(self.state["buckets"])
        for i, month in enumerate(months):
            if crash and i >= len(months) // 2:
                raise CrashError(f"infrastructure failure while processing {month}")
            ids = self.state["buckets"][month]
            amounts = [by_id[r]["amount"] for r in ids]
            threshold = 1.75 * mean(amounts)
            for rid in ids:
                if by_id[rid]["amount"] > threshold:
                    self.state["anomalies"].append(
                        {"id": rid, "month": month, "amount": by_id[rid]["amount"]})
