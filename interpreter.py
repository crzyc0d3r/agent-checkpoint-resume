"""A simulated LLM used by the agent to interpret messy fields.

The stand-in models the property of real LLM sampling that matters here:

* Within one session, repeated calls with the same input give the same
  answer (we memoize nothing — the per-call RNG is derived from the
  session seed and the input, so it is reproducible inside the session).
* A *new* session (a fresh process after a crash, a different sampling
  seed, a model update) may resolve a genuinely ambiguous input the
  other way.

Unambiguous inputs are parsed deterministically regardless of session.
"""

import random

from records import is_ambiguous


class SimulatedLLM:
    def __init__(self, session_seed: int):
        self.session_seed = session_seed

    def interpret_date(self, record_id: str, date_str: str) -> tuple[str, str]:
        """Return (ISO date, one-line reasoning)."""
        a, b, year = (int(p) for p in date_str.split("/"))
        if not is_ambiguous(date_str):
            # Only one reading is valid: the part > 12 must be the day.
            month, day = (a, b) if b > 12 else (b, a)
            return (f"{year:04d}-{month:02d}-{day:02d}",
                    f"{record_id}: '{date_str}' unambiguous -> month={month}")

        # Ambiguous: 'sample' an interpretation. Deterministic per
        # (session, input) pair, but a new session can flip it.
        rng = random.Random(f"{self.session_seed}|{record_id}|{date_str}")
        month_first = rng.random() < 0.5
        month, day = (a, b) if month_first else (b, a)
        reading = "month/day" if month_first else "day/month"
        return (f"{year:04d}-{month:02d}-{day:02d}",
                f"{record_id}: '{date_str}' ambiguous -> read as {reading}")
