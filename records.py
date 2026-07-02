"""Synthetic financial records with deliberately ambiguous date fields.

A record's date is rendered as ``A/B/2026``. When both A and B are <= 12
and differ, the string is genuinely ambiguous: it could be month/day or
day/month. That ambiguity is where an LLM-powered agent has to make a
judgment call — and where nondeterminism can creep in on a restart.
"""

import random


def generate_records(n: int = 40, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    vendors = ["Acme Corp", "Globex", "Initech", "Umbrella", "Stark Industries",
               "Wayne Enterprises", "Hooli", "Vandelay", "Wonka Ltd", "Cyberdyne"]
    records = []
    for i in range(n):
        month = rng.randint(1, 12)
        # ~40% of records get a day that keeps the string ambiguous.
        if rng.random() < 0.4:
            day = rng.choice([d for d in range(1, 13) if d != month])
        else:
            day = rng.randint(13, 28)
        amount = round(rng.uniform(50.0, 5000.0), 2)
        records.append({
            "id": f"TXN-{i:04d}",
            "vendor": rng.choice(vendors),
            "amount": amount,
            "date": f"{month:02d}/{day:02d}/2026",
        })
    return records


def is_ambiguous(date_str: str) -> bool:
    a, b, _ = (int(p) for p in date_str.split("/"))
    return a <= 12 and b <= 12 and a != b
