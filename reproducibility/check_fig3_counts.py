"""Verify the two positive-pair counts in Fig. 3 from archived contrasts."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

archive = Path(__file__).resolve().parents[1] / "evidence/repeat_frozen_recheck/paired_runs.csv"
phases = {("PNW", "Historical"): "s", ("CRLBD", "Temporal"): "p"}
endpoints = ("raw", "effective")
families = ("LDR", "LEQ")
pairs = defaultdict(dict)

with archive.open(encoding="utf-8-sig", newline="") as source:
    for row in csv.DictReader(source):
        cohort = (row["domain"], row["cohort"])
        phase = phases[cohort]
        pair = (*cohort, row["model"], row["subset"], row["stream"])
        for endpoint in endpoints:
            if row["metric"] == f"{phase}_{endpoint}_20":
                if endpoint in pairs[pair]:
                    raise ValueError(f"Duplicate archived contrast for {pair}, {endpoint}")
                value = Decimal(row["value"])
                if not value.is_finite():
                    raise ValueError(f"Non-finite contrast for {pair}, {endpoint}")
                pairs[pair][endpoint] = value

groups = Counter(pair[:3] for pair in pairs)
expected = Counter({(*cohort, family): 6 for cohort in phases for family in families})
if groups != expected or any(set(values) != set(endpoints) for values in pairs.values()):
    raise ValueError(f"Incomplete set of matched fit pairs: {groups}")
counts = {endpoint: sum(values[endpoint] > 0 for values in pairs.values()) for endpoint in endpoints}
if counts != {"raw": 23, "effective": 19}:
    raise ValueError(f"Counts disagree with Fig. 3: {counts}")
print(f"Fig. 3 archived positive contrasts: raw {counts['raw']}/24; calibrated effective {counts['effective']}/24.")
