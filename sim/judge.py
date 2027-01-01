"""Usage: python3 judge.py round01 round02 ..."""

import csv
import json
import math
import sys
from pathlib import Path


def assess(base):
    base = Path(base)
    result = []
    for row in map(json.loads, (base / "scores.jsonl").read_text().splitlines()):
        with (base / row["track"] / "trajectory.csv").open() as f:
            samples = [p for p in csv.DictReader(f) if float(p["s"]) >= 0.75]
        lat = sorted(float(p["abs_lateral"]) for p in samples)
        p95 = lat[math.ceil(0.95 * len(lat)) - 1] if lat else math.inf
        m = min((float(p["margin"]) for p in samples), default=-math.inf)
        ok = (
            float(row["progress"]) >= 8
            and float(row["seconds"]) <= 36
            and m >= 0
            and row["status"] == "pass"
        )
        result.append((row["track"], ok, ok and p95 <= 0.10 and m >= 0.16, p95, m))
    return result


if __name__ == "__main__":
    for base in sys.argv[1:]:
        scores = assess(base)
        print(
            base,
            "finished",
            sum(t[1] for t in scores),
            "robust",
            sum(t[2] for t in scores),
            "of",
            len(scores),
        )
        for name, ok, robust, p, m in scores:
            print(name, "+" if robust else "-" if ok else "X", round(p, 4), round(m, 4))
