"""Summarise data/g4_log.csv: top-1 and top-5 counts, rates and 95% Wilson intervals.

Run 1 only, run 2 only, and all attempts pooled; each overall and per signer, with the number of
distinct words.

    python demo/g4_summary.py [path to log]
"""
import csv
import math
import sys
from pathlib import Path

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "data" / "g4_log.csv"
COLUMNS = ["run", "signer", "target", "top1_hit", "top5_hit", "seconds_wait", "timestamp", "source"]
Z = 1.959964


def wilson(hits, n):
    p = hits / n
    denominator = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denominator
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def report(title, rows, indent=""):
    words = len({r["target"] for r in rows})
    print(f"{indent}{title}: {len(rows)} attempts, {words} distinct words")
    if not rows:
        return
    for column, label in (("top1_hit", "top-1"), ("top5_hit", "top-5")):
        hits = sum(int(r[column]) for r in rows)
        low, high = wilson(hits, len(rows))
        print(f"{indent}  {label}: {hits}/{len(rows)} = {100 * hits / len(rows):.1f}%  "
              f"[{100 * low:.1f}, {100 * high:.1f}]")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG
    if not path.exists():
        sys.exit(f"no log yet: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, fieldnames=COLUMNS) if r["run"] != "run"]
    if not rows:
        sys.exit(f"log is empty: {path}")

    other = sorted({r["run"] for r in rows} - {"1", "2"})
    if other:
        print(f"note: runs other than 1 and 2 are only in the pooled numbers: {other}")
    groups = [("RUN 1", [r for r in rows if r["run"] == "1"]),
              ("RUN 2", [r for r in rows if r["run"] == "2"]),
              ("ALL ATTEMPTS POOLED", rows)]
    for title, group in groups:
        report(title, group)
        for key in sorted({r["signer"].casefold() for r in group}):
            members = [r for r in group if r["signer"].casefold() == key]
            report(f"signer {members[0]['signer']}", members, indent="  ")
        print()


if __name__ == "__main__":
    main()
