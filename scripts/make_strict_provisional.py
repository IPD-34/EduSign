"""ID-only provisional signer-disjoint subset; P1 owns the official strict set.

No evaluation. Keep only held-out clips whose signer_id is absent from full train.
Write the inspected four manifest columns, even when empty. Fewer than 30 clips
is UNUSABLE, prints counts and exits 2. Optional report contains counts only.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.splits import read_rows
from eval.reporting import read_manifest

FIELDS = ["clip_id", "article_id", "signer_id", "split"]


def derive(source, training):
    if any(not row.get("signer_id") for row in source + training):
        raise ValueError("missing signer_id")
    train_signers = {row["signer_id"] for row in training}
    return [row for row in source if row["signer_id"] not in train_signers]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", help="optional counts-only JSON and Markdown")
    args = parser.parse_args(argv)
    path = Path(args.out)
    if path.suffix != ".csv" or "PROVISIONAL" not in path.name:
        raise ValueError("output must be an ID-only CSV with PROVISIONAL in the filename")
    if path.resolve() in {Path(args.source).resolve(), Path(args.train).resolve()}:
        raise ValueError("refusing to overwrite a source/train manifest")
    source = read_manifest(args.source, train_manifest=args.train)
    training = read_rows(args.train)
    rows = derive(source, training)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    counts = {"label": "PROVISIONAL — P1 owns official strict set", "source_clips": len(source),
              "source_signers": len({r['signer_id'] for r in source}),
              "source_signers_shared_with_train": len({r['signer_id'] for r in source} & {r['signer_id'] for r in training}),
              "train_signers": len({r['signer_id'] for r in training}), "n_clips": len(rows),
              "n_signers": len({r['signer_id'] for r in rows}), "usable": len(rows) >= 30,
              "verdict": "NOT_EVALUATED" if len(rows) >= 30 else "FAIL",
              "status": "PROVISIONAL" if len(rows) >= 30 else "UNUSABLE: fewer than 30 clips; no G1 metrics computed"}
    if args.report:
        report = Path(args.report)
        if report.suffix != ".json" or "PROVISIONAL" not in report.name:
            raise ValueError("counts report must be a PROVISIONAL .json path")
        if report.resolve() in {Path(args.source).resolve(), Path(args.train).resolve(), path.resolve()}:
            raise ValueError("refusing to overwrite manifest with report")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        text = "# PROVISIONAL strict signer set\n\n" + "\n".join(f"- {k}: {v}" for k, v in counts.items()) + "\n"
        report.with_suffix(".md").write_text(text, encoding="utf-8")
    print(json.dumps(counts, sort_keys=True))
    return 0 if counts["usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
