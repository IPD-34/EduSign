"""Print real/zeroed/shuffled CIs from an existing Phase 1 JSON or predictions.

No model imports. No arbitrary pass threshold: print paired real-control deltas
and their CIs, so the user can assess pose dependence. No predictions are saved.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import reporting
from eval.run_eval import read_references


def load_controls(path, rows):
    """Shared existing-metrics gate loader; requires all three controls."""
    report = reporting.load_report(path, require_controls=True)
    if report["manifest_identity"] != reporting.manifest_identity(rows):
        raise ValueError("gate metrics do not match the guarded manifest")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metrics", help="Phase 1 summary.json containing all three controls")
    source.add_argument("--predictions", help="existing combined id,condition,hypothesis CSV")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--references")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--label", default="control gate")
    parser.add_argument("--out", help="optional metrics JSON plus Markdown; no sentence output")
    args = parser.parse_args(argv)
    rows = reporting.read_manifest(args.manifest, args.limit, args.train_manifest)
    if args.metrics:
        report = load_controls(args.metrics, rows)
    else:
        if not args.manifest or not args.references or args.seed is None:
            parser.error("--predictions requires --manifest, --references and --seed")
        systems = {c: reporting.read_predictions(args.predictions, c) for c in ("real", "zeroed", "shuffled")}
        report = reporting.summarize(rows,
                                     read_references(args.references), systems, args.seed, label=args.label)
    if args.out:
        reporting.write_report(report, args.out)
    print(reporting.markdown(report, include_groups=False))
    return report


if __name__ == "__main__":
    main()
