"""Render baseline Markdown from complete Phase 1 metrics JSONs only.

No predictions, references, model or dataset are read. Legacy metrics without
breakdowns, paired statistics or latency are rejected; nothing is filled in.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import reporting


def build_report(paths):
    if not paths:
        raise ValueError("at least one metrics JSON is required")
    reports = [reporting.load_report(p, require_controls=True, require_latency=True) for p in paths]
    if len({r["label"] for r in reports}) != len(reports):
        raise ValueError("duplicate report labels")
    lines = ["# Baseline report (zero-shot, OpenASL pose-only checkpoint)", ""]
    for r in reports:
        if "first100" in r["label"].lower().replace("-", ""):
            lines += ["**Provisional first-100: deterministic first clips, not a random sample.**", ""]
        lines += [reporting.markdown(r), "## Resources", "",
                  "| Control | Wall time (s) |", "|---|---:|"]
        for control, system in r["systems"].items():
            resource = system["resources"]
            lines.append(f"| {control} | {resource['wall_time_s']:.4f} |")
        lines += ["", "Latency note: per-control wall time covers translation, excluding model construction and "
                  "bootstrap/reporting. GPU contention and asynchronous CUDA timing can affect it; these are "
                  "not clean per-clip latency benchmarks. Peak memory includes the resident model.", "",
                  "Metric definitions: " + "; ".join(r["metric_settings"].values()), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    # Validate every input before touching output, preserving any existing report on failure.
    text = build_report(args.metrics)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output


if __name__ == "__main__":
    main()
