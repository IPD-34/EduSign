"""Measured-only GPU-hour plans from real session timing JSONs; no estimates guessed."""
import argparse
import json
import math
from pathlib import Path


def positive(value, name, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"missing/invalid measured {name}")
    return value


def build_budget(paths):
    if not paths:
        raise ValueError("timing JSON inputs required")
    runs, seen = [], set()
    for path in paths:
        payload = json.loads(Path(path).read_text())
        for run in payload.get("runs", [payload]):
            if run.get("schema_version") != 1 or run.get("dry_run") is not False:
                raise ValueError("budget requires real measurements; dry-run timings are not GPU evidence")
            if run["run_id"] in seen:
                raise ValueError("duplicate timing run; refusing to double count GPU-hours")
            seen.add(run["run_id"])
            positive(run["gpu_hours"], "GPU-hours", zero=True)
            positive(run["peak_gpu_mem_mb"], "torch peak GPU memory", zero=True)
            runs.append(run)
    if not runs:
        raise ValueError("no timing runs")
    lines = ["# Measured GPU budget", "",
             f"Observed allocated GPU-hours: {sum(r['gpu_hours'] for r in runs):.6f}", "",
             "These are allocated wall-clock GPU-hours, not utilization-weighted time. "
             "Torch allocator peaks exclude ONNX Runtime; total extraction GPU memory is UNKNOWN.", "",
             "| Phase | Profile | Extraction clips | Epochs | Planned GPU-hours |", "|---|---|---:|---:|---:|"]
    count, plans = 0, {}
    for run in runs:
        for phase in run.get("plan", []):
            profile = phase["profile"]
            key = (phase["name"], profile, run["gpu_name"], run["profile_signature"])
            if key in plans:
                if plans[key] != phase:
                    raise ValueError("conflicting plans for the same measured profile")
                continue
            plans[key] = phase
            measured = [r for r in runs if r["profile"] == profile and r["gpu_name"] == run["gpu_name"]
                        and r["profile_signature"] == run["profile_signature"]]
            # No scaling between different train sizes/stages/hardware profiles.
            extraction = [e["seconds"] for r in measured for e in r["events"]
                          if e["kind"] == "extraction" and e.get("complete")]
            epochs = [e["seconds"] for r in measured for e in r["events"]
                      if e["kind"] == "epoch" and e.get("complete")]
            nclips, nepochs = phase["extraction_clips"], phase["epochs"]
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (nclips, nepochs)):
                raise ValueError("plan counts must be nonnegative integers supplied in config")
            if (nclips and not extraction) or (nepochs and not epochs):
                raise ValueError(f"UNKNOWN: missing measured extraction/epoch samples for {profile}")
            for seconds in extraction + epochs:
                positive(seconds, "duration")
            seconds = (nclips * sum(extraction) / len(extraction) if nclips else 0)
            seconds += nepochs * sum(epochs) / len(epochs) if nepochs else 0
            gpu_counts = {r["gpu_count"] for r in measured}
            if len(gpu_counts) != 1:
                raise ValueError("inconsistent allocated GPU count")
            hours = seconds * positive(next(iter(gpu_counts)), "GPU count") / 3600
            lines.append(f"| {phase['name']} | {profile} | {nclips} | {nepochs} | {hours:.6f} |")
            count += 1
    if not count:
        raise ValueError("UNKNOWN: no future budget_plan provided in timing JSONs")
    lines += ["", "Plan uses observed mean seconds/clip and mean complete seconds/epoch on the same profile/hardware. "
              "Epoch duration includes validation. Cache hits and interrupted epochs are excluded from rates. "
              "Download, setup and interruption overhead are not included in the future plan; "
              "they remain in observed allocated GPU-hours. No extrapolation across unseen dataset sizes or stages."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    text = build_budget(args.timings)  # validate all inputs before changing any report
    Path(args.out).write_text(text, encoding="utf-8")
    return args.out


if __name__ == "__main__":
    main()
