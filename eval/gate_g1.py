"""G1 from EXISTING predictions only; no model imports or predictions written.

Reuse reporting.summarize -> bootstrap.paired_bootstrap (1000 seeded clip draws).
Decision deltas are bootstrap mean_delta (fine-tuned minus zero-shot); retain
full-corpus point deltas too. p is the existing one-sided fraction delta<=0.
Run metadata attests decoding/model/manifest; it does not cryptographically bind
an arbitrary existing CSV to those weights. The operator must supply its actual
matching run artifacts. No real prediction availability is assumed.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import splits
from eval import reporting
from eval.run_eval import read_references
from scripts.check_gate import load_controls


def thresholds(bleu=2.0, chrf=3.0, alpha=0.05):
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (bleu, chrf, alpha)):
        raise ValueError("thresholds must be finite numbers")
    if bleu < 0 or chrf < 0 or not 0 < alpha <= 1:
        raise ValueError("delta thresholds must be nonnegative; require 0 < alpha <= 1")
    return {"bleu_mean_delta_min": bleu, "chrf_mean_delta_min": chrf, "p_value_max_exclusive": alpha}


def verdict(paired, limits):
    failed = []
    for name in ("bleu", "chrf"):
        if not all(math.isfinite(paired[name][key]) for key in ("mean_delta", "p_value")):
            raise ValueError("nonfinite G1 statistics")
        if not 0 <= paired[name]["p_value"] <= 1:
            raise ValueError("invalid paired p-value")
        if paired[name]["mean_delta"] < limits[f"{name}_mean_delta_min"]:
            failed.append(f"{name} mean delta below minimum")
        if paired[name]["p_value"] >= limits["p_value_max_exclusive"]:
            failed.append(f"{name} paired p-value not below maximum")
    return {"verdict": "FAIL" if failed else "PASS", "failed_conditions": failed}


def read_real_predictions(source):
    def read(fh):
        fields = csv.DictReader(fh).fieldnames or []
        fh.seek(0)
        return reporting.read_predictions(fh, "real" if "condition" in fields else None)
    if hasattr(source, "read"):
        return read(source)
    with open(source, newline="", encoding="utf-8-sig") as fh:
        return read(fh)


def load_metadata(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prediction_from_summary(meta):
    """Use the producer's session directory and label, never its notebook profile."""
    cfg = meta.get("provenance", {}).get("config", {})
    directory = cfg.get("predictions_dir")
    label = meta.get("label")
    if not directory or not label:
        raise ValueError("UNKNOWN prediction location: summary needs predictions_dir and label")
    if Path(label).name != label or '/' in label or '\\' in label:
        raise ValueError("invalid prediction label in summary")
    if cfg.get("label", label) != label:
        raise ValueError("summary label differs from producer config")
    return str(Path(directory) / f"{label}_real.csv")


def validate_metadata(meta, rows, *, fine_tuned):
    # Current summary uses provenance; older compute_metrics records decoding at
    # top level. Recognize both rather than declaring existing settings unknown.
    provenance = meta.get("provenance", meta)
    if "num_beams" not in provenance or "max_new_tokens" not in provenance:
        raise ValueError("UNKNOWN decoding settings: require eval runner provenance num_beams/max_new_tokens")
    if provenance["num_beams"] != 4 or provenance["max_new_tokens"] != 100:
        raise ValueError("decoding must be beam 4 and max_new_tokens 100")
    if "manifest_identity" not in meta:
        raise ValueError("UNKNOWN manifest binding in legacy metadata; require matching Phase 1 summary")
    if meta["manifest_identity"] != reporting.manifest_identity(rows):
        raise ValueError("run metadata does not match this manifest")
    if meta.get("n_clips") != len(rows):
        raise ValueError("run metadata clip count mismatch")
    cfg = provenance.get("config", {})
    if cfg.get("control") not in ("real", "all") or "real" not in meta.get("systems", {}):
        raise ValueError("G1 requires a real-pose run")
    cap = cfg.get("max_frames")
    if cfg.get("dtype") != "fp32" or isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 256:
        raise ValueError("run metadata must declare fp32 and frame cap <=256")
    if not isinstance(meta.get("seed"), int) or isinstance(meta.get("seed"), bool):
        raise ValueError("UNKNOWN deterministic run seed")
    if bool(cfg.get("adapter_path")) != fine_tuned:
        raise ValueError("run metadata must identify zero-shot base versus fine-tuned adapter")
    if not cfg.get("checkpoint"):
        raise ValueError("UNKNOWN base checkpoint identity in run metadata")
    return {"checkpoint": cfg["checkpoint"], "adapter_path": cfg.get("adapter_path"),
            "seed": meta["seed"], "dtype": cfg["dtype"], "max_frames": cfg["max_frames"],
            "num_beams": provenance["num_beams"], "max_new_tokens": provenance["max_new_tokens"]}


def signer_counts(rows, train_rows):
    signers, train_signers = {r["signer_id"] for r in rows}, {r["signer_id"] for r in train_rows}
    return {"eval_signers": len(signers), "train_signers": len(train_signers),
            "eval_signers_shared_with_train": len(signers & train_signers),
            "eval_signers_unseen_in_train": len(signers - train_signers)}


def build_report(rows, train_rows, references, baseline, fine_tuned, baseline_meta,
                 fine_meta, control_report, *, seed, label, limits=None, provisional=False, strict=False):
    limits = limits if limits is not None else thresholds()
    splits.assert_disjoint(rows, train_rows)
    counts = signer_counts(rows, train_rows)
    if strict and counts["eval_signers_shared_with_train"]:
        raise ValueError("strict manifest has training signers")
    if strict and len(rows) < 30:
        raise ValueError("PROVISIONAL strict set is unusable: fewer than 30 clips")
    a = validate_metadata(baseline_meta, rows, fine_tuned=False)
    b = validate_metadata(fine_meta, rows, fine_tuned=True)
    if any(a[key] != b[key] for key in ("checkpoint", "seed", "max_frames")):
        raise ValueError("base checkpoint/eval seed/frame cap differs between runs")
    reporting.validate_report(control_report, require_controls=True)
    c = validate_metadata(control_report, rows, fine_tuned=True)
    if c != b:
        raise ValueError("control metadata does not match fine-tuned model run")
    result = reporting.summarize(rows, references, {"baseline": baseline, "finetuned": fine_tuned},
                                 seed, label=label, small_group_n=30 if strict else 10)
    paired = result["comparisons"]["finetuned-minus-baseline"]["metrics"]
    for name, observed in result["systems"]["baseline"]["metrics"].items():
        expected = baseline_meta["systems"]["real"]["metrics"][name]["estimate"]
        if not math.isclose(observed["estimate"], expected, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("zero-shot real predictions do not match baseline run metadata scores")
    for name, observed in result["systems"]["finetuned"]["metrics"].items():
        if not math.isclose(observed["estimate"], control_report["systems"]["real"]["metrics"][name]["estimate"],
                            rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("fine-tuned real predictions do not match control summary scores")
    decision = verdict(paired, limits)
    # Metrics/counts only: no clip lists, predictions, references or input paths.
    result.pop("clip_ids", None)
    result.pop("provenance", None)
    result["g1"] = {**decision, "thresholds": limits, "delta_statistic": "bootstrap mean_delta"}
    result["signer_overlap"] = counts
    result["provisional"] = provisional
    if provisional:
        result["label"] = "PROVISIONAL " + label
    result["strict_signer_disjoint"] = strict
    result["controls"] = {key: control_report[key] for key in
                          ("label", "n_clips", "seed", "n_resamples", "metric_settings", "systems", "comparisons")}
    # Resources are not needed by G1 and can include non-metric provenance.
    result["controls"]["systems"] = {name: {k:v for k,v in system.items() if k in ("metrics", "breakdowns")}
                                     for name, system in result["controls"]["systems"].items()}
    return result


def markdown(report):
    decision = report["g1"]
    lines = ["# Gate G1" + (" — PROVISIONAL" if report["provisional"] else ""), "",
             f"Verdict: **{decision['verdict']}**", "",
             "Decision uses bootstrap mean delta; all thresholds are inclusive except p < alpha.",
             f"Thresholds: {decision['thresholds']}", ""]
    lines += [f"- Failed: {condition}" for condition in decision["failed_conditions"]]
    overlap = report["signer_overlap"]
    lines += ["", f"Signer overlap: {overlap['eval_signers_shared_with_train']} of "
              f"{overlap['eval_signers']} evaluation signers also occur in training.", "",
              reporting.markdown(report), "## Fine-tuned controls", "",
              reporting.markdown(report["controls"])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    import os
    import yaml
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    config_arg, _ = pre.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML input paths/policy; CLI overrides config")
    needed = ("manifest", "train_manifest", "baseline_predictions", "finetuned_predictions",
              "baseline_metadata", "finetuned_metadata", "controls_metrics", "references", "label", "out")
    for name in needed:
        parser.add_argument("--" + name.replace("_", "-"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-bleu-delta", type=float, default=2.0)
    parser.add_argument("--min-chrf-delta", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--strict", action="store_true")
    if config_arg.config:
        cfg = yaml.safe_load(Path(config_arg.config).read_text())
        if not isinstance(cfg, dict) or set(cfg) - {a.dest for a in parser._actions}:
            raise ValueError("G1 config has unknown fields or is not a mapping")
        cfg = {k: os.path.expandvars(v) if isinstance(v, str) else v for k,v in cfg.items()}
        if any(isinstance(v, str) and "${" in v for v in cfg.values()):
            raise ValueError("UNKNOWN/unresolved G1 input environment variable")
        parser.set_defaults(**cfg)
    args = parser.parse_args(argv)
    if any(not getattr(args, name) for name in needed if name != "finetuned_predictions"):
        parser.error("required inputs missing; supply " + ", ".join(needed))
    limits = thresholds(args.min_bleu_delta, args.min_chrf_delta, args.alpha)
    rows = reporting.read_manifest(args.manifest, train_manifest=args.train_manifest)
    train_rows = splits.read_rows(args.train_manifest)
    # Missing control input fails before scoring; reuse the existing gate helper.
    control_report = load_controls(args.controls_metrics, rows)
    fine_meta = load_metadata(args.finetuned_metadata)
    if not args.finetuned_predictions:
        args.finetuned_predictions = prediction_from_summary(fine_meta)
    result = build_report(rows, train_rows, read_references(args.references),
                          read_real_predictions(args.baseline_predictions), read_real_predictions(args.finetuned_predictions),
                          load_metadata(args.baseline_metadata), fine_meta, control_report,
                          seed=args.seed, label=args.label, limits=limits,
                          provisional="PROVISIONAL" in Path(args.manifest).name, strict=args.strict)
    path = Path(args.out)
    if path.suffix != ".json":
        raise ValueError("G1 output must be .json with companion Markdown")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"verdict": result["g1"]["verdict"], "failed_conditions": result["g1"]["failed_conditions"],
                      "n_clips": result["n_clips"]}))
    return 0 if result["g1"]["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
