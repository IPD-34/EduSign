"""Fit the calibration (temperature, min_coverage, conf_threshold) of any checkpoint on the 1,000 validation clips, for default mode and mirror V2.

    python demo/calibrate_checkpoint.py --ckpt weights\\train\\baseline_seed0\\best.pt --out-prefix demo\\calibration_v2_baseline
    python demo/calibrate_checkpoint.py --ckpt weights\\ASL_citizen_stgcn_weights.pt --dtype float64 --check-against demo\\calibration.json     # writes nothing

Writes <prefix>.json (default mode), <prefix>_mirror.json (mirror V2) and <prefix>_report.txt (aggregate numbers only). Refuses to overwrite any file.
Reused by import, not rewritten: calibrate_val.fit and coverage_of (the three values: temperature minimising the cross-entropy of softmax(logits / T);
min_coverage = lower boundary of the best of 4 equal-count hand-coverage groups; conf_threshold = the calibrated max probability that keeps 70% of the
clips; calibrate_val.py:52-67, from calibrate.py), calibrate_val.SAMPLE / read_csv (the validation index data/val_calib/sample.csv: 1,000 clips from 6
validation signers, labels from data/csv/val.csv), eval_checkpoint.load_model (released weights or a train_stgcn.py best.pt), dataset_local.preprocess and
mirror_tta.mirror (through eval_checkpoint), reliability_eval.ece / hits / softmax. Default mode = one pass; mirror V2 = (original + mirrored logits) / 2, as
mirror_calibrate.py does; the hand coverage is that of the original landmarks in both modes. The test and the sealed signers are never read: the index file
must be the validation one. --dtype float64 (the default) reproduces the stored calibration files; float32 can move the last digits.
--check-against FILE compares the fitted values with FILE and with the file beside it named like it plus _mirror (calibration.json -> calibration_mirror.json)
and writes nothing.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

import calibrate_val as cv
import eval_checkpoint as ec
from reliability_eval import N_BINS, ece, hits, softmax

torch.set_num_threads(1)
DATA = ec.DATA
BATCH = 50
PROTECTED = {"calibration.json", "calibration_mirror.json", "calibration_old_test300.json"}
FORBIDDEN_FOLDERS = [DATA / "train_landmarks", DATA / "sealed_signers", DATA / "test_signers"]
KEYS = ("temperature", "min_coverage", "conf_threshold")
FULL_N = 1000


def stop(message):
    sys.exit(f"STOP: {message}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- refusals (before anything is read or computed)

def check_index(path):
    if Path(path).resolve() != Path(cv.SAMPLE).resolve():
        stop("the index file must be the validation one (data\\val_calib\\sample.csv); the test and sealed signers are never used for calibration")


def output_names(prefix):
    prefix = Path(prefix)
    return [prefix.parent / f"{prefix.name}.json", prefix.parent / f"{prefix.name}_mirror.json", prefix.parent / f"{prefix.name}_report.txt"]


def check_outputs(prefix):
    prefix = Path(prefix).resolve()
    folder = prefix.parent
    if not (folder.is_relative_to(DEMO.resolve()) or folder.is_relative_to(DATA.resolve())):
        stop("--out-prefix must be under demo\\ (or data\\, which is git-ignored)")
    for forbidden in FORBIDDEN_FOLDERS:
        if folder.is_relative_to(forbidden.resolve()):
            stop(f"--out-prefix may not be inside data\\{forbidden.name}")
    if not folder.is_dir():
        stop(f"the folder of --out-prefix does not exist: {folder}")
    for path in output_names(prefix):
        if path.name in PROTECTED:
            stop(f"--out-prefix would write {path.name}, an existing calibration file name")
        if path.exists():
            stop(f"{path.name} already exists; not overwriting it")
    return prefix


# ---- the validation clips

def read_validation(max_clips=None):
    """(clip stems, class indices, signer count). Same checks as calibrate_val.main: the signers are validation signers and in no other split."""
    check_index(cv.SAMPLE)
    sample = cv.read_csv(cv.SAMPLE)
    splits = {name: cv.read_csv(DATA / "csv" / f"{name}.csv") for name in ("train", "val", "test")}
    people = {name: {r["Participant ID"] for r in rows} for name, rows in splits.items()}
    val = {r["Video file"]: r for r in splits["val"]}
    signers = {r["Participant ID"] for r in sample}
    if not (signers <= people["val"] and not signers & (people["train"] | people["test"])
            and all(val.get(r["Video file"], {}).get("Participant ID") == r["Participant ID"] for r in sample)):
        stop("the index holds clips that are not all validation-signer clips")
    if len(sample) != FULL_N and not max_clips:
        stop(f"the validation index has {len(sample)} clips, expected {FULL_N}")
    import json as _json
    raw = Path(ec.VOCAB).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ec.VOCAB_SHA256:
        stop("vocab.json is not the required file")
    position = {g: i for i, g in enumerate(_json.loads(raw.decode("utf-8")))}
    chosen = sample[:max_clips] if max_clips else sample
    stems = [Path(r["Video file"]).stem for r in chosen]
    y = np.array([position[val[r["Video file"]]["Gloss"].strip()] for r in chosen])
    missing = sum(not (cv.POSES / f"{s}.npy").exists() for s in stems)
    if missing:
        stop(f"{missing} validation landmark files are missing")
    return stems, y, len({r["Participant ID"] for r in chosen})


def score_clips(model, stems, dtype, device):
    """(default logits, mirror logits, hand coverage): float64 arrays, the loop of eval_checkpoint.score without its float32 cast."""
    plain, mirrored, coverage = [], [], []
    for start in range(0, len(stems), BATCH):
        arrays = [np.load(cv.POSES / f"{s}.npy") for s in stems[start:start + BATCH]]
        coverage += [cv.coverage_of(a) for a in arrays]
        with torch.no_grad():
            for group, sink in ((arrays, plain), ([ec.mirror(a) for a in arrays], mirrored)):
                x = torch.stack([ec.preprocess(a) for a in group]).to(device=device, dtype=dtype)
                sink.append(model(x).double().cpu().numpy())
        print(f"scored {min(start + BATCH, len(stems))}/{len(stems)}", file=sys.stderr, flush=True)
    return np.concatenate(plain), np.concatenate(mirrored), np.array(coverage)


# ---- the fit and its report

def fit_mode(logits, y, coverage):
    """The three values (calibrate_val.fit) and the aggregate numbers of the report."""
    values = cv.fit(logits, y, coverage)
    top1, top5 = hits(logits, y)
    before, after = softmax(logits), softmax(logits / values["temperature"])
    kept = after.max(1) >= values["conf_threshold"]
    stats = {"top1": int(top1.sum()), "top5": int(top5.sum()), "n": len(y),
             "ece_before": float(ece(before.max(1), top1)), "ece_after": float(ece(after.max(1), top1)),
             "kept": float(kept.mean()), "kept_top1": float(top1[kept].mean()) if kept.any() else float("nan"),
             "below_min_coverage": float((coverage < values["min_coverage"]).mean())}
    return values, stats


def report_lines(label, values, stats):
    n = stats["n"]
    return [f"--- {label} ---",
            f"clips {n}; val top-1 {stats['top1']}/{n} = {100 * stats['top1'] / n:.2f}%, top-5 {stats['top5']}/{n} = {100 * stats['top5'] / n:.2f}%",
            f"temperature     {values['temperature']!r}", f"min_coverage    {values['min_coverage']!r}", f"conf_threshold  {values['conf_threshold']!r}",
            f"ECE ({N_BINS} bins) before scaling (T=1): {stats['ece_before']:.4f}; after scaling (fitted T): {stats['ece_after']:.4f}",
            f"threshold rule: {100 * stats['kept']:.1f}% of the clips have calibrated confidence >= conf_threshold (the rule aims at 70%); "
            f"top-1 among them {100 * stats['kept_top1']:.2f}%",
            f"clips with hand coverage below min_coverage: {100 * stats['below_min_coverage']:.1f}%"]


def compare(label, fitted, path, n):
    existing = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = [f"{label}: fitted vs {Path(path).name}"]
    exact = True
    for key in KEYS:
        diff = abs(fitted[key] - existing[key])
        tolerance = 0 if key == "min_coverage" else 1e-9
        exact &= diff <= tolerance
        lines.append(f"  {key:<15} fitted {fitted[key]!r:<24} existing {existing[key]!r:<24} |difference| {diff:.3e}")
    lines.append("  " + ("MATCH to the stored precision (min_coverage equal, the others within 1e-9)" if exact else "DIFFERENT"))
    return lines, exact


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--set", choices=["val", "test", "sealed"], default="val", dest="set_name")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out-prefix", type=Path, help="under demo\\ (or data\\); writes <prefix>.json, <prefix>_mirror.json, <prefix>_report.txt")
    parser.add_argument("--check-against", type=Path, help="compare with this file (and its _mirror sibling); nothing is written")
    parser.add_argument("--max-clips", type=int, help="only the first N validation clips (tests)")
    parser.add_argument("--index", type=Path, default=cv.SAMPLE, help="must be the validation index; any other file is refused")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.set_name != "val":
        stop(f"--set {args.set_name} is refused: the calibration is fitted on validation clips only")
    check_index(args.index)
    if args.check_against:
        if args.out_prefix:
            stop("--check-against writes nothing; do not give --out-prefix with it")
        mirror_file = args.check_against.with_name(args.check_against.stem + "_mirror" + args.check_against.suffix)
        for path in (args.check_against, mirror_file):
            if not path.is_file():
                stop(f"{path.name} does not exist")
    else:
        if not args.out_prefix:
            stop("give --out-prefix (or --check-against)")
        prefix = check_outputs(args.out_prefix)
    dtype, device = getattr(torch, args.dtype), torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("no cuda device")

    stems, y, n_signers = read_validation(args.max_clips)
    model, kind = ec.load_model(args.ckpt, dtype, device)
    print(f"checkpoint: {kind}", file=sys.stderr)
    plain, mirrored, coverage = score_clips(model, stems, dtype, device)
    fits = {"default": fit_mode(plain, y, coverage), "mirror": fit_mode((plain + mirrored) / 2, y, coverage)}

    lines = ["CALIBRATION FIT ON THE VALIDATION CLIPS (aggregate numbers only: no clip, gloss or participant name)", "",
             f"checkpoint: {args.ckpt.name}, SHA256 {ec.sha(args.ckpt)}; format: {kind}",
             f"validation clips {len(stems)} from {n_signers} validation signers (data\\val_calib\\sample.csv); dtype {args.dtype}; device {args.device}",
             "default = one pass; mirror V2 = (original + mirrored logits) / 2; hand coverage of the original landmarks in both"]
    for label, key in (("default mode", "default"), ("mirror V2", "mirror")):
        lines += [""] + report_lines(label, *fits[key])
    if args.check_against:
        matches = []
        lines += ["", "CHECK AGAINST EXISTING FILES (nothing is written)"]
        for key, path in (("default", args.check_against), ("mirror", mirror_file)):
            compared, exact = compare(key, fits[key][0], path, len(stems))
            lines += compared
            matches.append(exact)
        if len(stems) != FULL_N:
            lines.append(f"NOTE: fitted on {len(stems)} clips, the existing files on {FULL_N}: differences are expected and mean nothing.")
        print("\n".join(lines))
        return 0 if (all(matches) or len(stems) != FULL_N) else 1

    for path, key in ((output_names(prefix)[0], "default"), (output_names(prefix)[1], "mirror")):
        with open(path, "xb") as f:                          # "x": never overwrites
            f.write((json.dumps(fits[key][0], indent=2) + "\n").encode("utf-8"))
    names = output_names(prefix)
    lines += ["", f"wrote {names[0].name} (default mode), {names[1].name} (mirror V2) and this report"]
    with open(names[2], "xb") as f:
        f.write(("\n".join(lines) + "\n").encode("utf-8"))
    print("\n".join(lines))
    for path in names:
        print(f"SHA256 {sha(path)}  {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
