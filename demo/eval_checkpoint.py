"""Evaluate one checkpoint, or compare two, on the 5 test signers with the protocol of the earlier results. Numbers only.

    python demo/eval_checkpoint.py --ckpt weights\\ASL_citizen_stgcn_weights.pt --dtype float64      # the baseline, 905/1500 expected
    python demo/eval_checkpoint.py --ckpt A.pt --ckpt-b B.pt --device cuda

Protocol (reused by import, not rewritten): the clips are the rows of data/test_signers_index.csv and their landmarks
data/test_signers/poses/<clip_id>.npy (enrol_features_test_signers.py); the model is model_local.build_model() with the checkpoint loaded over it
(strict); dataset_local.preprocess; clips in batches of 50; top-1 and top-5 by softmax rank (reliability_eval.hits); the mirror is
mirror_tta.mirror on the raw landmarks before the unchanged preprocess; default mode = the logits of one pass, mirror mode V2 = (logits of the
original + logits of the mirrored) / 2 (live_v2.sign_logits); 95% bootstrap over clips = reliability_eval.boot_ci (2000 resamples, seed 42).
Checkpoints: a plain state dict of the network (the released weights, recognised by their SHA256, and best.pt / last.pt of train_stgcn.py share
this format and keys); anything else (resume.pt, a whole pickled model, other keys or shapes) stops with an error.
A separate section at the END of the results, "SIGNER-LEVEL BOOTSTRAP", resamples the signers (not the clips) with replacement, pools the clips of the chosen
signers, 2000 resamples, seed 42 in its own numpy Generator (the clip-level draws above it are untouched), 95% percentile interval; for two checkpoints the
same signer resample is used for A and B. With so few signers it is wide and rough: it is reported next to, never instead of, the clip-level interval.
--set sealed refuses unless --allow-sealed is given. Results and the per-clip logits are written under data/ (git-ignored): <out>, and next to it
<out stem>_A.npy and _B.npy ((2, N, 2731) float32: [0] default, [1] mirror V2) and <out stem>_truth.npy ((2, N) int64: true class, anonymous signer
number). The printed and saved results hold aggregate numbers only: no clip, gloss or participant name.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import DATA, preprocess
from enrol_features_test_signers import VOCAB, VOCAB_SHA256
from mirror_tta import mirror
from model_local import WEIGHTS, build_model
from reliability_eval import boot_ci, hits

torch.set_num_threads(1)
BATCH = 50
SETS = {"test": (DATA / "test_signers_index.csv", DATA / "test_signers" / "poses"),
        "sealed": (DATA / "sealed_signers_index.csv", DATA / "sealed_signers" / "poses")}      # as extract_sealed_signers.py :33-34
RELEASED_SHA256 = "b08d84afb5a0fdf4c723fd7be2db897b2490a921ccf538cff1b345f905934d68"           # demo/README.md, "Expected:"
COLUMNS = ["clip_id", "signer", "gloss", "class_index"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- checkpoints

def load_model(path, dtype, device):
    """(model in eval mode, format text). STOPs with a clear message when the file is not a plain state dict of this network."""
    path = Path(path)
    if not path.is_file():
        sys.exit(f"STOP: checkpoint not found: {path.name}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        sys.exit(f"STOP: unknown checkpoint format: {path.name} is not a plain state dict of tensors ({type(error).__name__}). Accepted: the released "
                 f"weights and best.pt / last.pt of train_stgcn.py; resume.pt is not accepted")
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        sys.exit(f"STOP: unknown checkpoint format: {path.name} is not a dict of tensors (a resume.pt or a whole model is not accepted; "
                 f"use best.pt or last.pt)")
    model = build_model()                                           # the existing builder: the network with the released weights loaded
    reference = model.state_dict()
    missing, unexpected = sorted(set(reference) - set(state)), sorted(set(state) - set(reference))
    wrong = [k for k in reference if k in state and tuple(state[k].shape) != tuple(reference[k].shape)]
    if missing or unexpected or wrong:
        sys.exit(f"STOP: unknown checkpoint format: {path.name} does not match the network: {len(missing)} keys missing, "
                 f"{len(unexpected)} unexpected, {len(wrong)} with another shape")
    model.load_state_dict(state, strict=True)
    released = sha(path) == RELEASED_SHA256
    kind = (f"plain state dict, {len(state)} tensors, stored as {next(iter(state.values())).dtype}; "
            + ("the released weights (SHA256 as in demo/README.md)" if released else "not the released file: taken as a train_stgcn.py checkpoint"))
    model.to(device=device, dtype=dtype).eval()
    return model, kind


# ---- scoring

def read_index(set_name, max_clips=None):
    index_path, poses = SETS[set_name]
    import csv
    with open(index_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            sys.exit(f"STOP: unexpected columns in {index_path.name}: {reader.fieldnames}")
        rows = list(reader)
    raw = Path(VOCAB).read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOCAB_SHA256:
        sys.exit("STOP: vocab.json is not the required file")
    import json
    position = {g: i for i, g in enumerate(json.loads(raw.decode("utf-8")))}
    if any(position.get(r["gloss"], -1) != int(r["class_index"]) for r in rows):
        sys.exit("STOP: class_index differs from the position of the gloss in vocab.json")
    if max_clips:
        rows = rows[:max_clips]
    return rows, poses


def signer_numbers(signers):
    """Anonymous signer number 0..k-1: the rank of the signer in the sorted list."""
    order = sorted(set(signers), key=lambda s: (len(re.sub(r"\D", "", s)), re.sub(r"\D", "", s), s))
    return np.array([order.index(s) for s in signers])


def score(model, rows, poses, dtype, device):
    """(2, N, classes) float32 logits: [0] default (one pass), [1] mirror V2 = (original + mirrored) / 2."""
    out = []
    for start in range(0, len(rows), BATCH):
        arrays = [np.load(poses / f"{r['clip_id']}.npy") for r in rows[start:start + BATCH]]
        with torch.no_grad():
            passes = []
            for group in (arrays, [mirror(a) for a in arrays]):
                x = torch.stack([preprocess(a) for a in group]).to(device=device, dtype=dtype)
                passes.append(model(x))
            default = passes[0]
            v2 = (passes[0] + passes[1]) / 2
        out.append(torch.stack([default, v2]).float().cpu().numpy())
    return np.concatenate(out, axis=1)


# ---- statistics

def paired(hits_a, hits_b):
    """B minus A: mean difference with the bootstrap interval, and the discordant counts."""
    diff = np.asarray(hits_b, float) - np.asarray(hits_a, float)
    mean, low, high = boot_ci(diff)
    return {"mean": mean, "low": low, "high": high, "b_only": int((diff > 0).sum()), "a_only": int((diff < 0).sum()), "both_or_neither": int((diff == 0).sum())}


SIGNER_BOOT, SIGNER_SEED = 2000, 42


def signer_resamples(n_signers):
    """(2000, n_signers) signer numbers drawn with replacement; always the same draw for the same number of signers (own Generator, seed 42)."""
    return np.random.default_rng(SIGNER_SEED).integers(0, n_signers, (SIGNER_BOOT, n_signers))


def signer_ci(values, signer, n_signers):
    """Pooled mean of a per-clip array and its 95% percentile interval when the SIGNERS are resampled with replacement and all clips of the
    chosen signers are pooled (a signer drawn twice counts twice). Works for hits and for per-clip differences B - A (same resample for both)."""
    values = np.asarray(values, float)
    sums = np.bincount(signer, weights=values, minlength=n_signers)
    sizes = np.bincount(signer, minlength=n_signers).astype(float)
    idx = signer_resamples(n_signers)
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(sums.sum() / sizes.sum()), float(low), float(high)


def signer_means(values, signer, n_signers):
    """Mean of a per-clip array inside each signer."""
    return np.bincount(signer, weights=np.asarray(values, float), minlength=n_signers) / np.bincount(signer, minlength=n_signers)


def signer_section(results, signer, n_signers):
    """The new section: signer-level intervals for each checkpoint (default and mirror V2, top-1 and top-5, pooled) and, with two checkpoints,
    the paired differences with the SAME signer resample, per signer A / B / difference, and 'B better in k of N signers'."""
    S = n_signers
    where = f"{S} signers, {SIGNER_BOOT} resamples, seed {SIGNER_SEED}"
    lines = [f"SIGNER-LEVEL BOOTSTRAP (new section; the signers are resampled with replacement, all clips of the chosen signers are pooled; {where}; 95% percentile interval)",
             f"With only {S} signers this interval is wide and rough: it is reported next to, never instead of, the clip-level intervals above."]
    for tag in results:
        for mode, title in (("default", "default"), ("mirror", "mirror V2")):
            for k, top in ((0, "top-1"), (1, "top-5")):
                mean, low, high = signer_ci(results[tag][mode][k], signer, S)
                lines.append(f"checkpoint {tag} pooled {title} {top}: {pct(mean)} [{pct(low)}, {pct(high)}] (95% bootstrap over {S} signers)")
    if "B" in results:
        lines += ["", f"SIGNER-LEVEL PAIRED DIFFERENCES, B minus A (the same signer resample is used for A and B; {where})"]
        for label, a_mode, b_mode in (("B default minus A default", "default", "default"), ("B mirror V2 minus A mirror V2", "mirror", "mirror"),
                                      ("B default minus A mirror V2", "mirror", "default")):
            lines.append(label)
            for k, top in ((0, "top-1"), (1, "top-5")):
                a, b = np.asarray(results["A"][a_mode][k], float), np.asarray(results["B"][b_mode][k], float)
                mean, low, high = signer_ci(b - a, signer, S)
                per_a, per_b = signer_means(a, signer, S), signer_means(b, signer, S)
                better, equal = int((per_b > per_a).sum()), int((per_b == per_a).sum())
                lines.append(f"  {top}: {100 * mean:+.2f} points [{100 * low:+.2f}, {100 * high:+.2f}] (95% bootstrap over {S} signers); "
                             f"B better in {better} of {S} signers (equal in {equal})")
                for i in range(S):
                    lines.append(f"    signer {i + 1}: A {pct(per_a[i])}, B {pct(per_b[i])}, difference {100 * (per_b[i] - per_a[i]):+.2f} points")
    return lines


def pct(x):
    return f"{100 * x:.2f}%"


def evaluate(logits, truth):
    """top-1 and top-5 hits per clip for both modes: {mode: (top1, top5)}."""
    return {"default": hits(logits[0], truth), "mirror": hits(logits[1], truth)}


def table(name, result, signer, n_signers):
    lines = [f"{name}", f"{'group':<9}{'clips':>6}  {'default top-1':>16}{'default top-5':>16}  {'mirror V2 top-1':>16}{'mirror V2 top-5':>16}"]
    for label, mask in [(f"signer {i + 1}", signer == i) for i in range(n_signers)] + [("pooled", np.ones(len(signer), bool))]:
        n = int(mask.sum())
        cells = []
        for mode in ("default", "mirror"):
            for k in (0, 1):
                c = int(result[mode][k][mask].sum())
                cells.append(f"{c}/{n} {pct(c / n)}")
        lines.append(f"{label:<9}{n:>6}  {cells[0]:>16}{cells[1]:>16}  {cells[2]:>16}{cells[3]:>16}")
    for mode, title in (("default", "default"), ("mirror", "mirror V2")):
        for k, top in ((0, "top-1"), (1, "top-5")):
            mean, low, high = boot_ci(result[mode][k])
            lines.append(f"pooled {title} {top}: {pct(mean)} [{pct(low)}, {pct(high)}] (95% bootstrap over clips, 2000 resamples, seed 42)")
    return lines


def comparison(label, a_hits, b_hits):
    lines = [label]
    for k, top in ((0, "top-1"), (1, "top-5")):
        p = paired(a_hits[k], b_hits[k])
        lines.append(f"  {top}: {100 * p['mean']:+.2f} points [{100 * p['low']:+.2f}, {100 * p['high']:+.2f}]; discordant clips: only B right {p['b_only']}, "
                     f"only A right {p['a_only']}, same {p['both_or_neither']}")
    return lines


# ---- the program

def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path)
    parser.add_argument("--set", choices=["test", "sealed"], default="test", dest="set_name")
    parser.add_argument("--allow-sealed", action="store_true", help="the sealed signers are reserved for confirmation runs")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32",
                        help="float64 reproduces the earlier results exactly; float32 can change a prediction on a near tie")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=DATA / "eval_checkpoint" / "results.txt")
    parser.add_argument("--max-clips", type=int, help="only the first N clips (tests)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.set_name == "sealed":
        if not args.allow_sealed:
            sys.exit("STOP: --set sealed is refused: the sealed signers are reserved for confirmation runs. Pass --allow-sealed only for one.")
        print("WARNING: --allow-sealed: the sealed signers are being used.", file=sys.stderr)
    out = args.out.resolve()
    if not out.is_relative_to(DATA.resolve()):
        sys.exit("STOP: --out must be under data\\ (git-ignored)")
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("STOP: no cuda device")
    dtype, device = getattr(torch, args.dtype), torch.device(args.device)

    rows, poses = read_index(args.set_name, args.max_clips)
    truth = np.array([int(r["class_index"]) for r in rows])
    signer = signer_numbers([r["signer"] for r in rows])
    n_signers = int(signer.max()) + 1
    out.parent.mkdir(parents=True, exist_ok=True)

    names = [("A", args.ckpt)] + ([("B", args.ckpt_b)] if args.ckpt_b else [])
    results, lines = {}, []
    lines += ["CHECKPOINT EVALUATION (numbers only: no clip, gloss or participant name)", "",
              f"set: {args.set_name} signers, {len(rows)} clips, {n_signers} signers; dtype {args.dtype}; device {args.device}; batches of {BATCH}",
              "default = one pass; mirror V2 = (original + mirrored logits) / 2; top-1 and top-5 by softmax rank"]
    for tag, path in names:
        model, kind = load_model(path, dtype, device)
        print(f"checkpoint {tag}: {kind}", file=sys.stderr)
        lines.append(f"checkpoint {tag}: {Path(path).name}, SHA256 {sha(path)}; format: {kind}")
        logits = score(model, rows, poses, dtype, device)
        np.save(out.with_name(f"{out.stem}_{tag}.npy"), logits)
        results[tag] = evaluate(logits, truth)
        del model
    np.save(out.with_name(f"{out.stem}_truth.npy"), np.stack([truth, signer]).astype(np.int64))
    for tag, _ in names:
        lines += ["", *table(f"checkpoint {tag}", results[tag], signer, n_signers)]
    if args.ckpt_b:
        A, B = results["A"], results["B"]
        lines += ["", "PAIRED DIFFERENCES, B minus A (same clips; interval = 95% bootstrap over clips, 2000 resamples, seed 42)"]
        lines += comparison("B default minus A default", A["default"], B["default"])
        lines += comparison("B mirror V2 minus A mirror V2", A["mirror"], B["mirror"])
        lines += comparison("B default minus A mirror V2 (does training with the mirror beat the test-time mirror?)", A["mirror"], B["default"])
    lines += ["", f"per-clip logits: {out.stem}_A.npy" + (f", {out.stem}_B.npy" if args.ckpt_b else "") + f"; labels and anonymous signer numbers: {out.stem}_truth.npy"]
    lines += ["", *signer_section(results, signer, n_signers)]            # new, appended: nothing above it changes
    text = "\n".join(lines)
    print(text)
    out.write_bytes((text + "\n").encode("utf-8"))
    print(f"\nSHA256 {sha(out)}  {out.name}")
    return results


if __name__ == "__main__":
    main()
