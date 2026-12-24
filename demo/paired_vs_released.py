"""Retrained models (A baseline, B mirror-trained; seeds 0 and 1) against the released weights, on the test signers, from the SAVED logits. Numbers only.

    .venv_train\\Scripts\\python.exe demo\\paired_vs_released.py

No model is loaded. Read: data/eval_checkpoint (seed 0) and data/eval_checkpoint_seed1 (seed 1): baseline_vs_mirror_{A,B,truth}.npy and
released_float32_{A,truth}.npy, written by eval_checkpoint.py ((2, N, classes): [0] default, [1] mirror V2; truth (2, N): class, anonymous signer
number), plus the two .txt files for the self-check. Every statistic is eval_checkpoint.py's own function: hits, paired (clip bootstrap),
signer_ci and signer_means (signer-level bootstrap), 2000 resamples, seed 42. The .npy files hold no clip id: that the clips are in the same order
is checked through the identical (class, signer) arrays only.
Self-check, before anything is written: B minus A (clip level and signer level) recomputed here must appear character for character in
baseline_vs_mirror.txt, and the released weights' table in released_float32.txt. If not: REPRODUCES: no, STOP, nothing written.
Output: data/eval_checkpoint/paired_vs_released.txt (aggregate numbers, anonymous signer numbers).
"""
import hashlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np

import eval_checkpoint as ec

DIRS = {0: ec.DATA / "eval_checkpoint", 1: ec.DATA / "eval_checkpoint_seed1"}
OUT = ec.DATA / "eval_checkpoint" / "paired_vs_released.txt"
MODELS = (("A", "A (baseline)"), ("B", "B (mirror-trained)"))
MODES = (("default", "default"), ("mirror", "mirror V2"))


def load_seed(folder):
    """{"A", "B", "released": {mode: (top-1 hits, top-5 hits)}}, signer numbers, number of signers, the truth array. STOPs on any mismatch."""
    folder = Path(folder)
    truth = np.load(folder / "released_float32_truth.npy", allow_pickle=False)
    if not np.array_equal(np.load(folder / "baseline_vs_mirror_truth.npy", allow_pickle=False), truth):
        sys.exit("STOP: the truth arrays of the released and the retrained files differ (other clips or another order)")
    logits = {"released": np.load(folder / "released_float32_A.npy", allow_pickle=False),
              "A": np.load(folder / "baseline_vs_mirror_A.npy", allow_pickle=False),
              "B": np.load(folder / "baseline_vs_mirror_B.npy", allow_pickle=False)}
    shape = logits["released"].shape
    if len(shape) != 3 or shape[0] != 2 or shape[1] != truth.shape[1] or any(v.shape != shape for v in logits.values()):
        sys.exit("STOP: the logit files are not all (2, clips, classes) with one row per clip of the truth array")
    if not all(np.isfinite(v).all() for v in logits.values()):
        sys.exit("STOP: a logit file holds non-finite values")
    signer = truth[1]
    return {k: ec.evaluate(v, truth[0]) for k, v in logits.items()}, signer, int(signer.max()) + 1, truth


def reproduces(folder, results, signer, n_signers):
    """True when this code gives exactly the text eval_checkpoint.py saved: B minus A (clip and signer level) and the released weights' table."""
    saved = (Path(folder) / "baseline_vs_mirror.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    A, B = results["A"], results["B"]
    clip = []
    clip += ec.comparison("B default minus A default", A["default"], B["default"])
    clip += ec.comparison("B mirror V2 minus A mirror V2", A["mirror"], B["mirror"])
    clip += ec.comparison("B default minus A mirror V2 (does training with the mirror beat the test-time mirror?)", A["mirror"], B["default"])
    signers = ec.signer_section({"A": A, "B": B}, signer, n_signers)
    released = (Path(folder) / "released_float32.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    table = ec.table("checkpoint A", results["released"], signer, n_signers)
    return all("\n".join(block) + "\n" in text for block, text in ((clip, saved), (signers, saved), (table, released)))


def difference(label, reference, model, signer, n_signers, names=("model", "released")):
    """model minus reference on the same clips: clip and signer bootstrap, discordant counts, per signer. `reference`, `model`: (top-1, top-5) hits."""
    new, old = names
    lines = [label]
    for k, top in ((0, "top-1"), (1, "top-5")):
        a, b = np.asarray(reference[k], float), np.asarray(model[k], float)
        p = ec.paired(a, b)
        mean, low, high = ec.signer_ci(b - a, signer, n_signers)
        per_a, per_b = ec.signer_means(a, signer, n_signers), ec.signer_means(b, signer, n_signers)
        better, equal = int((per_b > per_a).sum()), int((per_b == per_a).sum())
        lines.append(f"  {top}: {old} {int(a.sum())}/{len(a)} {ec.pct(a.mean())}, {new} {int(b.sum())}/{len(b)} {ec.pct(b.mean())}")
        lines.append(f"    clip bootstrap:   {100 * p['mean']:+.2f} points [{100 * p['low']:+.2f}, {100 * p['high']:+.2f}]; discordant clips: "
                     f"only {new} right {p['b_only']}, only {old} right {p['a_only']}, same {p['both_or_neither']}")
        lines.append(f"    signer bootstrap: {100 * mean:+.2f} points [{100 * low:+.2f}, {100 * high:+.2f}] ({n_signers} signers); "
                     f"{new} better in {better} of {n_signers} signers (equal in {equal})")
        for i in range(n_signers):
            lines.append(f"      signer {i + 1}: {old} {ec.pct(per_a[i])}, {new} {ec.pct(per_b[i])}, difference {100 * (per_b[i] - per_a[i]):+.2f} points")
    return lines


def run(dirs, out, say=print):
    loaded = {seed: load_seed(folder) for seed, folder in dirs.items()}
    first = next(iter(loaded.values()))[3]
    if not all(np.array_equal(v[3], first) for v in loaded.values()):
        sys.exit("STOP: the seeds were not evaluated on the same clips in the same order")
    checks = []
    for seed, (results, signer, n_signers, _) in loaded.items():
        ok = reproduces(dirs[seed], results, signer, n_signers)
        checks.append(f"seed {seed} REPRODUCES: {'yes' if ok else 'no'}")
        say(checks[-1])
        if not ok:
            sys.exit(f"STOP: seed {seed} does not reproduce the saved numbers; nothing was written")
    n_clips, n_signers = first.shape[1], int(first[1].max()) + 1
    lines = ["PAIRED DIFFERENCES AGAINST THE RELEASED WEIGHTS (numbers only: no clip, gloss or participant name)", "",
             f"set: test signers, {n_clips} clips, {n_signers} signers (anonymous numbers); saved float32 logits",
             f"difference = model minus released, same mode, same clips; intervals: 95% percentile, {ec.SIGNER_BOOT} resamples, seed {ec.SIGNER_SEED}, "
             "over clips and, separately, over signers (functions of eval_checkpoint.py)",
             f"with only {n_signers} signers the signer-level interval is wide and rough", "",
             "SELF-CHECK (B minus A and the released table, recomputed, equal the saved text)", *checks]
    for seed, (results, signer, n, _) in loaded.items():
        lines += ["", f"SEED {seed}"]
        for key, name in MODELS:
            for mode, title in MODES:
                lines += ["", *difference(f"{name} {title} minus released {title}", results["released"][mode], results[key][mode], signer, n)]
        lines += ["", *difference("released mirror V2 minus released default", results["released"]["default"], results["released"]["mirror"],
                                  signer, n, names=("mirror V2", "default"))]
    out = Path(out)
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return out


def main():
    out = run(DIRS, OUT)
    say = out.read_text(encoding="utf-8")
    print(say)
    for path in (Path(__file__).resolve(), out):
        print(f"SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")


if __name__ == "__main__":
    main()
