"""EXPLORATORY, DEVELOPMENT SIGNERS ONLY: mirror test-time augmentation on the raw landmarks. No decision.
    python demo/mirror_tta.py [--part I/N]
Mirroring is done on the raw (frames, 543, 2) landmarks, then the unchanged dataset_local.preprocess is applied:
  x -> 1 - x for every detected point (a point whose x and y are both exactly 0 is "not detected" in extract_poses and stays 0),
  y unchanged; pose pairs 2<->5, 11<->12, 13<->14 swapped (index 0 stays); hand blocks 33:54 <-> 54:75 swapped keeping each
  block's joint order; face points are not used by the model (not swapped; their x is flipped like all points).
The raw x range is checked first (it is NOT in [0, 1]: the results file prints what was found; the user approved going on).
Scoring: the code path of enrol_features_test_signers.py (live.load_model(), released weights, CPU, float64, batches of 50 in the
order of the saved feature files), once on the original and once on the mirrored landmarks, for every clip of
data/features_test_signers.npz (1,500) and data/features_val_calib.npz (1,000, scored whole so the batches match the saved logits;
P13's 2 clips are then left out of every table). Each batch is saved in data/mirror_tta_progress/ (resumable; --part I/N scores only
every N-th of the 50 batches, then stops; run without --part to aggregate). Exactly three variants:
  V1 mirrored input only; V2 mean of the original and the mirrored logits; V3 per clip, the version (original or mirrored) with the
  higher maximum softmax probability (ties: original).
Compared with the baseline (original input) on the same clips, paired; intervals from enrol_g1.interval (reliability_eval.boot_ci,
95% bootstrap over clips, 2000 resamples, seed 42). Groups: left-lean {P5, P12, P17, P49} and the other six signers.
Writes demo/results_mirror_tta.txt; run twice, the second run checks that the results file has the same hash.
"""
import argparse
import hashlib
import inspect
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_g1 as g1
import handedness_diag as hd
from dataset_local import DATA, preprocess
from live import load_model
from reliability_eval import N_BOOT, SEED as BOOT_SEED, hits, softmax

PROGRESS = DATA / "mirror_tta_progress"
REPORT = DEMO / "results_mirror_tta.txt"
SETS = {"test": (DATA / "features_test_signers.npz", DATA / "test_signers" / "poses"),
        "val": (DATA / "features_val_calib.npz", DATA / "val_calib" / "poses")}
BATCH = 50
POSE_PAIRS = ((2, 5), (11, 12), (13, 14))
LEFT_LEAN = ("P5", "P12", "P17", "P49")
W = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mirror(a):
    """(frames, 543, 2) raw landmarks, mirrored; mirror(mirror(a)) is a again."""
    detected = (a != 0).any(axis=2)
    m = a.copy()
    m[:, :, 0] = np.where(detected, 1.0 - a[:, :, 0], 0.0)           # x -> 1 - x; undetected points stay 0
    for i, j in POSE_PAIRS:
        m[:, [i, j]] = m[:, [j, i]]                                    # pose pairs swapped
    m[:, 33:54], m[:, 54:75] = m[:, 54:75].copy(), m[:, 33:54].copy()  # right hand <-> left hand, joint order kept
    return m


def stamp():
    return hashlib.sha256((inspect.getsource(mirror) + repr(POSE_PAIRS) + sha(DEMO / "dataset_local.py") + "v1").encode()).hexdigest()[:12]


def unit_path(tag, b):
    return PROGRESS / f"{stamp()}_{tag}_{b:02d}.npz"


def start():
    if W:
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    W["model"] = load_model()[0]


def clips_of(tag):
    d = np.load(SETS[tag][0])
    return d["clip_id"].tolist()


def score_batch(tag, b):
    start()
    ids = clips_of(tag)[b * BATCH:(b + 1) * BATCH]
    arrays = [np.load(SETS[tag][1] / f"{c}.npy") for c in ids]
    mirrored = [mirror(a) for a in arrays]
    exact = all(np.array_equal(mirror(m), a) for m, a in zip(mirrored, arrays))
    # the swapped blocks carry the other hand's y exactly, and the pose pair y's are swapped
    swap_ok = all(np.array_equal(m[:, 54:75, 1], a[:, 33:54, 1]) and np.array_equal(m[:, 33:54, 1], a[:, 54:75, 1])
                  and np.array_equal(m[:, 11, 1], a[:, 12, 1]) and np.array_equal(m[:, 2, 1], a[:, 5, 1]) and np.array_equal(m[:, 0, 1], a[:, 0, 1])
                  for m, a in zip(mirrored, arrays))
    present = [(a != 0).any(axis=2) for a in arrays]
    xs = np.concatenate([a[:, :, 0][p] for a, p in zip(arrays, present)])
    out = {}
    for name, group in (("orig", arrays), ("mir", mirrored)):
        x = [preprocess(a) for a in group]
        assert all(tuple(t.shape) == (2, 128, 27) for t in x)
        with torch.no_grad():
            out[name] = W["model"](torch.stack(x)).numpy()
    return dict(orig=out["orig"], mir=out["mir"], exact=np.array(exact), swap_ok=np.array(swap_ok),
                xmin=np.array(xs.min()), xmax=np.array(xs.max()))


def do_unit(tag, b):
    path = unit_path(tag, b)
    if not path.exists():
        r = score_batch(tag, b)
        PROGRESS.mkdir(exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez(temporary, **r)
        temporary.replace(path)
        print(f"scored {tag} batch {b}", file=sys.stderr, flush=True)
    return dict(np.load(path))


def groups_table(title, rows_by, names, base1, base5, v1, v5, y_ok=None):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", help="I/N: score only every N-th batch, starting at I, then stop")
    args = parser.parse_args()
    sizes = {tag: len(clips_of(tag)) for tag in SETS}
    units = [(tag, b) for tag in SETS for b in range((sizes[tag] + BATCH - 1) // BATCH)]
    todo = units
    if args.part:
        i, n = map(int, args.part.split("/"))
        todo = [u for j, u in enumerate(units) if j % n == i]
    loaded = {u: do_unit(*u) for u in todo}
    if args.part:
        print(f"part {args.part}: {len(todo)} batches finished")
        return

    data = {}
    for tag in SETS:
        d = np.load(SETS[tag][0])
        parts = [loaded[(tag, b)] for b in range((sizes[tag] + BATCH - 1) // BATCH)]
        data[tag] = dict(signer=d["signer"], y=d["true_idx"], saved=d["logits"], clip=d["clip_id"],
                         orig=np.concatenate([p["orig"] for p in parts]), mir=np.concatenate([p["mir"] for p in parts]),
                         exact=all(bool(p["exact"]) for p in parts), swap_ok=all(bool(p["swap_ok"]) for p in parts),
                         xmin=min(float(p["xmin"]) for p in parts), xmax=max(float(p["xmax"]) for p in parts))
    # sample recompute: batch 0 of each set re-scored now must equal the cache bitwise
    sample = []
    for tag in SETS:
        again = score_batch(tag, 0)
        sample.append(np.array_equal(again["orig"], data[tag]["orig"][:BATCH]) and np.array_equal(again["mir"], data[tag]["mir"][:BATCH]))

    # clips of the 10 signers (P13 and any signer with < 100 clips excluded)
    expected = {}
    for line in (DATA / "test_signers_index.csv").read_text(encoding="utf-8").splitlines()[1:]:
        s = line.split(",")[1]
        expected[s] = expected.get(s, 0) + 1
    val_line = next(l for l in (DEMO / "results_val_calibration.txt").read_text(encoding="utf-8").splitlines() if l.startswith("clips per signer:"))
    for m in re.finditer(r"(P\d+) (\d+)", val_line):
        expected[m.group(1)] = int(m.group(2))
    keep = {tag: np.array([int((data[tag]["signer"] == s).sum()) >= hd.MIN_CLIPS for s in data[tag]["signer"]]) for tag in SETS}
    cat = lambda key: np.concatenate([data[tag][key][keep[tag]] for tag in SETS])
    signer, y = cat("signer"), cat("y")
    L0, LM = cat("orig"), cat("mir")
    names = sorted(set(signer.tolist()), key=g1.number)
    counts_ok = all(int((signer == s).sum()) == expected[s] for s in names) and all(expected[s] == 300 for s in names if s in data["test"]["signer"])

    def top(logits):
        return hits(logits, y)
    p0, pm = softmax(L0), softmax(LM)
    choose_mirror = pm.max(1) > p0.max(1)
    variants = {"V1 mirrored input only": LM, "V2 mean of original and mirrored logits": (L0 + LM) / 2,
                "V3 more confident version (higher max softmax probability)": np.where(choose_mirror[:, None], LM, L0)}
    b1, b5 = top(L0)
    t1 = int(hits(data["test"]["orig"], data["test"]["y"])[0].sum())
    v_all = int(hits(data["val"]["orig"], data["val"]["y"])[0].sum())
    v_keep = int(hits(data["val"]["orig"][keep["val"]], data["val"]["y"][keep["val"]])[0].sum())
    saved_diff = max(float(np.abs(data[tag]["orig"] - data[tag]["saved"]).max()) for tag in SETS)
    saved_equal = all(np.array_equal(a, b) for tag in SETS for a, b in zip(hits(data[tag]["orig"], data[tag]["y"]), hits(data[tag]["saved"], data[tag]["y"])))
    xmin, xmax = min(data[t]["xmin"] for t in SETS), max(data[t]["xmax"] for t in SETS)
    checks = [
        ("mirroring twice returns the original landmarks exactly (every clip of both sets, array_equal)", all(data[t]["exact"] for t in SETS)),
        ("the mirrored arrays carry the swapped blocks' and pose pairs' y values exactly (hand blocks 33:54 <-> 54:75, 11<->12, 2<->5, index 0 unchanged)", all(data[t]["swap_ok"] for t in SETS)),
        (f"the original-input scores give the same top-1 and top-5 hit as the saved logits, clip by clip, on all 2,500 clips (largest absolute logit difference {saved_diff:.2g}: round-off, not bit-identical); test-signer top-1 {t1}/1500 (required 905/1500); val top-1 {v_all}/1000 "
         f"(required 660/1000), {v_keep}/{int(keep['val'].sum())} on the {int(keep['val'].sum())} val clips left after excluding P13's {int(1000 - keep['val'].sum())}", saved_equal and saved_diff < 1e-9 and t1 == 905 and v_all == 660),
        ("per-signer clip counts as before: " + ", ".join(f"{s} {expected[s]}" for s in names) + " (test signers 300 each; val as in results_val_calibration.txt)", bool(counts_ok) and len(names) == 10),
        ("a fresh scoring of batch 0 of each set (original and mirrored) equals the saved batch bit for bit", all(sample))]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    src = hd.source_lines()
    text_dl = (DEMO / "dataset_local.py").read_text(encoding="utf-8").splitlines()
    src += [f"  dataset_local.py:{i}: {l.strip()}" for i, l in enumerate(text_dl, 1)
            if re.search(r"keypoints = \[|^\s+58, 59|data = np\.concatenate\(\[posedata|data0 = data0\[:, 0:75|MAX_FRAMES - length", l)]
    groups = [(s, [s]) for s in names] + [("left-lean {P5, P12, P17, P49}", list(LEFT_LEAN)), ("other six signers", [s for s in names if s not in LEFT_LEAN]), ("pooled", names)]
    text = ["EXPLORATORY, DEVELOPMENT SIGNERS ONLY; three variants tried, all listed; no decision", "",
            "MIRROR TEST-TIME AUGMENTATION ON THE RAW LANDMARKS, 10 SIGNERS (5 val, 5 test; P13 excluded)", "",
            f"Clips: {len(y)}. Baseline = original input, rescored in this run; its hits equal those of the saved logits clip by clip (test-signer top-1 {t1}/1500; val {v_keep}/{int(keep['val'].sum())} after excluding P13; the full val set gives {v_all}/1000).",
            f"Raw landmark x range over every detected point of the 2,500 clips: min {xmin:.4f}, max {xmax:.4f}. It is NOT inside [0, 1] (points off the frame); the STOP condition was",
            "raised with the user, who said to mirror as specified. Mirroring: x -> 1 - x for every detected point (all-zero points stay 0), y unchanged; the unchanged preprocess then re-centres on",
            "the shoulders, so the constant 1 cancels for detected points.", "", "MAPPING and the source lines it relies on:"] + src + [
            "  raw 543-point layout: pose 0:33, right hand 33:54, left hand 54:75, face 75:543 (extract_poses.py). preprocess concatenates [pose, left hand, right hand] and keeps",
            "  keypoints 0, 2, 5, 11, 12, 13, 14 (pose), 33, 37, 38, 41, 42, 45, 46, 49, 50, 53 (the first block after the pose = raw left hand 54:75: 10 nodes) and 54, 58, ... 74",
            "  (the second block = raw right hand 33:54: 10 nodes) = 27 nodes. Mirroring therefore swaps: pose 2<->5, 11<->12, 13<->14 (0 stays); hand block 33:54 <-> 54:75 (each",
            "  block keeps its joint order); face points are not used and not swapped.", "",
            "Three variants (fixed in advance): V1 mirrored input only; V2 mean of the original and mirrored logits; V3 per clip, the version with the higher maximum softmax probability.",
            f"Differences are variant minus baseline in percentage points, paired on the same clips, 95% bootstrap intervals over clips ({N_BOOT} resamples, seed {BOOT_SEED}).",
            "Groups: left-lean = {P5, P12, P17, P49}; the other six = P15, P21, P26, P35, P39, P48."]
    for vname, logits in variants.items():
        v1, v5 = top(logits)
        text += ["", vname, f"{'group':<30}{'n':>6}{'base top-1':>11}{'var top-1':>11}  {'top-1 difference [95% CI]':<28}{'base top-5':>11}{'var top-5':>11}  top-5 difference [95% CI]"]
        for label, members in groups:
            m = np.isin(signer, members)
            c1, c5 = g1.interval((v1 - b1)[m])[0], g1.interval((v5 - b5)[m])[0]
            text.append(f"{label:<30}{int(m.sum()):>6}{100 * b1[m].mean():>10.2f}%{100 * v1[m].mean():>10.2f}%  {c1:<28}{100 * b5[m].mean():>10.2f}%{100 * v5[m].mean():>10.2f}%  {c5}")
    text += ["", "V3: share of clips for which the mirrored version had the higher maximum softmax probability (so V3 used it)",
             f"{'group':<30}{'n':>6}{'mirrored chosen':>18}"]
    for label, members in groups:
        m = np.isin(signer, members)
        text.append(f"{label:<30}{int(m.sum()):>6}{f'{int(choose_mirror[m].sum())}/{int(m.sum())} {100 * choose_mirror[m].mean():.1f}%':>18}")
    text += [""] + [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256"] + [f"  {sha(SETS[t][0])}  data\\{SETS[t][0].name}" for t in SETS]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("mirror_tta.py", "dataset_local.py", "extract_poses.py", "handedness_diag.py", "enrol_g1.py", "reliability_eval.py", "live.py", "results_val_calibration.txt")]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    if REPORT.exists():
        same = REPORT.read_bytes() == blob
        print(f"{'PASS' if same else 'FAIL'}  second run gives the same results-file hash")
        if not same:
            sys.exit("STOP: the results file differs from the first run's; not overwriting it")
    else:
        REPORT.write_bytes(blob)
        print("first run: results written; run again for the repeat check")
    print("\n".join(text))
    print(f"SHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
