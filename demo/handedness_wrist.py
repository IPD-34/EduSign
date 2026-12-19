"""EXPLORATORY DIAGNOSTIC; no decision. handedness_diag.py's measurement redone with the pose wrists, plus a correlation.
    python demo/handedness_wrist.py
Same 10 signers (5 val, 5 test; P13 excluded), same clips, same fixed rule as handedness_diag.py (left-dominant if left path > 1.25 x
right path; right-dominant if right path > 1.25 x left path; otherwise ambiguous). Each side is measured with a raw pose wrist
(index 15 or 16) over all frames in which that wrist is present (non-zero and finite; frames without pose are skipped, steps are
taken only between consecutive present frames), path length divided by the clip's mean shoulder distance (as handedness_diag.py).
The mapping of 15 and 16 to the left and right labels is decided from the agreement check of handedness_diag.analyse (the
left-labelled hand centroid is closer to which pose wrist), printed with its evidence. Spearman correlation across the 10 signers
between the share of left-dominant clips and the baseline top-1, two-sided permutation p-value (10,000 permutations, seed 42,
p = (count + 1) / (10,000 + 1)), for the wrist shares and for the hand-centroid shares read from results_handedness_diag.txt.
Writes demo/results_handedness_wrist.txt; run twice, the second run checks that the results file has the same hash.
"""
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import handedness_diag as hd
from dataset_local import DATA
from reliability_eval import hits

REPORT = DEMO / "results_handedness_wrist.txt"
EARLIER = DEMO / "results_handedness_diag.txt"
PERMUTATIONS, SEED = 10000, 42


def wrist_path(a, index, scale):
    block = a[:, [index], :]
    here = hd.present(block)
    point = a[:, index, :]
    both = here[1:] & here[:-1]
    steps = np.linalg.norm(point[1:] - point[:-1], axis=1)[both].sum()
    return float(steps) / scale if scale > 0 else float("nan"), int(here.sum())


def ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                              # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    a, b = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    return float(np.corrcoef(a, b)[0, 1])


def permutation_p(x, y):
    rho = spearman(x, y)
    rng = np.random.default_rng(SEED)
    y = np.asarray(y, float)
    count = sum(abs(spearman(x, rng.permutation(y))) >= abs(rho) - 1e-12 for _ in range(PERMUTATIONS))
    return rho, (count + 1) / (PERMUTATIONS + 1), count


def main():
    src = hd.source_lines()
    expected = {}
    for line in (DATA / "test_signers_index.csv").read_text(encoding="utf-8").splitlines()[1:]:
        s = line.split(",")[1]
        expected[s] = expected.get(s, 0) + 1
    val_line = next(l for l in (DEMO / "results_val_calibration.txt").read_text(encoding="utf-8").splitlines() if l.startswith("clips per signer:"))
    for m in re.finditer(r"(P\d+) (\d+)", val_line):
        expected[m.group(1)] = int(m.group(2))

    recs, kind = {}, {}
    for tag, (npz, poses) in hd.SETS.items():
        d = np.load(npz)
        top1, _ = hits(d["logits"], d["true_idx"])
        for i, (c, s) in enumerate(zip(d["clip_id"].tolist(), d["signer"].tolist())):
            if int((d["signer"] == s).sum()) < hd.MIN_CLIPS:
                continue
            a = np.load(poses / f"{c}.npy")
            r = hd.analyse(poses / f"{c}.npy")                  # evidence for the mapping (hand centroid vs pose wrists)
            d15, f15 = wrist_path(a, 15, r["scale"])
            d16, f16 = wrist_path(a, 16, r["scale"])
            r.update(w15=d15, w16=d16, f15=f15, f16=f16, top1=float(top1[i]))
            recs.setdefault(s, []).append(r)
            kind[s] = tag
    names = sorted(recs, key=lambda s: int(s[1:]))
    # mapping: left label -> the pose wrist the left-labelled hand is closer to
    all_r = [r for s in names for r in recs[s]]
    l_same = sum(r["left_wrist_same"] for r in all_r); l_n = sum(r["left_wrist_frames"] for r in all_r)
    r_same = sum(r["right_wrist_same"] for r in all_r); r_n = sum(r["right_wrist_frames"] for r in all_r)
    left_is_15 = l_same / l_n > 0.5
    right_is_16 = r_same / r_n > 0.5
    mapping_ok = left_is_15 and right_is_16
    left_key, right_key = ("w15", "w16") if left_is_15 else ("w16", "w15")
    mapping = [f"left side  = pose wrist {15 if left_is_15 else 16}; right side = pose wrist {16 if left_is_15 else 15}",
               f"evidence (all 10 signers, frames with the hand and both pose wrists present): the left-labelled hand centroid is closer to pose wrist 15 than to 16 "
               f"in {l_same} of {l_n} frames ({100 * l_same / l_n:.1f}%); the right-labelled hand centroid is closer to pose wrist 16 than to 15 in {r_same} of {r_n} frames ({100 * r_same / r_n:.1f}%)",
               "per signer (left hand ~ wrist 15 / right hand ~ wrist 16): " + "; ".join(
                   f"{s} {100 * sum(r['left_wrist_same'] for r in recs[s]) / max(1, sum(r['left_wrist_frames'] for r in recs[s])):.1f}% / "
                   f"{100 * sum(r['right_wrist_same'] for r in recs[s]) / max(1, sum(r['right_wrist_frames'] for r in recs[s])):.1f}%" for s in names)]

    rows, sums_ok, counts_ok = [], True, True
    for s in names:
        rs = recs[s]
        L = np.array([r[left_key] for r in rs]); R = np.array([r[right_key] for r in rs])
        valid = np.isfinite(L) & np.isfinite(R)
        left = valid & (L > hd.RATIO * R); right = valid & (R > hd.RATIO * L); amb = ~(left | right)
        n = len(rs)
        counts_ok &= n == expected[s]
        sums_ok &= abs(100 * (left.sum() + right.sum() + amb.sum()) / n - 100) < 1e-9
        both = valid & (L > 0) & (R > 0)
        frames = sum(r["frames"] for r in rs)
        present = 100 * sum(r["f15" if left_is_15 else "f16"] for r in rs) / frames, 100 * sum(r["f16" if left_is_15 else "f15"] for r in rs) / frames
        rows.append(dict(s=s, kind=kind[s], n=n, left=100 * left.mean(), right=100 * right.mean(), amb=100 * amb.mean(),
                         ratio=float(np.median(L[both] / R[both])) if both.any() else float("nan"), nratio=int(both.sum()),
                         lpres=present[0], rpres=present[1], top1=100 * np.mean([r["top1"] for r in rs])))
    # earlier hand-centroid shares
    earlier = {}
    for line in EARLIER.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(P\d+)\s+(val|test)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            earlier[m.group(1)] = (float(m.group(4)), float(m.group(11)))
    earlier_ok = set(earlier) == set(names) and all(abs(earlier[r["s"]][1] - r["top1"]) < 0.06 for r in rows)
    top1 = [r["top1"] for r in rows]
    wrist_rho, wrist_p, wrist_c = permutation_p([r["left"] for r in rows], top1)
    hand_rho, hand_p, hand_c = permutation_p([earlier[r["s"]][0] for r in rows], top1)

    checks = [
        ("clip counts per signer as before (test signers 300 each; val signers as in results_val_calibration.txt): "
         + ", ".join(f"{s} {expected[s]}" for s in names), counts_ok and all(expected[s] == 300 for s in names if kind[s] == "test") and len(names) == 10 and "P13" not in names),
        ("the shares left + right + ambiguous sum to 100% for every signer", bool(sums_ok)),
        ("the mapping of pose wrists 15 and 16 to the left and right labels is printed with its evidence, and both labels agree with a wrist in more than 50% of frames", bool(mapping_ok)),
        ("the earlier hand-centroid shares and baseline top-1 were read from results_handedness_diag.txt for all 10 signers, and its top-1 equals this run's", bool(earlier_ok))]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    text = ["EXPLORATORY DIAGNOSTIC; no decision", "", "HANDEDNESS PER SIGNER MEASURED WITH THE POSE WRISTS", "",
            "Landmarks are stored raw, (frames, 543, 2). Source lines of the layout (as in handedness_diag.py):"] + src + [
            "Each side is measured with a raw pose wrist (index 15 or 16) over all frames in which that wrist is present (non-zero and finite); steps are taken only between",
            "consecutive present frames; path length divided by the clip's mean shoulder distance (pose 11 to 12). Same 10 signers and same rule as handedness_diag.py:",
            f"left-dominant if left path > {hd.RATIO} x right path; right-dominant if right path > {hd.RATIO} x left path; otherwise ambiguous. Median ratio = left path / right path",
            "over clips with both paths > 0 (count in 'n ratio'). Baseline top-1 = the signer's top-1 on the same clips from the saved logits.", "",
            "MAPPING OF THE POSE WRISTS TO THE LEFT AND RIGHT LABELS"] + mapping + ["",
            f"{'signer':<7}{'set':<6}{'n':>5}{'left-dom':>10}{'right-dom':>11}{'ambiguous':>11}{'median L/R':>12}{'n ratio':>9}{'L wrist fr':>12}{'R wrist fr':>12}{'top-1':>8}"]
    for r in rows:
        text.append(f"{r['s']:<7}{r['kind']:<6}{r['n']:>5}{r['left']:>9.1f}%{r['right']:>10.1f}%{r['amb']:>10.1f}%{r['ratio']:>12.2f}{r['nratio']:>9}{r['lpres']:>11.1f}%{r['rpres']:>11.1f}%{r['top1']:>7.1f}%")
    tot = {k: sum(round(r[k] * r["n"] / 100) for r in rows) for k in ("left", "right", "amb")}
    n_all = sum(r["n"] for r in rows)
    text += ["", f"overall, all {n_all} clips of the 10 signers: left-dominant {100 * tot['left'] / n_all:.2f}% ({tot['left']}), right-dominant {100 * tot['right'] / n_all:.2f}% ({tot['right']}), "
                f"ambiguous {100 * tot['amb'] / n_all:.2f}% ({tot['amb']})",
             "column key: L wrist fr / R wrist fr = share of the signer's frames in which the wrist mapped to that side is present.", "",
             "SPEARMAN CORRELATION ACROSS THE 10 SIGNERS: share of left-dominant clips vs baseline top-1",
             f"two-sided permutation p-value, {PERMUTATIONS} permutations, seed {SEED}, p = (count + 1) / ({PERMUTATIONS} + 1); count = permutations with |rho| at least the observed",
             f"{'measurement':<34}{'Spearman rho':>14}{'p-value':>10}{'count':>8}",
             f"{'pose wrists (this script)':<34}{wrist_rho:>14.4f}{wrist_p:>10.4f}{wrist_c:>8}",
             f"{'hand centroids (results_handedness_diag.txt)':<34}{hand_rho:>14.4f}{hand_p:>10.4f}{hand_c:>8}",
             "per signer share left-dominant, pose wrists vs hand centroids: " + "; ".join(f"{r['s']} {r['left']:.1f}% / {earlier[r['s']][0]:.1f}%" for r in rows), ""]
    text += [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256"] + [f"  {hd.sha(p)}  data\\{p.name}" for p in (hd.SETS['test'][0], hd.SETS['val'][0], DATA / 'test_signers_index.csv')]
    text += [f"  {hd.sha(DEMO / n)}  demo\\{n}" for n in ("handedness_wrist.py", "handedness_diag.py", "results_handedness_diag.txt", "results_val_calibration.txt", "extract_poses.py", "dataset_local.py")]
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
    print(f"SHA256 {hd.sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
