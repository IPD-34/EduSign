"""EXPLORATORY DIAGNOSTIC; no decision. Handedness per signer from the stored landmarks.
    python demo/handedness_diag.py
Landmarks are stored raw, (frames, 543, 2) (extract_poses.extract; data/test_signers/poses/, data/val_calib/poses/). Layout, from
extract_poses.extract_frame (its source lines are printed in the results file): pose 0:33, "right hand" 33:54 from MediaPipe's
right_hand_landmarks, "left hand" 54:75 from left_hand_landmarks; dataset_local.preprocess names pose 11 shoulder_l and 12 shoulder_r.
"Left" and "right" here are these pipeline names (the ones the model sees); the results file also prints how often landmark 11
lies on the right of landmark 12 in the image, as evidence of what they mean on screen.
Hand position = centroid of the hand's 21 landmarks (the stored layout has no named wrist; the centroid needs no assumption).
A hand is present in a frame if its 21 x 2 block is not all zero and has no NaN. Path length = sum of the Euclidean steps between
frames t and t+1 where the hand is present in both (a gap is never bridged), divided by the clip's mean shoulder distance
(pose 11 to 12, frames where both shoulders are present). Rule (fixed): left-dominant if left path > 1.25 x right path;
right-dominant if right path > 1.25 x left path; otherwise two-handed or ambiguous (this includes clips with no hand frames).
Signers: the 10 with at least 100 clips (5 val, 5 test; P13 has 2 clips and is excluded). Baseline top-1 from the saved logits.
Writes demo/results_handedness_diag.txt; run twice, the second run checks that the results file has the same hash.
"""
import hashlib
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
from dataset_local import DATA
from reliability_eval import hits

REPORT = DEMO / "results_handedness_diag.txt"
SETS = {"test": (DATA / "features_test_signers.npz", DATA / "test_signers" / "poses"),
        "val": (DATA / "features_val_calib.npz", DATA / "val_calib" / "poses")}
RATIO, MIN_CLIPS = 1.25, 100
RIGHT, LEFT, SHOULDER_L, SHOULDER_R = slice(33, 54), slice(54, 75), 11, 12
WRIST_L, WRIST_R = 15, 16          # pose landmarks 15 and 16, the wrists on the pose side (shoulders 11 and 12 are named l and r in preprocess)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def present(block):
    return block.any(axis=(1, 2)) & np.isfinite(block).all(axis=(1, 2))


def path_length(centroid, here):
    both = here[1:] & here[:-1]
    return float(np.linalg.norm(centroid[1:] - centroid[:-1], axis=1)[both].sum())


def analyse(path):
    a = np.load(path)
    assert a.ndim == 3 and a.shape[1:] == (543, 2), a.shape
    shoulders = present(a[:, [SHOULDER_L, SHOULDER_R], :]) & present(a[:, [SHOULDER_L], :]) & present(a[:, [SHOULDER_R], :])
    d = np.linalg.norm(a[:, SHOULDER_L] - a[:, SHOULDER_R], axis=1)[shoulders]
    scale = float(d.mean()) if len(d) else 0.0
    out = {"frames": len(a), "scale": scale}
    for tag, block in (("left", LEFT), ("right", RIGHT)):
        here = present(a[:, block, :])
        centroid = a[:, block, :].mean(axis=1)
        out[tag + "_frames"] = int(here.sum())
        out[tag + "_path"] = path_length(centroid, here) / scale if scale > 0 else float("nan")
        own, other = (WRIST_L, WRIST_R) if tag == "left" else (WRIST_R, WRIST_L)
        ok = here & present(a[:, [own], :]) & present(a[:, [other], :])
        d_own = np.linalg.norm(centroid - a[:, own], axis=1)
        d_other = np.linalg.norm(centroid - a[:, other], axis=1)
        out[tag + "_wrist_frames"] = int(ok.sum())
        out[tag + "_wrist_same"] = int((d_own < d_other)[ok].sum())
    out["left_shoulder_right_of_right"] = bool(a[shoulders, SHOULDER_L, 0].mean() > a[shoulders, SHOULDER_R, 0].mean()) if shoulders.any() else None
    return out


def source_lines():
    out = []
    lines = (DEMO / "extract_poses.py").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        if re.search(r"right_hand_landmarks|left_hand_landmarks|^\s*j = (33|54)$|pose 0:33", line):
            out.append(f"  extract_poses.py:{i}: {line.strip()}")
    lines = (DEMO / "dataset_local.py").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        if re.search(r"shoulder_[lr] = data0|rhdata =|lhdata =", line):
            out.append(f"  dataset_local.py:{i}: {line.strip()}")
    return out


def main():
    src = source_lines()
    left_ok = any("left_hand_landmarks.landmark" in l and "frame[i+j]" in l for l in src) and any(l.endswith("j = 54") for l in src)
    right_ok = any("right_hand_landmarks.landmark" in l and "frame[i+j]" in l for l in src) and any(l.endswith("j = 33") for l in src)
    records = {}          # signer -> list of dicts
    expected = {}
    index_test = (DATA / "test_signers_index.csv").read_text(encoding="utf-8").splitlines()[1:]
    for line in index_test:
        s = line.split(",")[1]
        expected[s] = expected.get(s, 0) + 1
    val_line = next(l for l in (DEMO / "results_val_calibration.txt").read_text(encoding="utf-8").splitlines() if l.startswith("clips per signer:"))
    for m in re.finditer(r"(P\d+) (\d+)", val_line):
        expected[m.group(1)] = int(m.group(2))
    base = {}
    kind = {}
    for tag, (npz, poses) in SETS.items():
        d = np.load(npz)
        top1, _ = hits(d["logits"], d["true_idx"])
        for i, (c, s) in enumerate(zip(d["clip_id"].tolist(), d["signer"].tolist())):
            if int((d["signer"] == s).sum()) < MIN_CLIPS:
                continue
            r = analyse(poses / f"{c}.npy")
            r["top1"] = float(top1[i])
            records.setdefault(s, []).append(r)
            kind[s] = tag
    names = sorted(records, key=lambda s: int(s[1:]))
    rows, sums_ok, counts_ok = [], True, True
    total = {"left": 0, "right": 0, "amb": 0, "n": 0}
    for s in names:
        rs = records[s]
        L = np.array([r["left_path"] for r in rs]); R = np.array([r["right_path"] for r in rs])
        valid = np.isfinite(L) & np.isfinite(R)
        left = valid & (L > RATIO * R); right = valid & (R > RATIO * L)
        amb = ~(left | right)
        n = len(rs)
        counts_ok &= n == expected[s]
        sums_ok &= abs(100 * (left.sum() + right.sum() + amb.sum()) / n - 100) < 1e-9
        both = valid & (L > 0) & (R > 0)
        frames = sum(r["frames"] for r in rs)
        rows.append((s, kind[s], n, 100 * left.mean(), 100 * right.mean(), 100 * amb.mean(),
                     float(np.median(L[both] / R[both])) if both.any() else float("nan"), int(both.sum()),
                     100 * sum(r["left_frames"] for r in rs) / frames, 100 * sum(r["right_frames"] for r in rs) / frames,
                     100 * np.mean([r["top1"] for r in rs]),
                     100 * np.mean([bool(r["left_shoulder_right_of_right"]) for r in rs if r["left_shoulder_right_of_right"] is not None]),
                     100 * sum(r["left_wrist_same"] for r in rs) / max(1, sum(r["left_wrist_frames"] for r in rs)),
                     100 * sum(r["right_wrist_same"] for r in rs) / max(1, sum(r["right_wrist_frames"] for r in rs))))
        total["left"] += int(left.sum()); total["right"] += int(right.sum()); total["amb"] += int(amb.sum()); total["n"] += n
    checks = [
        ("clip counts per signer match the index files (test signers: test_signers_index.csv; val signers: results_val_calibration.txt): "
         + ", ".join(f"{s} {expected[s]}" for s in names) + "; test signers 300 each", counts_ok and all(expected[s] == 300 for s in names if kind[s] == "test")),
        ("the shares left + right + ambiguous sum to 100% for every signer", bool(sums_ok)),
        ("the left and right assignment is printed with its source lines (left = 54:75 from left_hand_landmarks, right = 33:54 from right_hand_landmarks)", left_ok and right_ok),
        ("10 signers; P13 not included", len(names) == 10 and "P13" not in names)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")
    text = ["EXPLORATORY DIAGNOSTIC; no decision", "", "HANDEDNESS PER SIGNER FROM THE STORED LANDMARKS", "",
            "Landmarks are stored raw, (frames, 543, 2). Layout, from the source lines of the extraction and of preprocess:"] + src + [
            "  So 'left hand' = indices 54:75 (MediaPipe left_hand_landmarks) and 'right hand' = 33:54 (right_hand_landmarks); pose 11 is called",
            "  shoulder_l and pose 12 shoulder_r. These are the pipeline's names; the source does not say which anatomical side they are (see the",
            "  last column: share of clips where landmark 11 lies on the right of landmark 12 in the image).", "",
            "Hand position = centroid of the hand's 21 landmarks. Hand present in a frame = its block is not all zero and has no NaN. Path length = sum of",
            "steps between consecutive frames where the hand is present in both (gaps are not bridged), divided by the clip's mean shoulder distance.",
            f"Rule (fixed in advance): left-dominant if left path > {RATIO} x right path; right-dominant if right path > {RATIO} x left path; otherwise",
            "two-handed or ambiguous (including clips with no hand frames). Median ratio = left path / right path over clips with both paths > 0",
            "(count in the column 'n ratio'). Baseline top-1 = the signer's top-1 on the same clips from the saved logits. No pass/fail.", "",
            f"{'signer':<7}{'set':<6}{'n':>5}{'left-dom':>10}{'right-dom':>11}{'ambiguous':>11}{'median L/R':>12}{'n ratio':>9}"
            f"{'L frames':>10}{'R frames':>10}{'top-1':>8}{'lm11 right':>12}{'L~w15':>8}{'R~w16':>8}"]
    for r in rows:
        text.append(f"{r[0]:<7}{r[1]:<6}{r[2]:>5}{r[3]:>9.1f}%{r[4]:>10.1f}%{r[5]:>10.1f}%{r[6]:>12.2f}{r[7]:>9}{r[8]:>9.1f}%{r[9]:>9.1f}%{r[10]:>7.1f}%{r[11]:>11.1f}%{r[12]:>7.1f}%{r[13]:>7.1f}%")
    text += ["", f"overall, all {total['n']} clips of the 10 signers: left-dominant {100 * total['left'] / total['n']:.2f}% ({total['left']}), "
                 f"right-dominant {100 * total['right'] / total['n']:.2f}% ({total['right']}), ambiguous {100 * total['amb'] / total['n']:.2f}% ({total['amb']})"]
    text += ["", "column key: left-dom / right-dom / ambiguous = share of the signer's clips; L frames / R frames = share of the signer's frames in which that hand is present;",
             "top-1 = baseline top-1 on these clips; lm11 right = share of clips whose pose landmark 11 has a larger image x than landmark 12.",
             "L~w15 = share of frames (left hand present, pose wrists 15 and 16 present) in which the left-labelled hand centroid is closer to pose landmark 15 than to 16;",
             "R~w16 = the same for the right-labelled hand and pose landmark 16. Near 100% means the hand labels and the pose labels name the same side.", ""]
    text += [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256"] + [f"  {sha(p)}  data\\{p.name}" for p in (SETS['test'][0], SETS['val'][0], DATA / 'test_signers_index.csv')]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("handedness_diag.py", "results_val_calibration.txt", "extract_poses.py", "dataset_local.py")]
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
