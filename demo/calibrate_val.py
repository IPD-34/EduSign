"""Refit the calibration on the 1,000 validation-signer clips of data/val_calib/.
    python demo/calibrate_val.py
Method: calibrate.py's (temperature minimising the cross-entropy of softmax(logits / T); min_coverage
and conf_threshold by its rules), applied to the val clips. The 300 test clips (features_eval300.npz)
are only scored with the result. Writes data/calibration_val.json and demo/results_val_calibration.txt;
demo/calibration.json is only read. Run twice: the second run checks that the JSON hash is the same.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from dataset_local import DATA, preprocess
from live import load_model
from reliability_eval import ece, hits, softmax

ROOT = DATA / "val_calib"
SAMPLE, POSES, VIDEOS = ROOT / "sample.csv", ROOT / "poses", ROOT / "videos"
OLD = DEMO / "calibration.json"
OUT = DATA / "calibration_val.json"
REPORT = DEMO / "results_val_calibration.txt"
FEATURES = DATA / "features_eval300.npz"
N, SIGNERS, BATCH = 1000, 6, 50


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_of_folder(folder, paths):
    """One hash over the (name, content hash) pairs, so that no clip name is written out."""
    lines = "".join(f"{p.name} {sha(p)}\n" for p in sorted(paths))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def coverage_of(poses):
    return poses[:, 33:75].any(axis=(1, 2)).mean()


def fit(logits, y, coverage):
    """calibrate.py's three values, its code."""
    def nll(log_t):
        z = logits / math.exp(log_t)
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())
    best = minimize_scalar(nll, bounds=(-3, 5), method="bounded")
    temperature = math.exp(best.x)
    correct = logits.argmax(1) == y
    edges = np.quantile(coverage, [0, .25, .5, .75, 1])
    group = np.digitize(coverage, edges[1:-1], right=True)
    best_group = max((correct[group == g].mean(), g) for g in range(4))[1]
    min_coverage = math.floor(coverage[group == best_group].min() * 1000) / 1000
    conf = softmax(logits / temperature).max(1)
    threshold = float(np.sort(conf)[int(0.3 * len(conf))])
    return {"temperature": temperature, "min_coverage": min_coverage, "conf_threshold": threshold}


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")
    return [f"PASS  {name}" for name, _ in checks]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = {name: read_csv(DATA / "csv" / f"{name}.csv") for name in ("train", "val", "test")}
    people = {name: {r["Participant ID"] for r in rows} for name, rows in splits.items()}
    val = {r["Video file"]: r for r in splits["val"]}
    sample = read_csv(SAMPLE)
    signer = np.array([r["Participant ID"] for r in sample])
    names = sorted(set(signer), key=lambda s: int(s[1:]))
    ids = [Path(r["Video file"]).stem for r in sample]
    test = np.load(FEATURES)
    test_videos = {r["Video file"] for r in read_csv(DATA / "test_sample.csv")}
    test_ids = set(test["clip_id"].tolist()) | {Path(v).stem for v in test_videos}
    paths = [POSES / f"{i}.npy" for i in ids]
    missing = sum(not p.exists() for p in paths)
    if missing:
        sys.exit(f"STOP: {missing} landmark files missing; run extract_val_calib.py")
    lines = check([
        (f"N = {N}", len(sample) == N),
        (f"exactly {SIGNERS} signers, all in the val split, none in train or test",
         len(names) == SIGNERS and set(names) <= people["val"] and not set(names) & (people["train"] | people["test"])
         and all(val.get(r["Video file"], {}).get("Participant ID") == r["Participant ID"] for r in sample)),
        ("0 overlap with the 300 test clips", not set(ids) & test_ids),
        ("no duplicate clip IDs", len(set(ids)) == len(ids))])

    model, glosses = load_model()
    index = {g: i for i, g in enumerate(glosses)}
    y = np.array([index[val[r["Video file"]]["Gloss"].strip()] for r in sample])
    coverage, logits, shapes_ok = [], [], True
    for start in range(0, len(paths), BATCH):
        poses = [np.load(p) for p in paths[start:start + BATCH]]
        coverage += [coverage_of(a) for a in poses]
        x = [preprocess(a) for a in poses]
        shapes_ok &= all(tuple(t.shape) == (2, 128, 27) for t in x)
        with torch.no_grad():
            logits.append(model(torch.stack(x)).numpy())
        print(f"scored {min(start + BATCH, len(paths))}/{len(paths)}", file=sys.stderr, flush=True)
    logits, coverage = np.concatenate(logits), np.array(coverage)

    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = fit(logits, y, coverage)
    test_logits, test_y = test["logits"], test["true_idx"]
    test_coverage = np.array([coverage_of(np.load(DATA / "poses" / f"{c}.npy")) for c in test["clip_id"]])
    again = fit(test_logits, test_y, test_coverage)
    before, after = softmax(test_logits), softmax(test_logits / new["temperature"])
    test1, test5 = hits(test_logits, test_y)
    changed1 = (test_logits / new["temperature"]).argmax(1) == test_y
    lines += check([
        ("x shape is (2, 128, 27) for every clip", shapes_ok),
        ("the fit reproduces calibration.json on the 300 test clips (same method)",
         all(abs(again[k] - old[k]) < 1e-6 for k in old)),
        (f"top-1 on the 300 test clips unchanged by T: {int(test1.sum())} at T=1, {int(changed1.sum())} at the new T",
         int(test1.sum()) == int(changed1.sum()) == 183),
        ("fitted T between 0.5 and 5", 0.5 <= new["temperature"] <= 5),
        ("fields equal calibration.json's", list(new) == list(old))])

    blob = (json.dumps(new, indent=2) + "\n").encode("utf-8")
    if OUT.exists():
        lines += check([("running twice gives the same JSON hash",
                         hashlib.sha256(blob).hexdigest() == sha(OUT))])
        second_run = True
    else:
        print("first run: run calibrate_val.py again for the repeat check")
        second_run = False
    OUT.write_bytes(blob)

    top1, top5 = hits(logits, y)
    p_raw, p_new = softmax(logits), softmax(logits / new["temperature"])
    p_old = softmax(logits / old["temperature"])
    test_p_old = softmax(test_logits / old["temperature"])
    report = ["CALIBRATION REFIT ON VALIDATION SIGNERS", "",
              "clips per signer: " + ", ".join(f"{s} {int((signer == s).sum())}" for s in names),
              f"N = {len(y)}",
              f"val top-1 {int(top1.sum())}/{len(y)} = {100 * top1.mean():.2f}%, "
              f"top-5 {int(top5.sum())}/{len(y)} = {100 * top5.mean():.2f}%", "",
              f"{'':<16}{'old (calibration.json)':<26}new (calibration_val.json)"]
    report += [f"{key:<16}{old[key]!r:<26}{new[key]!r}" for key in new]
    report += ["", "ECE, 15 bins          before (T=1)   after (val-fitted T)   at the old T",
               f"val clips (fit set)   {ece(p_raw.max(1), top1):<15.4f}{ece(p_new.max(1), top1):<23.4f}"
               f"{ece(p_old.max(1), top1):.4f}",
               f"300 test clips        {ece(before.max(1), test1):<15.4f}{ece(after.max(1), test1):<23.4f}"
               f"{ece(test_p_old.max(1), test1):.4f}",
               "The 300-clip row with the val-fitted T is the out-of-sample number. The old T was fitted on those",
               "300 clips, so its figure there is in-sample.", ""] + lines
    print("\n".join(report))
    if not second_run:
        return
    report += ["", "SHA256",
               f"  {sha(OUT)}  data\\calibration_val.json",
               f"  {sha(SAMPLE)}  data\\val_calib\\sample.csv",
               f"  {sha_of_folder(POSES, paths)}  data\\val_calib\\poses (all {len(paths)} files, combined)",
               f"  {sha_of_folder(VIDEOS, [VIDEOS / r['Video file'] for r in sample])}  "
               f"data\\val_calib\\videos (all {len(sample)} files, combined)"]
    report += [f"  {sha(DEMO / name)}  demo\\{name}" for name in ("extract_val_calib.py", "calibrate_val.py")]
    REPORT.write_bytes(("\n".join(report) + "\n").encode("utf-8"))
    print(f"\nSHA256 {sha(OUT)}  {OUT}")
    print(f"SHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
