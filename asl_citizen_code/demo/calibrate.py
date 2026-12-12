"""Fit demo/calibration.json on the 300 test clips (in-sample: the same clips are used to score it).

temperature     T minimising the cross-entropy of softmax(logits / T) on all 300 clips.
min_coverage    hand coverage = share of frames with at least one hand detected. Clips are split into
                4 equal-count groups by coverage; the lower boundary (lowest coverage in the group)
                of the group with the best top-1 accuracy (ties: the higher-coverage group).
conf_threshold  calibrated max probability at which 70% of clips are kept (selective top-1 coverage 70%).
"""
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

from dataset_local import LocalASLCitizen
from live import load_model

OUT = DEMO / "calibration.json"


def main():
    ds = LocalASLCitizen()
    missing = [p.name for p in ds.pose_paths if not p.exists()]
    if len(ds) != 300 or missing:
        sys.exit(f"STOP: expected 300 poses, got {len(ds)} clips and {len(missing)} missing")
    model, _ = load_model()
    with torch.no_grad():
        logits = model(torch.stack([ds[i][0] for i in range(len(ds))])).numpy()
    y = np.array(ds.labels)
    correct = logits.argmax(1) == y
    coverage = np.array([np.load(p)[:, 33:75].any(axis=(1, 2)).mean() for p in ds.pose_paths])
    print(f"clips {len(y)}, top-1 {correct.mean():.4f} ({correct.sum()}/{len(y)})")

    def nll(log_t):
        z = logits / math.exp(log_t)
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())

    best = minimize_scalar(nll, bounds=(-3, 5), method="bounded")
    temperature = math.exp(best.x)
    print(f"temperature T = {temperature:.4f}   cross-entropy {nll(0.0):.4f} (T=1) -> {best.fun:.4f}")

    edges = np.quantile(coverage, [0, .25, .5, .75, 1])
    group = np.digitize(coverage, edges[1:-1], right=True)
    print("hand coverage groups (equal-count quartiles):")
    scores = []
    for g in range(4):
        m = group == g
        scores.append((correct[m].mean(), g))
        print(f"  group {g + 1}: coverage {coverage[m].min():.3f}-{coverage[m].max():.3f}, "
              f"{m.sum()} clips, top-1 {correct[m].mean():.1%}")
    best_group = max(scores)[1]
    min_coverage = math.floor(coverage[group == best_group].min() * 1000) / 1000
    print(f"best group: {best_group + 1} -> min_coverage = {min_coverage}")

    z = logits / temperature
    z = z - z.max(1, keepdims=True)
    conf = (np.exp(z) / np.exp(z).sum(1, keepdims=True)).max(1)
    threshold = float(np.sort(conf)[int(0.3 * len(conf))])
    kept = conf >= threshold
    print(f"conf_threshold = {threshold:.4f}: keeps {kept.sum()}/{len(conf)} = {kept.mean():.1%} of clips, "
          f"top-1 on the kept clips {correct[kept].mean():.1%}")

    OUT.write_text(json.dumps({"temperature": temperature, "min_coverage": min_coverage,
                               "conf_threshold": threshold}, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
