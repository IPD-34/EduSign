"""Reliability analysis on the same 300 test clips, weights and preprocessing as results_eval300.txt.

Writes demo/results_reliability.txt, demo/risk_coverage.png, demo/verified_dictionary.json.
Does not touch calibration.json or any existing file.
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize_scalar

from dataset_local import DATA, LocalASLCitizen, preprocess
from g4_summary import wilson
from live import load_model

SEED, N_BOOT, N_BINS = 42, 2000, 15
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def boot_ci(values):
    """Mean and 95% bootstrap interval over clips (2000 resamples, seed 42)."""
    values = np.asarray(values, float)
    idx = np.random.default_rng(SEED).integers(0, len(values), (N_BOOT, len(values)))
    low, high = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return values.mean(), low, high


def pct(triple):
    return f"{100 * triple[0]:.2f}% [{100 * triple[1]:.2f}, {100 * triple[2]:.2f}]"


def logits_of(model, arrays):
    with torch.no_grad():
        return model(torch.stack([preprocess(a) for a in arrays])).numpy()


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def hits(logits, y):
    """top-1 and top-5 hit per clip, ranked by softmax probability as in evaluate.py."""
    order = torch.argsort(torch.softmax(torch.from_numpy(logits), dim=1), dim=1, descending=True).numpy()
    return (order[:, 0] == y).astype(float), np.array([y[i] in order[i, :5] for i in range(len(y))], float)


def nll(logits, y, T=1.0):
    p = softmax(logits / T)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def ece(conf, correct):
    edges = np.linspace(0, 1, N_BINS + 1)
    bins = np.minimum(np.digitize(conf, edges[1:-1], right=True), N_BINS - 1)
    total = 0.0
    for b in range(N_BINS):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def fit_temperature(logits, y):
    return math.exp(minimize_scalar(lambda t: nll(logits, y, math.exp(t)), bounds=(-3, 5), method="bounded").x)


def fill_hand_gaps(poses, max_gap=15):
    """Condition B: all-zero hand frames strictly between two detected frames, at most max_gap long,
    are linearly interpolated (each hand on its own). Returns the new array and frames filled."""
    out, filled = poses.copy(), 0
    for a, b in ((33, 54), (54, 75)):
        seen = np.flatnonzero(out[:, a:b].any(axis=(1, 2)))
        for i, j in zip(seen[:-1], seen[1:]):
            if 1 <= j - i - 1 <= max_gap:
                for t in range(i + 1, j):
                    w = (t - i) / (j - i)
                    out[t, a:b] = (1 - w) * out[i, a:b] + w * out[j, a:b]
                filled += j - i - 1
    return out, filled


def main():
    ds = LocalASLCitizen()
    missing = [p.name for p in ds.pose_paths if not p.exists()]
    if len(ds) != 300 or missing:
        sys.exit(f"STOP: expected 300 poses, got {len(ds)} clips, {len(missing)} missing")
    model, _ = load_model()
    poses = [np.load(p) for p in ds.pose_paths]
    y = np.array(ds.labels)
    signers = np.array([info[0] for info in ds.video_info])
    logits = logits_of(model, poses)
    top1, top5 = hits(logits, y)
    say(f"clips {len(y)} (data\\poses, the same sample as results_eval300.txt), signers {len(set(signers))}")
    say(f"baseline: top-1 {int(top1.sum())}/300 = {100 * top1.mean():.2f}%, top-5 {int(top5.sum())}/300 = {100 * top5.mean():.2f}%")

    # (1) hand coverage quartiles
    say("\n(1) BY HAND COVERAGE (share of frames with at least one non-zero hand), equal-count quartiles")
    coverage = np.array([a[:, 33:75].any(axis=(1, 2)).mean() for a in poses])
    edges = np.quantile(coverage, [0, .25, .5, .75, 1])
    group = np.digitize(coverage, edges[1:-1], right=True)
    say(f"coverage over all clips: min {coverage.min():.3f}, median {np.median(coverage):.3f}, max {coverage.max():.3f}")
    say("95% bootstrap intervals over clips (2000 resamples, seed 42) in brackets")
    for g in range(4):
        m = group == g
        say(f"  Q{g + 1}: coverage {coverage[m].min():.3f}-{coverage[m].max():.3f}, {m.sum()} clips, "
            f"top-1 {pct(boot_ci(top1[m]))}, top-5 {pct(boot_ci(top5[m]))}")

    # (2) condition B
    say("\n(2) CONDITION B: interpolate all-zero hand frames between detected frames (gap <= 15), before normalisation")
    filled = [fill_hand_gaps(a) for a in poses]
    b_logits = logits_of(model, [f[0] for f in filled])
    b1, b5 = hits(b_logits, y)
    changed = sum(f[1] > 0 for f in filled)
    say(f"frames filled: {sum(f[1] for f in filled)} in {changed} of 300 clips")
    for name, base, new in (("top-1", top1, b1), ("top-5", top5, b5)):
        diff = boot_ci(new - base)
        say(f"  {name}: baseline {pct(boot_ci(base))} | B {pct(boot_ci(new))} | "
            f"difference B - baseline {100 * diff[0]:+.2f} points [{100 * diff[1]:+.2f}, {100 * diff[2]:+.2f}] "
            f"(clips gained {int(((new == 1) & (base == 0)).sum())}, lost {int(((new == 0) & (base == 1)).sum())})")

    # (3) temperature scaling cross-fitted by signer
    say("\n(3) TEMPERATURE SCALING, cross-fitted by signer (fit T on one group of signers, evaluate on the other, swap, pool)")
    names = sorted(set(signers))
    order = [names[i] for i in np.random.default_rng(SEED).permutation(len(names))]
    order.sort(key=lambda s: -(signers == s).sum())
    groups, sizes = ([], []), [0, 0]
    for s in order:
        k = int(sizes[1] < sizes[0])
        groups[k].append(s)
        sizes[k] += int((signers == s).sum())
    say(f"signer groups: A {sorted(groups[0])} ({sizes[0]} clips), B {sorted(groups[1])} ({sizes[1]} clips)")
    calibrated = np.zeros_like(logits)
    for fit, test in ((0, 1), (1, 0)):
        f, t = np.isin(signers, groups[fit]), np.isin(signers, groups[test])
        T = fit_temperature(logits[f], y[f])
        calibrated[t] = logits[t] / T
        say(f"  fit on group {'AB'[fit]} (NLL minimised): T = {T:.4f}; evaluated on group {'AB'[test]}")
    p_raw, p_cal = softmax(logits), softmax(calibrated)
    for name, p, nl in (("before (T=1)", p_raw, nll(logits, y)), ("after (cross-fitted)", p_cal, nll(calibrated, y))):
        say(f"  {name}: ECE ({N_BINS} bins) {ece(p.max(1), top1):.4f}, NLL {nl:.4f}")

    # (4) selective prediction
    say("\n(4) SELECTIVE PREDICTION on the cross-fitted calibrated max probability")
    conf, conf_raw = p_cal.max(1), p_raw.max(1)
    rank, rank_raw = np.argsort(-conf, kind="stable"), np.argsort(-conf_raw, kind="stable")
    say(f"{'coverage':>9} {'clips kept':>10} {'top-1':>8} {'top-5':>8}   (ranked by uncalibrated max prob: top-1, top-5)")
    for c in (0.5, 0.7, 0.9, 1.0):
        n = math.ceil(c * len(y))
        k, kr = rank[:n], rank_raw[:n]
        say(f"{c:>9.0%} {n:>10} {top1[k].mean():>8.2%} {top5[k].mean():>8.2%}   ({top1[kr].mean():.2%}, {top5[kr].mean():.2%})")
    n = np.arange(1, len(y) + 1)
    plt.figure(figsize=(6, 4.5))
    plt.plot(n / len(y), 1 - np.cumsum(top1[rank]) / n, label="top-1 risk, cross-fitted calibrated")
    plt.plot(n / len(y), 1 - np.cumsum(top5[rank]) / n, label="top-5 risk, cross-fitted calibrated")
    plt.plot(n / len(y), 1 - np.cumsum(top1[rank_raw]) / n, "--", label="top-1 risk, uncalibrated")
    plt.xlabel("coverage (share of clips answered)")
    plt.ylabel("risk (1 - accuracy)")
    plt.title("Risk-coverage, 300 test clips")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(DEMO / "risk_coverage.png", dpi=130)
    say(f"saved {DEMO / 'risk_coverage.png'}")

    # (5) verified dictionary
    say("\n(5) VERIFIED FLAG from data\\round_trip_results.csv")
    with open(DATA / "round_trip_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    say(f"columns: {list(rows[0])}; rows {len(rows)}")
    verified = [r for r in rows if r["top5_hit"] == "1"]
    say("verified = the true word is in the recogniser's top-5 for that word's clip. Precision of the flag is taken "
        "as: of the flagged clips, the share whose top-1 is also correct (my reading of 'precision').")
    for title, keep in (("held-out (val+test)", {"val", "test"}), ("test only", {"test"}), ("train (seen in training)", {"train"})):
        group = [r for r in rows if r["split"] in keep]
        flagged = [r for r in group if r["top5_hit"] == "1"]
        right = sum(r["top1_hit"] == "1" for r in flagged)
        base = sum(r["top1_hit"] == "1" for r in group)
        low, high = wilson(right, len(flagged)) if flagged else (0, 0)
        say(f"  {title}: {len(group)} clips, verified {len(flagged)} ({len(flagged) / len(group):.1%}); precision "
            f"{right}/{len(flagged)} = {right / max(len(flagged), 1):.1%} [Wilson {100 * low:.1f}, {100 * high:.1f}]; "
            f"top-1 correct over all {len(group)} clips {base / len(group):.1%}")
    unverified = [r for r in rows if r["top5_hit"] != "1"]
    say(f"verified words {len(verified)}, unverified words {len(unverified)}")
    (DEMO / "verified_dictionary.json").write_text(json.dumps({
        "verified_words": sorted(r["word"] for r in verified),
        "unverified": [{"word": r["word"], "split": r["split"],
                        "top3_confusions": r["top-5 glosses"].split(" | ")[:3]} for r in unverified]},
        indent=2) + "\n", encoding="utf-8")
    say(f"saved {DEMO / 'verified_dictionary.json'}")

    (DEMO / "results_reliability.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
