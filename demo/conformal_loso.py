"""EXPLORATORY leave-one-signer-out conformal; the G2 verdict is not affected.
    python demo/conformal_loso.py
Pools the 1,000 val clips (data/features_val_calib.npz) and the 1,500 test-signer clips (data/features_test_signers.npz).
For every signer with at least 100 clips (5 val signers, 5 test signers; P13 has 2 clips and is only calibration data):
the quantile is taken on every clip of all the other signers, and the held-out signer is evaluated. Method of
conformal_g2.py (its functions are imported): T from data/calibration_val.json, p = softmax(logits / T), score 1 - p[true],
quantile k = ceil((n+1)(1-alpha)), pure rule (empty sets allowed), alpha 0.05, 0.10, 0.20. T was fitted on the val
clips, so the 5 val-signer folds carry a small leak; the 5 test-signer folds are clean. Writes
demo/results_conformal_loso.txt. Run it twice: the second run checks that the results file has the same hash.
"""
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
from conformal_g2 import ALPHAS, CAL, CALIBRATION, TEST, quantile, score1_sets, sha, wilson
from enrol_features_test_signers import check
from reliability_eval import softmax

REPORT = DEMO / "results_conformal_loso.txt"
MIN_CLIPS = 100


def fold(p, y, signer, held, alpha):
    """Calibrate on all other signers, evaluate on `held`. Returns covered, size, n_cal, q."""
    cal, test = signer != held, signer == held
    q, k, n = quantile(1 - p[cal][np.arange(n_of(cal)), y[cal]], alpha)
    covered, size, _ = score1_sets(p[test], y[test], q)
    return covered, size, n, q


def n_of(mask):
    return int(mask.sum())


def main():
    cal, test = np.load(CAL), np.load(TEST)
    T = json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"]
    logits = np.concatenate([cal["logits"], test["logits"]])
    y = np.concatenate([cal["true_idx"], test["true_idx"]])
    signer = np.concatenate([cal["signer"], test["signer"]])
    clip = np.concatenate([cal["clip_id"], test["clip_id"]])
    p = softmax(logits / T)
    val_names = set(cal["signer"].tolist())
    names = sorted((s for s in set(signer.tolist()) if (signer == s).sum() >= MIN_CLIPS), key=lambda s: int(s[1:]))
    kind = {s: "val (leak)" if s in val_names else "test (clean)" for s in names}

    results, overlap_ok, sizes_ok = {}, True, True
    for alpha in ALPHAS:
        for s in names:
            covered, size, n, q = fold(p, y, signer, s, alpha)
            test_mask = signer == s
            overlap_ok &= not (set(clip[~test_mask].tolist()) & set(clip[test_mask].tolist())) and n == int((~test_mask).sum())
            results[alpha, s] = {"n": len(size), "k": int(covered.sum()), "cov": covered.mean(), "size": size.mean(),
                                 "empty": int((size == 0).sum()), "n_cal": n, "q": q}
    # code-path check: the same functions with the val-only calibration set give conformal_g2's numbers
    p_val, p_tst, y_val, y_tst = p[:1000], p[1000:], y[:1000], y[1000:]
    g2_path_ok = True
    for alpha in ALPHAS:
        q = quantile(1 - p_val[np.arange(1000), y_val], alpha)[0]
        covered, size, _ = score1_sets(p_tst, y_tst, q)
        g2_path_ok &= {0.05: 1361, 0.10: 1263, 0.20: 1080}[alpha] == int(covered.sum())   # 90.73%, 84.20%, 72.00% of 1,500

    report = ["EXPLORATORY; the G2 verdict is not affected", "",
              "LEAVE-ONE-SIGNER-OUT CONFORMAL (score 1 - p[true class], pure rule)", "",
              f"pooled clips: {len(y)} ({len(cal['signer'])} val + {len(test['signer'])} test-signer); T = {T!r} from calibration_val.json",
              f"folds: {len(names)} signers with at least {MIN_CLIPS} clips; P13 (2 clips) is only ever calibration data.",
              "Each fold: quantile on every clip of all the other signers; the held-out signer is evaluated.",
              "val (leak): T was fitted on these signers' clips, so these folds carry a small leak. test (clean): T never saw them.", ""]
    for alpha in ALPHAS:
        report += [f"alpha = {alpha:.2f}  (target coverage {100 * (1 - alpha):.0f}%, flag line {100 * (1 - alpha - 0.05):.0f}%)",
                   f"{'held-out':<9}{'fold type':<14}{'n':>5}{'n cal':>7}{'coverage':>10}{'95% Wilson CI':>18}{'mean size':>11}{'empty':>7}"]
        for s in names:
            r = results[alpha, s]
            lo, hi = wilson(r["k"], r["n"])
            report.append(f"{s:<9}{kind[s]:<14}{r['n']:>5}{r['n_cal']:>7}{100 * r['cov']:>9.2f}%"
                          f"{f'[{100 * lo:.2f}, {100 * hi:.2f}]':>18}{r['size']:>11.2f}{r['empty']:>7}")
        for label, group in (("all 10 folds", names), ("5 test-signer folds (clean)", [s for s in names if s not in val_names]),
                             ("5 val-signer folds (leak)", [s for s in names if s in val_names])):
            cov = np.array([results[alpha, s]["cov"] for s in group])
            size = np.array([results[alpha, s]["size"] for s in group])
            below = int((cov < 1 - alpha - 0.05).sum())
            report.append(f"{label}: per-signer coverage mean {100 * cov.mean():.2f}%, sd {100 * cov.std(ddof=1):.2f} points (sample sd), "
                          f"min {100 * cov.min():.2f}%; mean of per-signer mean set size {size.mean():.2f}; "
                          f"signers below {100 * (1 - alpha - 0.05):.0f}%: {below} of {len(group)}")
        report.append("")
    report += ["Comparable with conformal_g2.py: none of these numbers, by design. There the quantile came from the 1,000 val clips",
               "only (n = 1000); here a test-signer fold calibrates on the 1,000 val clips plus the other 4 test signers (n = 2200), so",
               "its coverage and set sizes are expected to differ. Only the code path is shared, and a check below confirms that, with",
               "the val-only calibration set, it reproduces conformal_g2.py's pooled coverage counts (1361, 1263, 1080 of 1,500)."]
    lines = check([
        ("the held-out signer's clips are never in its own calibration set (all folds, all alphas), and n cal = clips of the others", overlap_ok),
        (f"{len(names)} folds = 10: 5 val signers and 5 test signers, P13 not a fold",
         len(names) == 10 and len(val_names & set(names)) == 5 and "P13" not in names),
        ("no clip_id appears in both the val and the test-signer data", not set(cal["clip_id"].tolist()) & set(test["clip_id"].tolist())),
        ("shared code path with the val-only calibration set reproduces conformal_g2.py's pooled coverage counts", g2_path_ok),
        ("every fold has n clips = the signer's clip count", all(results[a, s]["n"] == int((signer == s).sum()) for a in ALPHAS for s in names))])
    report += ["", "SELF-CHECKS"] + lines + ["", "SHA256"]
    report += [f"  {sha(path)}  {label}" for path, label in ((CAL, r"data\features_val_calib.npz"), (TEST, r"data\features_test_signers.npz"),
                                                          (CALIBRATION, r"data\calibration_val.json"))]
    report += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("conformal_loso.py", "conformal_g2.py", "enrol_features_test_signers.py", "reliability_eval.py")]
    print("\n".join(report))
    blob = ("\n".join(report) + "\n").encode("utf-8")
    if REPORT.exists():
        check([("running twice gives the same results-file hash", hashlib.sha256(blob).hexdigest() == sha(REPORT))])
    else:
        REPORT.write_bytes(blob)
        print("first run: results file written; run the script again for the repeat check")
    print(f"\nSHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
