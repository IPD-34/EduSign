"""G2: split-conformal word sets, with coverage measured on signers not used for calibration.
    python demo/conformal_g2.py
Calibration set: the 1,000 val-signer clips (data/features_val_calib.npz, from val_logits.py). Test set: the 1,500
test-signer clips (data/features_test_signers.npz), never used for T or for the quantile. p = softmax(logits / T)
with T = "temperature" of data/calibration_val.json. Writes demo/results_conformal_g2.txt. Run it twice: the second
run checks that the results file has the same hash.
Score 1 (the G2 decision uses this one): s = 1 - p[true class]; q = the k-th smallest calibration score, with
k = ceil((n + 1)(1 - alpha)), i.e. the empirical quantile at level k / n; set = classes with 1 - p <= q (the same as
p >= 1 - q, written so that it is the exact comparison used for the true class).
Score 2 (adaptive, only to compare set sizes): s = cumulative p, classes sorted by p, up to and including the true
class; q as above; set = the first classes in the order of p until the cumulative p reaches q (no randomisation).
"""
import hashlib
import json
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
from calibrate_val import ece
from dataset_local import DATA
from enrol_features_test_signers import check
from reliability_eval import N_BOOT, SEED, boot_ci, hits, softmax

CAL = DATA / "features_val_calib.npz"
TEST = DATA / "features_test_signers.npz"
CALIBRATION = DATA / "calibration_val.json"
EVAL300 = DATA / "features_eval300.npz"
REPORT = DEMO / "results_conformal_g2.txt"
ALPHAS = (0.05, 0.10, 0.20)
Z = 1.959964
G2_COVERAGE, G2_SIZE, ECE_CUT = 0.88, 10.0, 50.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n):
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return centre - half, centre + half


def quantile(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]), k, n


def score1_sets(p, y, q):
    """1 - p score. Returns boolean membership (clips x classes) is too big to keep; returns covered, size, has_top1."""
    covered = (1 - p[np.arange(len(y)), y]) <= q
    member = (1 - p) <= q
    return covered, member.sum(1), member[np.arange(len(y)), p.argmax(1)]


def adaptive_scores(p, y):
    order = np.argsort(-p, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(p, order, 1), axis=1)
    rank = np.argmax(order == y[:, None], axis=1)
    return cum[np.arange(len(y)), rank]


def score2_sets(p, y, q):
    order = np.argsort(-p, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(p, order, 1), axis=1)
    size = np.empty(len(y), int)
    for i in range(len(y)):
        size[i] = min(int(np.searchsorted(cum[i], q, side="left")) + 1, p.shape[1])
    rank = np.argmax(order == y[:, None], axis=1)
    return rank < size, size, size >= 1                  # the first class (top-1) is always in


def summarise(covered, size):
    return {"n": len(size), "k": int(covered.sum()), "mean": float(size.mean()), "median": float(np.median(size)),
            "one": float((size == 1).mean()), "le5": float((size <= 5).mean())}


def tables(title, p_test, y, signer, names, q_of, sets_of):
    """One table per alpha; returns report lines and per-alpha pooled/per-signer numbers."""
    lines, out = [title], {}
    for alpha in ALPHAS:
        q, k, n = q_of[alpha]
        covered, size, has_top1 = sets_of(p_test, y, q)
        empty = size == 0
        covered_f = covered | (empty & (p_test.argmax(1) == y))      # top-1 class forced into any empty set
        size_f = np.maximum(size, 1)
        lines += ["", f"alpha = {alpha:.2f}: n = {n}, k = ceil((n+1)(1-alpha)) = {k}, quantile level k/n = {k / n:.4f}, q = {q:.6f}",
                  f"empty sets: {int(empty.sum())} of {len(y)} (pure rule: empty sets allowed; the last two columns force the top-1 class into them)",
                  f"{'signer':<8}{'clips':>6}{'coverage':>10}{'95% CI':>20}{'mean size':>11}{'median':>8}{'size 1':>8}{'size<=5':>9}"
                  f"{'empty':>7}{'forced cov':>12}{'forced size':>12}"]
        rows = {}
        for name in names + ["pooled"]:
            mask = np.ones(len(y), bool) if name == "pooled" else signer == name
            s = summarise(covered[mask], size[mask])
            if name == "pooled":
                cov, lo, hi = boot_ci(covered[mask].astype(float))
                kind = "bootstrap"
            else:
                lo, hi = wilson(s["k"], s["n"])
                cov, kind = s["k"] / s["n"], "Wilson"
            s.update(cov=float(cov), lo=float(lo), hi=float(hi), empty=int(empty[mask].sum()),
                     cov_f=float(covered_f[mask].mean()), size_f=float(size_f[mask].mean()))
            if name == "pooled":
                m, mlo, mhi = boot_ci(size[mask].astype(float))
                s.update(size_lo=float(mlo), size_hi=float(mhi))
            rows[name] = s
            lines.append(f"{name:<8}{s['n']:>6}{100 * s['cov']:>9.2f}%{f'[{100 * lo:.2f}, {100 * hi:.2f}] {kind[0]}':>20}"
                         f"{s['mean']:>11.2f}{s['median']:>8.1f}{100 * s['one']:>7.1f}%{100 * s['le5']:>8.1f}%"
                         f"{s['empty']:>7}{100 * s['cov_f']:>11.2f}%{s['size_f']:>12.2f}")
        low_name = min(names, key=lambda m: rows[m]["cov"])
        lines += [f"per-signer minimum coverage: {100 * rows[low_name]['cov']:.2f}% ({low_name})",
                  f"pooled mean set size 95% bootstrap interval: [{rows['pooled']['size_lo']:.2f}, {rows['pooled']['size_hi']:.2f}]"]
        out[alpha] = {"rows": rows, "covered": covered, "size": size, "has_top1": has_top1, "empty": int(empty.sum()),
                      "forced_ok": bool((size_f >= 1).all() and (has_top1 | empty).all()), "covered_f": covered_f}
    lines += ["", "CI column: W = Wilson 95% (per signer), b = bootstrap 95% ("
              f"{N_BOOT} resamples, seed {SEED}, clips resampled, not signers; pooled)."]
    return lines, out


def main():
    cal, test = np.load(CAL), np.load(TEST)
    T = json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"]
    y_cal, y = cal["true_idx"], test["true_idx"]
    signer = test["signer"]
    names = sorted(set(signer.tolist()), key=lambda s: int(s[1:]))
    p_cal, p_test = softmax(cal["logits"] / T), softmax(test["logits"] / T)
    top1_test, _ = hits(test["logits"], y)

    q1 = {a: quantile(1 - p_cal[np.arange(len(y_cal)), y_cal], a) for a in ALPHAS}
    q2 = {a: quantile(adaptive_scores(p_cal, y_cal), a) for a in ALPHAS}
    t1, r1 = tables("TABLE 1: SCORE 1 (s = 1 - p[true class]); this is the score the G2 decision uses",
                    p_test, y, signer, names, q1, score1_sets)
    t2, r2 = tables("TABLE 2: ADAPTIVE SCORE (cumulative probability, no randomisation); for comparing set sizes only",
                    p_test, y, signer, names, q2, score2_sets)

    # ECE condition on the 300 existing test clips
    e300 = np.load(EVAL300)
    top1_300, _ = hits(e300["logits"], e300["true_idx"])
    ece_before = ece(softmax(e300["logits"]).max(1), top1_300)
    ece_after = ece(softmax(e300["logits"] / T).max(1), top1_300)
    cut = 100 * (ece_before - ece_after) / ece_before

    pooled = r1[0.10]["rows"]["pooled"]
    cov_ok, size_ok, ece_ok = pooled["cov"] >= G2_COVERAGE, pooled["mean"] <= G2_SIZE, cut >= ECE_CUT
    flag = lambda ok: "PASS" if ok else "FAIL"

    def monotone(r):
        return all(r[0.05]["rows"][m]["cov"] >= r[0.10]["rows"][m]["cov"] >= r[0.20]["rows"][m]["cov"]
                   for m in names + ["pooled"]) and \
               all(r[0.05]["covered"].sum() >= r[0.10]["covered"].sum() >= r[0.20]["covered"].sum() for _ in [0])

    cal_ids, test_ids = set(cal["clip_id"].tolist()), set(test["clip_id"].tolist())
    lines = check([
        ("calibration set is 1,000 clips from 6 signers, test set 1,500 clips from 5 signers",
         len(y_cal) == 1000 and len(set(cal["signer"].tolist())) == 6 and len(y) == 1500 and len(names) == 5),
        ("no clip_id is in both the calibration and the test set", not cal_ids & test_ids and len(cal_ids) == 1000 and len(test_ids) == 1500),
        ("no test signer appears among the calibration signers", not set(names) & set(cal["signer"].tolist())),
        (f"test top-1 {int(top1_test.sum())}/1500 = the 905/1500 of the baseline file", int(top1_test.sum()) == 905),
        ("score 1, top-1 forced into empty sets: every set contains the top-1 class (all alphas, all 1,500 clips)",
         all(r1[a]["forced_ok"] for a in ALPHAS)),
        ("score 2, top-1 forced into empty sets: every set contains the top-1 class (all alphas, all 1,500 clips)",
         all(r2[a]["forced_ok"] for a in ALPHAS)),
        ("forced version: coverage at 0.05 >= 0.10 >= 0.20, pooled",
         all(r[0.05]["covered_f"].sum() >= r[0.10]["covered_f"].sum() >= r[0.20]["covered_f"].sum() for r in (r1, r2))),
        ("score 1: coverage at 0.05 >= 0.10 >= 0.20, pooled and per signer", monotone(r1)),
        ("score 2: coverage at 0.05 >= 0.10 >= 0.20, pooled and per signer", monotone(r2)),
        ("ECE: the 300 clips' top-1 is 183/300 as in calibrate_val.py", int(top1_300.sum()) == 183)])

    empties = ["EMPTY SETS (pure rule), out of 1,500 test clips"] + [
        f"  alpha {a:.2f}: score 1 {r1[a]['empty']}, score 2 {r2[a]['empty']}" for a in ALPHAS]
    decision = ["G2 DECISION (rule fixed in advance; score 1, pure rule, alpha = 0.10, empty sets there: "
                f"{r1[0.10]['empty']})",
                f"  {flag(cov_ok)}  conformal: pooled coverage at alpha = 0.10 >= 88%: {100 * pooled['cov']:.2f}%",
                f"  {flag(size_ok)}  conformal: mean set size at alpha = 0.10 <= 10: {pooled['mean']:.2f}",
                f"  {'CONFORMAL CONDITION PASSES' if cov_ok and size_ok else 'CONFORMAL CONDITION FAILS'}",
                f"  ECE on the 300 test clips, 15 bins: without scaling {ece_before:.4f}, with T = {T!r} {ece_after:.4f}; cut {cut:.1f}%",
                f"  {flag(ece_ok)}  ECE cut >= 50%: {cut:.1f}%"]
    head = ["G2: SPLIT-CONFORMAL WORD SETS ON UNSEEN SIGNERS", "",
            f"calibration: 1,000 val clips, signers {', '.join(sorted(set(cal['signer'].tolist()), key=lambda s: int(s[1:])))}",
            f"test: 1,500 clips, signers {', '.join(names)} (not used for T or the quantiles)",
            f"T = {T!r} from calibration_val.json; p = softmax(logits / T)", ""]
    sums = [f"  {sha(path)}  {label}" for path, label in (
        (CAL, r"data\features_val_calib.npz"), (TEST, r"data\features_test_signers.npz"),
        (CALIBRATION, r"data\calibration_val.json"), (EVAL300, r"data\features_eval300.npz"))]
    sums += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("val_logits.py", "conformal_g2.py", "calibrate_val.py",
                                                       "enrol_features_test_signers.py", "reliability_eval.py")]
    report = head + t1 + [""] + t2 + [""] + empties + [""] + decision + [""] + lines + ["", "SHA256"] + sums
    print("\n".join(report))
    blob = ("\n".join(report) + "\n").encode("utf-8")
    if REPORT.exists():
        same = hashlib.sha256(blob).hexdigest() == sha(REPORT)
        check([("running twice gives the same results-file hash", same)])
    else:
        REPORT.write_bytes(blob)
        print("first run: results file written; run the script again for the repeat check")
    print(f"\nSHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
