"""EXPLORATORY, DEVELOPMENT SIGNERS ONLY: label-free signer normalisation of the saved 256-d features. No decision.
    python demo/unlabeled_norm.py
Frozen FC of the released checkpoint (loaded as in enrol_g1.py). Reference statistics mu_ref, sigma_ref: per-dimension mean and
std (population, ddof 0) of the 256-d features of the 1,000 val clips only (data/features_val_calib_feats.npz, from
val_features.py); no test-signer clip is used for them. For each of the 5 test signers, N in {10, 20, 50, 100}, 10 draws
(seed 42 + draw): N of the signer's clips are drawn at random as unlabeled adaptation clips (labels never used), mu_s and
sigma_s (ddof 0) come from them, and evaluation is on the signer's other clips (300 - N). Exactly two variants:
  A: f' = f - (mu_s - mu_ref)                                   for N in 10, 20, 50, 100
  B: f' = (f - mu_s) / sigma_s * sigma_ref + mu_ref             for N in 50, 100 only (sigma_s needs N >= 50)
Logits = FC(f'). Compared with the baseline (the saved logits' top-1 and top-5) on the same evaluation clips, paired.
Intervals: enrol_g1.interval / reliability_eval.boot_ci (95% bootstrap over clips, 2000 resamples, seed 42; each clip's
difference averaged over the draws in which it was evaluated). Writes demo/results_unlabeled_norm.txt; run twice, the
second run checks that the results file has the same hash.
"""
import hashlib
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_g1 as g1
import enrol_pilot as pilot
from reliability_eval import N_BOOT, SEED as BOOT_SEED, hits

VAL_FEATS = g1.DATA / "features_val_calib_feats.npz"
VAL_LOGITS = g1.DATA / "features_val_calib.npz"
REPORT = DEMO / "results_unlabeled_norm.txt"
NS = (10, 20, 50, 100)
COMBOS = [("A", n) for n in NS] + [("B", n) for n in NS if n >= 50]
DRAWS = 10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test, val = dict(np.load(g1.FEATURES)), dict(np.load(VAL_FEATS))
    val_logits = np.load(VAL_LOGITS)
    feats, y, signer, clip = test["feats"], test["true_idx"], test["signer"], test["clip_id"]
    names = sorted(set(signer.tolist()), key=g1.number)
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    frozen = [p.clone() for p in fc.parameters()]

    def logits_of(f):
        with torch.no_grad():
            return fc(torch.from_numpy(np.ascontiguousarray(f))).numpy()
    base1, base5 = hits(test["logits"], y)
    mu_ref, sigma_ref = val["feats"].mean(0), val["feats"].std(0)
    ref_ok = (val["feats"].shape == (1000, 256) and val["clip_id"].tolist() == val_logits["clip_id"].tolist()
              and not set(val["clip_id"].tolist()) & set(clip.tolist())
              and not set(val["signer"].tolist()) & set(signer.tolist()) and bool((sigma_ref > 0).all()))
    n0_1, n0_5 = hits(logits_of(feats), y)                                  # N = 0: no adaptation
    adapt_ok, sigma_ok, clip_pos = True, True, {c: i for i, c in enumerate(clip.tolist())}

    store = {}                                       # (variant, N, signer) -> {clip index: [d1 list, d5 list, a1, a5]}
    for variant, n in COMBOS:
        for name in names:
            index = np.flatnonzero(signer == name)
            for draw in range(DRAWS):
                order = np.random.default_rng(g1.pilot.SEED + draw).permutation(len(index))
                adapt, evaluate = index[order[:n]], index[order[n:]]
                adapt_ok &= (len(adapt) == n and len(set(adapt.tolist())) == n and not set(adapt.tolist()) & set(evaluate.tolist())
                             and len(evaluate) == len(index) - n)
                mu_s = feats[adapt].mean(0)
                if variant == "A":
                    f = feats[evaluate] - (mu_s - mu_ref)
                else:
                    sigma_s = feats[adapt].std(0)
                    sigma_ok &= bool((sigma_s > 0).all())
                    f = (feats[evaluate] - mu_s) / sigma_s * sigma_ref + mu_ref
                a1, a5 = hits(logits_of(f), y[evaluate])
                s = store.setdefault((variant, n, name), {})
                for j, i in enumerate(evaluate):
                    c = s.setdefault(int(i), [[], [], [], []])
                    c[0].append(a1[j] - base1[i]); c[1].append(a5[j] - base5[i]); c[2].append(a1[j]); c[3].append(a5[j])
    frozen_ok = all(torch.equal(a, b) for a, b in zip(frozen, fc.parameters()))

    top1_val = int(hits(val_logits["logits"], val_logits["true_idx"])[0].sum())
    checks_pre = [
        (f"N = 0 (features unchanged through the frozen FC) reproduces the saved logits' top-1 and top-5 clip by clip; pooled top-1 {int(n0_1.sum())}/1500, "
         f"required 905/1500; per signer " + ", ".join(f"{n} {int(n0_1[signer == n].sum())}/300" for n in names),
         bool(np.array_equal(n0_1, base1) and np.array_equal(n0_5, base5) and int(n0_1.sum()) == 905)),
        (f"no adaptation clip is in its own evaluation set (every one of {len(COMBOS) * len(names) * DRAWS} draws), and each draw has N distinct adaptation clips and 300 - N evaluation clips", bool(adapt_ok)),
        ("mu_ref and sigma_ref come from the 1,000 val clips only: val features file has 1,000 clips in the order of features_val_calib.npz, "
         "none of its clip_ids or signers is among the test signers' (all sigma_ref > 0)", bool(ref_ok)),
        ("sigma_s > 0 in every dimension in every variant-B draw", bool(sigma_ok)),
        ("FC weights unchanged", frozen_ok)]
    reported = []

    text = ["EXPLORATORY, DEVELOPMENT SIGNERS ONLY; every variant tried is listed; no decision", "",
            "LABEL-FREE SIGNER NORMALISATION OF THE SAVED 256-d FEATURES, 5 TEST SIGNERS (1,500 clips)", "",
            "Frozen FC of the released checkpoint. mu_ref, sigma_ref: per-dimension mean and std (ddof 0) of the 256-d features of the 1,000 val clips only.",
            "For each test signer, N in [10, 20, 50, 100] and 10 draws (seed 42 + draw), N of the signer's clips are drawn as UNLABELED adaptation clips; mu_s, sigma_s",
            "(ddof 0) come from them; evaluation is on the signer's other 300 - N clips (adaptation clips excluded). Labels are used only to score the results.",
            "  variant A: f' = f - (mu_s - mu_ref)                          N in 10, 20, 50, 100",
            "  variant B: f' = (f - mu_s) / sigma_s * sigma_ref + mu_ref    N in 50, 100 only (skipped for N < 50)",
            f"{len(COMBOS)} variant-N combinations were run (A: 4, B: 2), plus the N = 0 baseline. Differences are adapted minus baseline in percentage points, with 95% paired",
            f"bootstrap intervals over clips ({N_BOOT} resamples, seed {BOOT_SEED}; clips, not signers, are resampled; each clip's difference is averaged over the draws in which it",
            "was evaluated). Rates are over clip-draw outcomes. No pass/fail."]
    for variant, n in COMBOS:
        reported.append((variant, n))
        arrays = {name: [np.array([np.mean(c[i]) for c in store[variant, n, name].values()]) for i in range(4)] for name in names}
        text += ["", f"variant {variant}, N = {n}: {sum(len(v[0]) for v in arrays.values())} distinct evaluation clips, {n} adaptation clips per draw, {DRAWS} draws",
                 f"{'signer':<8}{'base top-1':>11}{'adapt top-1':>12}  {'top-1 difference [95% CI]':<28}"
                 f"{'base top-5':>11}{'adapt top-5':>12}  top-5 difference [95% CI]"]
        rates = {}
        for name in names + ["pooled"]:
            keys = [(variant, n, m) for m in (names if name == "pooled" else [name])]
            outcome = lambda w: np.mean([x for key in keys for c in store[key].values() for x in c[w]])
            base = lambda b: np.mean([b[i] for key in keys for i, c in store[key].items() for _ in c[2]])
            diff = [np.concatenate([arrays[m][i] for m in (names if name == "pooled" else [name])]) for i in (0, 1)]
            c1, c5 = g1.interval(diff[0])[0], g1.interval(diff[1])[0]
            text.append(f"{name:<8}{100 * base(base1):>10.2f}%{100 * outcome(2):>11.2f}%  {c1:<28}{100 * base(base5):>10.2f}%{100 * outcome(3):>11.2f}%  {c5}")
    checks = checks_pre + [(f"the number of variant-N combinations reported ({len(reported)}) equals the number run ({len(COMBOS)}); "
                            f"with the N = 0 baseline that is {len(reported) + 1} rows", len(reported) == len(COMBOS) == 6)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")
    text += ["", "BASELINE (N = 0, no adaptation)", f"{'signer':<8}{'top-1':>18}{'top-5':>18}"]
    for name in names + ["pooled"]:
        m = np.ones(len(y), bool) if name == "pooled" else signer == name
        a, b, t = int(base1[m].sum()), int(base5[m].sum()), int(m.sum())
        text.append(f"{name:<8}{f'{a}/{t} {100 * a / t:.2f}%':>18}{f'{b}/{t} {100 * b / t:.2f}%':>18}")
    text += [""] + [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256", f"  {sha(VAL_FEATS)}  data\\features_val_calib_feats.npz", f"  {sha(g1.FEATURES)}  data\\features_test_signers.npz",
             f"  {sha(VAL_LOGITS)}  data\\features_val_calib.npz"]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("unlabeled_norm.py", "val_features.py", "enrol_g1.py", "reliability_eval.py")]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    if REPORT.exists():
        same = REPORT.read_bytes() == blob
        print(f"{'PASS' if same else 'FAIL'}  second run gives the same results-file hash")
        if not same:
            sys.exit("STOP: the results file differs from the first run's; not overwriting it")
    else:
        REPORT.write_bytes(blob)
        print("first run: results written; run again for the repeat check")
    print(f"SHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
