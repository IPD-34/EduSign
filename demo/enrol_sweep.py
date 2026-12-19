"""EXPLORATORY, POST-HOC fixed-lambda sweep of the enrolment method; the G1 verdict is not affected.
    python demo/enrol_sweep.py
enrol_pilot.py's fit, apply and enrolment are used as they are (imported). No leave-one-out lambda selection:
every fixed lambda in {0.1, 1, 10, 100, 1000} is run for K in {10, 20, 40, 80}, 10 draws, seed 42 + draw, on
data/features_test_signers.npz. A word is the pilot's word_key and the evaluation set is the same as in
enrol_g1.py: all the signer's clips whose word is not enrolled. Differences are enrolled minus baseline in
percentage points, with the 95% bootstrap interval of enrol_g1.py (reliability_eval.boot_ci over clips, 2000
resamples, seed 42; each clip's difference averaged over the draws in which it was evaluated).
Writes demo/results_enrol_sweep.txt; run twice, the second run checks that the results file has the same hash.
"""
import collections
import hashlib
import inspect
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_pilot as pilot
from reliability_eval import N_BOOT, SEED as BOOT_SEED, boot_ci, hits

FEATURES = pilot.DATA / "features_test_signers.npz"
REPORT = DEMO / "results_enrol_sweep.txt"
KS = (10, 20, 40, 80)
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
DRAWS = 10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values):
    mean, low, high = boot_ci(values)
    return f"{100 * mean:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = dict(np.load(FEATURES))
    y, signer, word, clip = data["true_idx"], data["signer"], data["word_key"], data["clip_id"]
    names = sorted(set(signer.tolist()), key=lambda s: int(s[1:]))
    assert (pilot.SEED, pilot.DRAWS) == (42, DRAWS), "the pilot's seed or draws changed"
    if min(len(set(word[signer == n].tolist())) for n in names) < max(KS):
        sys.exit(f"STOP: a signer has fewer than {max(KS)} distinct words")
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    frozen = [p.clone() for p in fc.parameters()]
    feats = torch.from_numpy(data["feats"])
    base1, base5 = hits(data["logits"], y)
    identity = pilot.apply(fc, feats, torch.ones(256), torch.zeros(256), torch.ones(()))
    i1, i5 = hits(identity, y)

    rows, sizes_ok, overlap_ok = {}, True, True      # (K, lam, signer) -> {clip: [d1 list, d5 list]}
    for k in KS:
        for name in names:
            index = np.flatnonzero(signer == name)
            for draw in range(DRAWS):
                enrolled = index[pilot.enrolment(word[index], k, draw)]
                words, enrolled_set = set(word[enrolled].tolist()), set(enrolled.tolist())
                evaluate = np.array([i for i in index if word[i] not in words and int(i) not in enrolled_set])
                overlap_ok &= (len(enrolled) == k == len(words) and not enrolled_set & set(evaluate.tolist())
                               and not words & set(word[evaluate].tolist())
                               and len(evaluate) == sum(word[i] not in words for i in index))
                sizes_ok &= len(evaluate) > 0
                for lam in LAMBDAS:
                    s, b, T = pilot.fit(fc, feats[enrolled], torch.from_numpy(y[enrolled]), lam)
                    e1, e5 = hits(pilot.apply(fc, feats[evaluate], s, b, T), y[evaluate])
                    store = rows.setdefault((k, lam, name), {})
                    for j, i in enumerate(evaluate):
                        c = store.setdefault(int(i), [[], [], [], []])
                        c[0].append(e1[j] - base1[i]); c[1].append(e5[j] - base5[i])
                        c[2].append(e1[j]); c[3].append(e5[j])
            print(f"K={k} {name} done", file=sys.stderr, flush=True)
    frozen_ok = all(torch.equal(a, b) for a, b in zip(frozen, fc.parameters()))

    checks = [
        ("K = 0 path equals the saved logits' top-1 and top-5, clip by clip, on all 1500 clips",
         bool(np.array_equal(i1, base1) and np.array_equal(i5, base5))),
        (f"K = 0 baseline pooled top-1 = {int(base1.sum())}/1500 (required 905/1500)", int(base1.sum()) == 905 and len(y) == 1500),
        (f"enrolment and evaluation clips never overlap and no enrolled word is in an evaluation set "
         f"({len(KS) * len(names) * DRAWS} draws, every K and signer)", bool(overlap_ok and sizes_ok)),
        ("every (K, lambda, signer) has results from exactly 10 draws",
         all(len(v) > 0 and max(len(c[0]) for c in v.values()) == DRAWS for v in rows.values()) and len(rows) == len(KS) * len(LAMBDAS) * len(names)),
        ("FC weights unchanged", frozen_ok)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    text = ["EXPLORATORY, POST-HOC; the G1 verdict is not affected", "",
            "FIXED-LAMBDA SWEEP OF THE ENROLMENT METHOD, 5 TEST SIGNERS (1,500 clips). No pass/fail decision.", "",
            f"K in {list(KS)}, lambda in {list(LAMBDAS)} fixed (no leave-one-out selection), {DRAWS} draws, seed 42 + draw.",
            "Differences are enrolled minus baseline in percentage points, with 95% paired bootstrap intervals over clips",
            f"({N_BOOT} resamples, seed {BOOT_SEED}; clips, not signers, are resampled; each clip's difference is averaged over the draws",
            "in which it was evaluated). Base and enrolled rates are over clip-draw outcomes per signer; the pooled rates are the mean of the five. A word is the pilot's word_key; evaluation =",
            "all the signer's clips whose word is not enrolled (as enrol_g1.py). Enrolled words are not part of any rate here.", "",
            "from enrol_pilot.py:"] + [inspect.getsource(f).rstrip() for f in (pilot.fit, pilot.apply, pilot.enrolment)]
    pooled_top1, pooled_top5 = {}, {}
    body = []
    for k in KS:
        for lam in LAMBDAS:
            per_signer = {}
            for name in names:
                v = rows[(k, lam, name)]
                per_signer[name] = {n: np.array([np.mean(c[n]) for c in v.values()]) for n in (0, 1)}
                per_signer[name]["rates"] = [100 * np.mean([x for c in v.values() for x in c[n]]) for n in (2, 3)]
                per_signer[name]["base"] = [100 * np.mean([b for i in v for b in [base1[i]] * len(v[i][0])]),
                                            100 * np.mean([b for i in v for b in [base5[i]] * len(v[i][0])])]
            pooled = {n: np.concatenate([per_signer[s][n] for s in names]) for n in (0, 1)}
            counts = sum(len(per_signer[s][0]) for s in names)
            body += ["", f"K = {k}, lambda = {lam:g}: {counts} distinct evaluation clips",
                     f"{'signer':<8}{'base top-1':>11}{'enr top-1':>11}  {'top-1 difference [95% CI]':<28}"
                     f"{'base top-5':>11}{'enr top-5':>11}  top-5 difference [95% CI]"]
            for name in names:
                p = per_signer[name]
                body.append(f"{name:<8}{p['base'][0]:>10.2f}%{p['rates'][0] + 0:>10.2f}%  {interval(p[0]):<28}"
                            f"{p['base'][1]:>10.2f}%{p['rates'][1]:>10.2f}%  {interval(p[1])}")
            allr = [[per_signer[s]["rates"][i] for s in names] for i in (0, 1)]
            allb = [[per_signer[s]["base"][i] for s in names] for i in (0, 1)]
            body.append(f"{'pooled':<8}{np.mean(allb[0]):>10.2f}%{np.mean(allr[0]):>10.2f}%  {interval(pooled[0]):<28}"
                        f"{np.mean(allb[1]):>10.2f}%{np.mean(allr[1]):>10.2f}%  {interval(pooled[1])}")
            pooled_top1[k, lam], pooled_top5[k, lam] = interval(pooled[0]), interval(pooled[1])
    text += ["", "SUMMARY: pooled top-1 difference [95% CI], rows K, columns lambda"]
    text += [f"{'K':<6}" + "".join(f"{f'lambda {lam:g}':<26}" for lam in LAMBDAS)]
    text += [f"{k:<6}" + "".join(f"{pooled_top1[k, lam]:<26}" for lam in LAMBDAS) for k in KS]
    text += ["", "SUMMARY: pooled top-5 difference [95% CI], rows K, columns lambda",
             f"{'K':<6}" + "".join(f"{f'lambda {lam:g}':<26}" for lam in LAMBDAS)]
    text += [f"{k:<6}" + "".join(f"{pooled_top5[k, lam]:<26}" for lam in LAMBDAS) for k in KS]
    text += body + [""] + [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256", f"  {sha(FEATURES)}  data\\features_test_signers.npz"]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("enrol_sweep.py", "enrol_pilot.py", "reliability_eval.py")]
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
