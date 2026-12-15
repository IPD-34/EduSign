"""Confirms and scopes the negative fitted temperature seen in diag_p15.py. Prints only; writes no file.
    python demo/diag_negative_t.py
1. P15, K = 10, draw 5, lambda 1000: top-1 on the evaluation set with the fitted T, with abs(T), with T = 1, and the baseline.
2. Every (K, signer, lambda, draw) fit of enrol_sweep.py (same enrolment and fit; enrol_pilot.py's fit, apply and
enrolment are imported): the fits with fitted T <= 0, counted per K and per lambda, and listed.
"""
import collections
import inspect
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_pilot as pilot
import enrol_sweep as sweep
from reliability_eval import hits


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"script SHA256 {sweep.sha(Path(__file__))}\n")
    print("source of enrol_pilot.fit and enrol_pilot.apply:")
    print(inspect.getsource(pilot.fit).rstrip(), "\n")
    print(inspect.getsource(pilot.apply).rstrip(), "\n")
    data = dict(np.load(sweep.FEATURES))
    y, signer, word = data["true_idx"], data["signer"], data["word_key"]
    names = sorted(set(signer.tolist()), key=lambda s: int(s[1:]))
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    feats = torch.from_numpy(data["feats"])
    base1, _ = hits(data["logits"], y)

    def enrolment_of(k, name, draw):
        index = np.flatnonzero(signer == name)
        enrolled = index[pilot.enrolment(word[index], k, draw)]
        words, chosen = set(word[enrolled].tolist()), set(enrolled.tolist())
        return enrolled, np.array([i for i in index if word[i] not in words and int(i) not in chosen])

    enrolled, evaluate = enrolment_of(10, "P15", 5)
    s, b, T = pilot.fit(fc, feats[enrolled], torch.from_numpy(y[enrolled]), 1000.0)
    print(f"1. P15, K=10, draw 5, lambda 1000: fitted T = {float(T):.5f}; evaluation clips {len(evaluate)}")
    for label, t in (("fitted T as is", T), ("abs(T)", T.abs()), ("T = 1", torch.ones(()))):
        e1, _ = hits(pilot.apply(fc, feats[evaluate], s, b, t), y[evaluate])
        print(f"   {label:<15} top-1 {int(e1.sum())}/{len(evaluate)} = {100 * e1.mean():.2f}%")
    print(f"   baseline        top-1 {int(base1[evaluate].sum())}/{len(evaluate)} = {100 * base1[evaluate].mean():.2f}%", flush=True)

    bad, total = [], 0
    for k in sweep.KS:
        for name in names:
            for draw in range(sweep.DRAWS):
                enrolled, _ = enrolment_of(k, name, draw)
                for lam in sweep.LAMBDAS:
                    t = float(pilot.fit(fc, feats[enrolled], torch.from_numpy(y[enrolled]), lam)[2])
                    total += 1
                    if t <= 0:
                        bad.append((k, name, lam, draw, t))
            print(f"K={k} {name} done", file=sys.stderr, flush=True)
    print(f"\n2. fits run: {total}; fits with fitted T <= 0: {len(bad)}")
    print("   per K:      " + ", ".join(f"K={k}: {sum(1 for x in bad if x[0] == k)}" for k in sweep.KS))
    print("   per lambda: " + ", ".join(f"{lam:g}: {sum(1 for x in bad if x[2] == lam)}" for lam in sweep.LAMBDAS))
    print("   (K, signer, lambda, draw, T):")
    for x in bad:
        print(f"   ({x[0]}, {x[1]}, {x[2]:g}, {x[3]}, {x[4]:.5f})")


if __name__ == "__main__":
    main()
