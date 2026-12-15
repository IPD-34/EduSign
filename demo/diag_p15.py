"""Diagnosis of one result of results_enrol_sweep.txt: signer P15, K = 10, fixed lambda 100 and 1000.
    python demo/diag_p15.py
Prints, per draw: the top-1 difference (enrolled minus baseline, points) on that draw's evaluation clips, the enrolled
words (word_key), the evaluation-set size, and |s-1| and |b| (2-norms) of the fitted correction. Same enrolment,
evaluation set and fit as enrol_sweep.py (its constants and enrol_pilot.py's fit, apply and enrolment are imported).
Prints only; writes no file.
"""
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

SIGNER, K, LAMBDAS = "P15", 10, (100.0, 1000.0)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = dict(np.load(sweep.FEATURES))
    y, signer, word = data["true_idx"], data["signer"], data["word_key"]
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    feats = torch.from_numpy(data["feats"])
    base1, _ = hits(data["logits"], y)
    index = np.flatnonzero(signer == SIGNER)
    print(f"signer {SIGNER}, K = {K}, {sweep.DRAWS} draws; script SHA256 {sweep.sha(Path(__file__))}")
    nonzero = []
    for draw in range(sweep.DRAWS):
        enrolled = index[pilot.enrolment(word[index], K, draw)]
        words = set(word[enrolled].tolist())
        evaluate = np.array([i for i in index if word[i] not in words and int(i) not in set(enrolled.tolist())])
        print(f"\ndraw {draw}: evaluation clips {len(evaluate)}; enrolled words {sorted(words)}")
        for lam in LAMBDAS:
            s, b, T = pilot.fit(fc, feats[enrolled], torch.from_numpy(y[enrolled]), lam)
            e1, _ = hits(pilot.apply(fc, feats[evaluate], s, b, T), y[evaluate])
            diff = 100 * (e1 - base1[evaluate]).mean()
            flips = int(((e1 - base1[evaluate]) != 0).sum())
            print(f"  lambda {lam:g}: top-1 difference {diff:+.2f} points ({flips} clips changed); "
                  f"|s-1| {float((s - 1).norm()):.5f}, |b| {float(b.norm()):.5f}, T {float(T):.5f}")
            if diff != 0:
                nonzero.append((draw, lam, diff))
    print("\ndraws with a difference that is not 0:", nonzero or "none")


if __name__ == "__main__":
    main()
