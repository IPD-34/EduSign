"""Enrolment pilot v1: per-signer correction of the 256-d feature, encoder and FC frozen.

    python demo/enrol_pilot.py

Reads data/features_eval300.npz and the FC layer of the released checkpoint.
Writes demo/results_enrol_pilot_v1.txt only.
"""
import collections
import hashlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import DATA
from live import load_model
from reliability_eval import hits

FEATURES = DATA / "features_eval300.npz"
OUT = DEMO / "results_enrol_pilot_v1.txt"
SEED, DRAWS, KS, LAMBDAS = 42, 10, (0, 5, 10), (0.1, 1.0, 10.0)
LR, STEPS, MIN_EVAL = 0.01, 100, 5


def fit(fc, feats, labels, lam):
    """s, b, T fitted on these clips only."""
    s = torch.ones(256, requires_grad=True)
    b = torch.zeros(256, requires_grad=True)
    T = torch.ones((), requires_grad=True)
    optimiser = torch.optim.Adam([s, b, T], lr=LR)
    for _ in range(STEPS):
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(fc(feats * s + b) / T, labels) \
            + lam * (((s - 1) ** 2).sum() + (b ** 2).sum())
        loss.backward()
        optimiser.step()
    return s.detach(), b.detach(), T.detach()


def apply(fc, feats, s, b, T):
    with torch.no_grad():
        return (fc(feats * s + b) / T).numpy()


def choose_lambda(fc, feats, labels):
    """Leave-one-out on the enrolment clips: lowest mean held-out cross-entropy (ties: the larger lambda)."""
    if len(labels) < 3:
        return 1.0
    scores = []
    for lam in LAMBDAS:
        total = 0.0
        for i in range(len(labels)):
            keep = [j for j in range(len(labels)) if j != i]
            s, b, T = fit(fc, feats[keep], labels[keep], lam)
            with torch.no_grad():
                total += float(torch.nn.functional.cross_entropy(fc(feats[i:i + 1] * s + b) / T, labels[i:i + 1]))
        scores.append((total / len(labels), -lam))
    return -min(scores)[1]


def enrolment(words, k, draw):
    """Positions of k clips with k distinct words, taken in the order of a seeded shuffle."""
    chosen, seen = [], set()
    for i in np.random.default_rng(SEED + draw).permutation(len(words)):
        if words[i] not in seen:
            chosen.append(int(i))
            seen.add(words[i])
            if len(chosen) == k:
                return chosen
    return None


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = np.load(FEATURES)
    feats = torch.from_numpy(data["feats"])
    logits, y, signer, word = data["logits"], data["true_idx"], data["signer"], data["word_key"]
    model, _ = load_model()
    fc = model.decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    frozen = [p.clone() for p in fc.parameters()]
    saved1, saved5 = hits(logits, y)

    names = sorted(set(signer), key=lambda s: int(s[1:]))
    lines, identity_ok, eval_sets = [], True, 0
    say = lines.append
    say("ENROLMENT PILOT v1 (300 test clips; f' = f*s + b, logits = FC(f')/T; Adam lr 0.01, 100 steps)")
    say("lambda from {0.1, 1, 10} by leave-one-out on the enrolment clips (lowest held-out cross-entropy)")
    say("evaluation = the signer's other clips whose word is not enrolled; 10 draws, seed 42 + draw")

    for k in KS:
        say("")
        say(f"K = {k}")
        say(f"{'signer':<7}{'clips':>6}{'eval clips':>11}{'base top-1':>11}{'base top-5':>11}"
            f"{'enr top-1':>11}{'enr top-5':>11}")
        pooled = np.zeros(5)            # evaluated, base top-1, base top-5, enrolled top-1, enrolled top-5
        chosen_counts, skipped = collections.Counter(), []
        for name in names:
            index = np.flatnonzero(signer == name)
            if len(index) < k + MIN_EVAL or (k and enrolment(word[index], k, 0) is None):
                skipped.append(f"{name} ({len(index)} clips, {len(set(word[index]))} words)")
                continue
            per_draw = []
            for draw in range(1 if k == 0 else DRAWS):
                enrolled = index[enrolment(word[index], k, draw)] if k else index[:0]
                words = set(word[enrolled])
                evaluate = np.array([i for i in index if word[i] not in words and i not in set(enrolled)])
                assert len(words) == k and not words & set(word[evaluate]), "enrolled word in the evaluation set"
                assert len(evaluate) > 0, "empty evaluation set"
                eval_sets += 1
                x = feats[evaluate]

                # the unchanged path (K = 0) on these clips must give the saved logits' accuracy
                plain = apply(fc, x, torch.ones(256), torch.zeros(256), torch.ones(()))
                p1, p5 = hits(plain, y[evaluate])
                identity_ok &= np.array_equal(p1, saved1[evaluate]) and np.array_equal(p5, saved5[evaluate])

                if k:
                    f_enrol, y_enrol = feats[enrolled], torch.from_numpy(y[enrolled])
                    lam = choose_lambda(fc, f_enrol, y_enrol)
                    chosen_counts[lam] += 1
                    e1, e5 = hits(apply(fc, x, *fit(fc, f_enrol, y_enrol, lam)), y[evaluate])
                else:
                    e1, e5 = p1, p5
                counts = np.array([len(evaluate), saved1[evaluate].sum(), saved5[evaluate].sum(), e1.sum(), e5.sum()])
                pooled += counts
                per_draw.append(counts)
            mean = np.mean(per_draw, axis=0)
            rates = np.mean([c[1:] / c[0] for c in per_draw], axis=0)
            say(f"{name:<7}{len(index):>6}{mean[0]:>11.1f}" + "".join(f"{100 * r:>10.2f}%" for r in rates))
            print(f"K={k} {name} done", file=sys.stderr, flush=True)
        if pooled[0]:
            r = 100 * pooled[1:] / pooled[0]
            say(f"{'POOLED':<7}{'':>6}{int(pooled[0]):>11}" + "".join(f"{v:>10.2f}%" for v in r))
            say(f"pooled over all evaluated clips of all draws; enrolled - baseline: "
                f"top-1 {r[2] - r[0]:+.2f} points, top-5 {r[3] - r[1]:+.2f} points")
        if k:
            say("chosen lambda counts: " + ", ".join(f"{lam:g}: {chosen_counts[lam]}" for lam in LAMBDAS))
        say("skipped signers: " + (", ".join(skipped) or "none"))

    assert all(torch.equal(a, b) for a, b in zip(frozen, fc.parameters())), "FC weights changed"
    say("")
    say(f"{'PASS' if identity_ok else 'FAIL'}  K = 0 path equals the baseline from the saved logits "
        f"(top-1 and top-5, clip by clip, on all {eval_sets} evaluation sets)")
    say(f"PASS  no enrolled word in any of the {eval_sets} evaluation sets (assert); FC weights unchanged (assert)")
    table = "\n".join(lines) + "\n"
    print(table, end="")
    if not identity_ok:
        sys.exit("STOP: self-check failed, nothing written")
    OUT.write_bytes(table.encode("utf-8"))
    print("SHA256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
