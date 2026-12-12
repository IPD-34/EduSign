"""Evaluate the released ST-GCN on the 300 sampled test clips, plus two controls."""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import LocalASLCitizen
from model_local import build_model, load_gloss_list

SEED, N_BOOT, KS = 42, 2000, (1, 5, 10)
OUT = DEMO / "results_eval300.txt"


def rank_all(model, x):
    """Class indices sorted by score, ordered as in stgcn_testing.py."""
    return torch.argsort(torch.softmax(model(x), dim=1), dim=1, descending=True)[0].numpy()


def hits(rankings, labels):
    return {k: np.array([lab in r[:k] for r, lab in zip(rankings, labels)], dtype=float) for k in KS}


def main():
    torch.set_default_dtype(torch.float64)
    glosses = load_gloss_list()
    ds = LocalASLCitizen()
    missing = [p.name for p in ds.pose_paths if not p.exists()]
    if len(ds) != 300 or missing:
        sys.exit(f"STOP: expected 300 clips, got {len(ds)}, {len(missing)} poses missing")
    model = build_model()

    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    start = time.time()
    rankings, labels, users = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            x, name, label = ds[i]
            rankings.append(rank_all(model, x.unsqueeze(0)))
            labels.append(int(label.argmax()))
            users.append(name["user"])
        zero_ranking = rank_all(model, torch.zeros(1, 2, 128, 27))
    labels = np.array(labels)
    print(f"inference: {time.time() - start:.1f}s")

    say(f"clips: {len(ds)}  classes: {len(glosses)}")
    say()
    say(f"MODEL (95% bootstrap interval over clips, {N_BOOT} resamples, seed {SEED})")
    h = hits(rankings, labels)
    idx = np.random.default_rng(SEED).integers(0, len(ds), size=(N_BOOT, len(ds)))
    for k in KS:
        lo, hi = np.percentile(h[k][idx].mean(axis=1), [2.5, 97.5])
        say(f"top-{k:<2} {100 * h[k].mean():6.2f}%  [{100 * lo:.2f}, {100 * hi:.2f}]  ({int(h[k].sum())}/{len(ds)})")

    say()
    say("PER PARTICIPANT (top-1)")
    users = np.array(users)
    for u in sorted(set(users), key=lambda s: int(s[1:])):
        m = users == u
        say(f"{u:<4} clips={int(m.sum()):<3} top-1={100 * h[1][m].mean():6.2f}%  ({int(h[1][m].sum())})")

    say()
    say(f"CONTROLS (chance: top-1 {100 / len(glosses):.3f}%, top-5 {500 / len(glosses):.3f}%, "
        f"top-10 {1000 / len(glosses):.3f}%)")
    shuffled = np.random.default_rng(SEED).permutation(labels)
    for title, hh in ((f"(a) labels shuffled, seed {SEED}", hits(rankings, shuffled)),
                      ("(b) all-zero input", hits([zero_ranking] * len(ds), labels))):
        say(title + ": " + "  ".join(f"top-{k} {100 * hh[k].mean():.2f}% ({int(hh[k].sum())})" for k in KS))
    say("all-zero input top-5 words: " + ", ".join(glosses[j] for j in zero_ranking[:5]))

    say()
    say(f"10 RANDOM CLIPS (seed {SEED}): true word -> model top-5")
    for i in np.random.default_rng(SEED).choice(len(ds), 10, replace=False):
        top = ", ".join(glosses[j] for j in rankings[i][:5])
        say(f"{glosses[labels[i]]:<20} -> {top}")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
