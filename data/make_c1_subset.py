"""Build the C1 isolated-sign subset from WLASL (manifests/c1_isolated_subset.csv). Outputs contain no paths.

Input: --wlasl-root (required), a folder holding metadata/WLASL_v0.3.json and videos/<video_id>.mp4.
Only instances whose mp4 exists are kept. A word is eligible with at least 10 existing videos and at least 3 distinct
signer_id values. Eligible words are sorted by gloss and shuffled once with seed 42; words are then taken in that order
until 100 are accepted. A word is accepted if 10 clips can be picked, 3 with role=confirm and 7 with role=test, such
that no signer_id appears in both roles for that word; otherwise it is skipped and the next eligible word is drawn.
Per word, clips are picked with random.Random("42:<gloss>"): up to MAX_TRIES random splits of the word's signers into a
confirm side and a test side are tried (first one with >= 3 confirm and >= 7 test clips wins), then 3 and 7 clips are
sampled from the two sides.

Output columns: video_id, gloss, signer_id, role. Rows are sorted by gloss, then role (confirm first), then video_id.
Prints counts only (words, clips per role, distinct signers).

    python data/make_c1_subset.py --wlasl-root <folder>
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "manifests" / "c1_isolated_subset.csv"
SEED = 42
N_WORDS = 100
N_CONFIRM, N_TEST = 3, 7
MIN_VIDEOS, MIN_SIGNERS = 10, 3
MAX_TRIES = 500
FIELDS = ["video_id", "gloss", "signer_id", "role"]


def load_instances(root: Path):
    """{gloss: [(video_id, signer_id)]} keeping only instances whose videos/<video_id>.mp4 exists."""
    meta = root / "metadata" / "WLASL_v0.3.json"
    vids = root / "videos"
    if not meta.exists() or not vids.is_dir():
        sys.exit(f"--wlasl-root must contain metadata/WLASL_v0.3.json and videos/ (checked {root})")
    have = {p.stem for p in vids.iterdir() if p.suffix.lower() == ".mp4"}
    with open(meta, encoding="utf-8") as f:
        data = json.load(f)
    words = {}
    for entry in data:
        inst = [(str(i["video_id"]), str(i["signer_id"])) for i in entry["instances"] if str(i["video_id"]) in have]
        if entry["gloss"] in words:
            sys.exit(f"gloss repeats in metadata: {entry['gloss']!r} - not guessing, stopping.")
        words[entry["gloss"]] = inst
    return words


def eligible_words(words):
    return sorted(g for g, inst in words.items()
                  if len(inst) >= MIN_VIDEOS and len({s for _, s in inst}) >= MIN_SIGNERS)


def pick_word(gloss, inst, seed=SEED):
    """[(video_id, gloss, signer_id, role)] with 3 confirm + 7 test and disjoint signers, or None if not possible."""
    rng = random.Random(f"{seed}:{gloss}")
    inst = sorted(inst)
    signers = sorted({s for _, s in inst})
    for _ in range(MAX_TRIES):
        confirm_signers = {s for s in signers if rng.random() < 0.5}
        conf = [i for i in inst if i[1] in confirm_signers]
        test = [i for i in inst if i[1] not in confirm_signers]
        if len(conf) >= N_CONFIRM and len(test) >= N_TEST:
            rows = [(v, gloss, s, "confirm") for v, s in rng.sample(conf, N_CONFIRM)]
            rows += [(v, gloss, s, "test") for v, s in rng.sample(test, N_TEST)]
            return rows
    return None


def build_subset(words, seed=SEED, n_words=N_WORDS):
    order = eligible_words(words)
    random.Random(seed).shuffle(order)
    rows, taken, skipped = [], 0, 0
    for gloss in order:
        if taken == n_words:
            break
        picked = pick_word(gloss, words[gloss], seed)
        if picked is None:
            skipped += 1
            continue
        rows.extend(picked)
        taken += 1
    if taken < n_words:
        sys.exit(f"only {taken} words could be filled (need {n_words}) - not guessing, stopping.")
    rows.sort(key=lambda r: (r[1], r[3] != "confirm", r[0]))
    return rows, skipped, len(order)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wlasl-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-words", type=int, default=N_WORDS, help="default 100 (only lowered by the tests)")
    args = ap.parse_args(argv)
    rows, skipped, n_eligible = build_subset(load_instances(args.wlasl_root), n_words=args.n_words)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(args.out)
    print(f"eligible words={n_eligible} skipped (could not satisfy roles)={skipped}")
    print(f"words={len({r[1] for r in rows})} clips={len(rows)}")
    for role in ("confirm", "test"):
        print(f"  {role:8s} clips={sum(r[3] == role for r in rows)} signers={len({r[2] for r in rows if r[3] == role})}")
    print(f"distinct signers overall={len({r[2] for r in rows})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
