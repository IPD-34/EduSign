"""data/g4_candidates.csv: 40 short, well-tracked words from data/demo_words.csv.

Hand share = fraction of frames with at least one hand detected. One clip per word (its best);
ties keep demo_words.csv order (higher confidence first).
"""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
N_WORDS, MAX_FRAMES = 40, 90
COLUMNS = ["word", "video file", "frames", "hand share"]


def main():
    with open(DATA / "demo_words.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = []
    for row in rows:
        poses = np.load(DATA / "poses" / (row["video file"][:-4] + ".npy"))
        if len(poses) <= MAX_FRAMES:
            share = poses[:, 33:75].any(axis=(1, 2)).mean()
            clips.append({"word": row["word"], "video file": row["video file"],
                          "frames": len(poses), "hand share": share})
    clips.sort(key=lambda c: c["hand share"], reverse=True)  # stable
    picked, seen = [], set()
    for clip in clips:
        if clip["word"] not in seen and len(picked) < N_WORDS:
            seen.add(clip["word"])
            picked.append(clip)

    with open(DATA / "g4_candidates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({**c, "hand share": f"{c['hand share']:.3f}"} for c in picked)

    print(f"{len(clips)} clips with <= {MAX_FRAMES} frames, {len({c['word'] for c in clips})} words; "
          f"wrote {len(picked)}")
    for i, c in enumerate(picked, 1):
        print(f"{i:>2} {c['word']:<16} {c['video file']:<44} {c['frames']:>3} {c['hand share']:.3f}")


if __name__ == "__main__":
    main()
