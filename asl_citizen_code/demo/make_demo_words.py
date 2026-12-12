"""data/demo_words.csv: the clips whose top-1 was correct, most confident first. Local use only."""
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from dataset_local import DATA, LocalASLCitizen
from live import sign_to_text

OUT = DATA / "demo_words.csv"
COLUMNS = ["word", "video file", "participant", "confidence", "top-5 words"]


def main():
    ds = LocalASLCitizen()
    rows = []
    for (user, video, gloss), path in zip(ds.video_info, ds.pose_paths):
        top5 = sign_to_text(np.load(path))
        if top5[0][0] == gloss.strip():
            rows.append({"word": gloss.strip(), "video file": video, "participant": user,
                         "confidence": top5[0][1], "top-5 words": " | ".join(w for w, _ in top5)})
    rows.sort(key=lambda r: r["confidence"], reverse=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({**r, "confidence": f"{r['confidence']:.6f}"} for r in rows)

    print(f"rows: {len(rows)} of {len(ds)} clips -> {OUT}")
    print(f"{'#':>3} {'word':<14} {'video file':<42} {'who':<4} {'conf':>6}  top-5 words")
    for i, r in enumerate(rows[:25], 1):
        print(f"{i:>3} {r['word']:<14} {r['video file']:<42} {r['participant']:<4} "
              f"{r['confidence']:.4f}  {r['top-5 words']}")


if __name__ == "__main__":
    main()
