"""Round trip: Manasi's reference landmarks -> sign_to_text -> does the answer match the manifest word?

Model path only, no camera. Matching key() = lowercase, letters only, applied to both sides;
one alias: manifest "thank" matches gloss THANKYOU.

    python demo/round_trip.py
"""
import csv
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from g4_summary import wilson
from live import NO_SIGN, sign_to_text

DATA = Path(__file__).resolve().parent.parent / "data"
FOLDER = DATA / "manasi_landmarks"
OUT = DATA / "round_trip_results.csv"
ALIAS = {"thank": "thankyou"}
COLUMNS = ["word", "file", "split", "top-1 gloss", "top-5 glosses", "top1_hit", "top5_hit"]


def key(text):
    return re.sub("[^a-z]", "", text.lower())


def load_splits():
    """ASL Citizen video file name -> (split, gloss), from data/csv/{train,val,test}.csv."""
    found, repeated = {}, set()
    for name in ("train", "val", "test"):
        with open(DATA / "csv" / f"{name}.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["Video file"] in found:
                    repeated.add(r["Video file"])
                found[r["Video file"]] = (name, r["Gloss"].strip())
    return found, repeated


def find_split(row, splits):
    """Split of the manifest row: its landmark file's name, with .mp4, must be a 'Video file' in
    the CSVs, and that row's Gloss must equal the manifest's source_gloss."""
    video = Path(row["landmark_file"]).stem + ".mp4"
    if video in splits and splits[video][1] == row["source_gloss"].strip():
        return splits[video][0]
    return ""


def main():
    with open(FOLDER / "manifest.csv", newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))

    splits, repeated = load_splits()
    print("matching: manifest landmark_file name + '.mp4' == 'Video file' in the ASL Citizen CSVs "
          "and CSV 'Gloss' == manifest source_gloss")
    print(f"CSV video names found in more than one split: {len(repeated)}")

    results, skipped, no_sign = [], [], 0
    for row in manifest:
        path = FOLDER / row["landmark_file"]
        if not path.exists():
            skipped.append((row["word"], "file missing"))
            continue
        poses = np.load(path)
        if poses.ndim != 3 or poses.shape[1:] != (543, 2):
            skipped.append((row["word"], f"shape {poses.shape}"))
            continue
        if np.isnan(poses).any():
            skipped.append((row["word"], "contains NaN"))
            continue

        answer = sign_to_text(poses)
        glosses = [] if answer == NO_SIGN else [word for word, _ in answer]
        no_sign += answer == NO_SIGN
        target = ALIAS.get(key(row["word"]), key(row["word"]))
        results.append({"word": row["word"], "file": row["landmark_file"],
                        "split": find_split(row, splits) if Path(row["landmark_file"]).stem + ".mp4" not in repeated else "",
                        "top-1 gloss": glosses[0] if glosses else NO_SIGN,
                        "top-5 glosses": " | ".join(glosses),
                        "top1_hit": int(bool(glosses) and key(glosses[0]) == target),
                        "top5_hit": int(any(key(g) == target for g in glosses))})

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    print(f"manifest rows: {len(manifest)}; run through the model: {n}; wrote {OUT}")
    for column, label in (("top1_hit", "top-1"), ("top5_hit", "top-5")):
        hits = sum(r[column] for r in results)
        low, high = wilson(hits, n)
        print(f"{label}: {hits}/{n} = {100 * hits / n:.1f}%  95% Wilson [{100 * low:.1f}, {100 * high:.1f}]")
    hit_words = {r["word"] for r in results if r["top5_hit"]}
    print(f"distinct words with a top-5 hit: {len(hit_words)} of {len({r['word'] for r in results})}")
    print(f"files where no hand was found (counted as misses): {no_sign}")

    print(f"\nwords never in the top-5 ({n - len(hit_words)}):")
    print(", ".join(sorted({r["word"] for r in results} - hit_words)))
    print(f"\nfiles skipped: {len(skipped)}" + "".join(f"\n  {w}: {why}" for w, why in skipped))

    counts = {}
    for r in results:
        counts[r["split"] or "unmatched"] = counts.get(r["split"] or "unmatched", 0) + 1
    print("\nclips per split:", counts)


if __name__ == "__main__":
    main()
