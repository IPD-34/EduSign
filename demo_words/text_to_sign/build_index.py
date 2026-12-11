"""Build a deterministic single-clip sign dictionary from local pose files."""

import csv
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from audit_signs import distance, trajectory


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INDEX_COLUMNS = ("gloss", "clip_path", "landmark_path", "signer_id", "n_frames", "hand_visibility")
META_COLUMNS = ("word", "source_gloss", "Video file", "split", "both_hands_fraction", "low_quality",
                "overall_visibility", "leading_rest", "trailing_rest")


def read_subset():
    with (DATA / "subset.csv").open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"word", "gloss", "Video file", "Participant ID", "split"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"subset.csv requires {sorted(required)}; got {reader.fieldnames}")
        return list(reader)


def build_index(out_dir):
    candidates = {}
    for row in read_subset():
        video_name = row["Video file"]
        if Path(video_name).name != video_name or "\\" in video_name:
            raise ValueError(f"Invalid video basename: {video_name!r}")
        video = DATA / "videos" / video_name
        pose = DATA / "poses" / (video_name[:-4] + ".npy")
        if not video.is_file() or not pose.is_file():
            raise FileNotFoundError(f"Missing video or pose for {video_name}")
        array = np.load(pose, mmap_mode="r", allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (543, 2) or array.shape[0] == 0:
            raise ValueError(f"Invalid pose shape for {video_name}: {array.shape}")
        frames = array.shape[0]
        right = np.any(array[:, 33:54, :] != 0, axis=(1, 2))
        left = np.any(array[:, 54:75, :] != 0, axis=(1, 2))
        hand = right | left
        hits = np.flatnonzero(hand)
        overall = float(np.mean(hand))
        if len(hits):
            first, last = int(hits[0]), int(hits[-1])
            visibility = float(np.mean(hand[first:last + 1]))
            hand_score = float(np.mean(right[first:last + 1]) + np.mean(left[first:last + 1]))
            leading = first / frames
            trailing = (frames - last - 1) / frames
        else:
            visibility = 0.0
            hand_score = 0.0
            leading = trailing = 1.0
        both = float(np.mean(right & left))
        word = row["word"].lower()
        index = {"gloss": word, "clip_path": str(video.resolve()), "landmark_path": str(pose.resolve()),
                 "signer_id": row["Participant ID"], "n_frames": frames, "hand_visibility": visibility}
        meta = {"word": word, "source_gloss": row["gloss"], "Video file": video_name,
                "split": row["split"], "both_hands_fraction": both, "low_quality": visibility < 0.5,
                "overall_visibility": overall, "leading_rest": leading, "trailing_rest": trailing}
        candidates.setdefault(word, []).append((frames, hand_score, video_name, index, meta))
    selected = {}
    for word, clips in candidates.items():
        median_frames = statistics.median(clip[0] for clip in clips)
        eligible = [clip for clip in clips if clip[0] >= 0.6 * median_frames] or clips
        best_hand_score = max(clip[1] for clip in eligible)
        eligible = [clip for clip in eligible if clip[1] >= 0.8 * best_hand_score] or eligible
        trajectories = {clip[2]: trajectory(clip[2])[0] for clip in clips}
        def rank(clip):
            total = sum(distance(trajectories[clip[2]], trajectories[other[2]])
                        for other in clips if other[2] != clip[2])
            return (total, -clip[1], abs(clip[0] - median_frames), clip[2])
        chosen = min(eligible, key=rank)
        selected[word] = (rank(chosen), chosen[3], chosen[4])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, columns, position in (("sign_index.csv", INDEX_COLUMNS, 1), ("sign_index_meta.csv", META_COLUMNS, 2)):
        with (out / filename).open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected[word][position] for word in sorted(selected))
    return selected


def main():
    print("Python:", sys.version)
    print("NumPy:", np.__version__)
    rows = read_subset()
    filenames = {row["Video file"] for row in rows}
    local = {path.name for path in (DATA / "videos").iterdir() if path.is_file()}
    print("subset rows:", len(rows), "video files:", len(local))
    print("subset videos missing locally:", sorted(filenames - local))
    print("local videos not in subset:", sorted(local - filenames))
    print("row/file count match:", len(rows) == len(local))
    glosses = [line.strip() for line in (ROOT / "gloss_list.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    counts = Counter(row["gloss"] for row in rows if row["Video file"] in local)
    print(f"{len(counts)} of {len(glosses)} glosses have at least one local clip")
    if counts:
        print("clips per gloss min, median, max:", min(counts.values()), statistics.median(counts.values()), max(counts.values()))
    print("signers:", sorted({row["Participant ID"] for row in rows if row["Video file"] in local}))
    print("30 random glosses (seed 0):", random.Random(0).sample(glosses, min(30, len(glosses))))
    selected = build_index(DATA)
    low = [word for word in sorted(selected) if selected[word][2]["low_quality"]]
    print("low_quality count:", len(low), "words:", low)


if __name__ == "__main__":
    main()
