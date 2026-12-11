"""Flag trajectory outliers among the locally stored variants of each word."""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def trajectory(video):
    array = np.load(DATA / "poses" / (video[:-4] + ".npy"), mmap_mode="r", allow_pickle=False)
    if array.ndim != 3 or array.shape[1:] != (543, 2):
        raise ValueError(f"Invalid pose shape for {video}: {array.shape}")
    found = np.flatnonzero(np.any(array[:, 33:75] != 0, axis=(1, 2)))
    if not len(found):
        raise ValueError(f"No hand detection for {video}")
    segment = array[found[0]:found[-1] + 1, :33]
    shoulders = segment[:, [11, 12], :]
    width = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    valid_shoulders = np.all(np.any(shoulders != 0, axis=2), axis=1) & (width > 0)
    points = segment[:, [15, 16, 19, 20], :]
    normalized = np.zeros_like(points, dtype=float)
    valid = valid_shoulders[:, None] & np.any(points != 0, axis=2)
    np.divide(points - shoulders.mean(axis=1)[:, None, :], width[:, None, None],
              out=normalized, where=valid[:, :, None])
    resampled = np.empty((32, 4, 2))
    for point in range(4):
        good = np.flatnonzero(valid[:, point])
        if not len(good):
            raise ValueError(f"No usable pose point {point} for {video}")
        for axis in range(2):
            resampled[:, point, axis] = np.interp(np.linspace(0, len(segment) - 1, 32), good, normalized[good, point, axis])
    travels = [float(np.linalg.norm(np.diff(resampled[:, wrist], axis=0), axis=1).sum()) for wrist in (0, 1)]
    return resampled, len(segment), max(travels)


def distance(first, second):
    swapped = second[:, [1, 0, 3, 2], :].copy()
    swapped[:, :, 0] *= -1
    return min(float(np.linalg.norm(first - candidate, axis=2).mean()) for candidate in (second, swapped))


def main():
    print("Python:", sys.version)
    print("NumPy:", np.__version__)
    print("This heuristic finds outliers and cannot prove a sign is correct.")
    groups = defaultdict(list)
    for row in rows("subset.csv"):
        groups[row["word"]].append(row["Video file"])
    selected = {row["word"]: row["Video file"] for row in rows("sign_index_meta.csv")}
    results = []
    for word in sorted(groups):
        videos = groups[word]
        if len(videos) != 3 or len(set(videos)) != 3 or selected.get(word) not in videos:
            raise ValueError(f"Expected three distinct clips including the selected clip for {word}")
        metrics = {video: trajectory(video) for video in videos}
        chosen = selected[word]
        other = [video for video in videos if video != chosen]
        ds1 = distance(metrics[chosen][0], metrics[other[0]][0])
        ds2 = distance(metrics[chosen][0], metrics[other[1]][0])
        d12 = distance(metrics[other[0]][0], metrics[other[1]][0])
        mean = (ds1 + ds2) / 2
        ratio = mean / d12 if d12 else (float("inf") if mean else 0.0)
        results.append({"word": word, "selected_video": chosen, "active_frames": metrics[chosen][1],
                        "hand_travel": metrics[chosen][2], "selected_other_1": ds1, "selected_other_2": ds2,
                        "other_pair": d12, "ratio": ratio, "flagged": mean > 1.5 * d12})
    output = DATA / "audit_signs.csv"
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    flagged = sorted((r for r in results if r["flagged"]), key=lambda r: (-r["ratio"], r["word"]))
    print("flagged count:", len(flagged))
    for row in flagged:
        print(f"{row['word']}: ratio={row['ratio']:.4f} selected_distances=({row['selected_other_1']:.4f}, {row['selected_other_2']:.4f}) other_distance={row['other_pair']:.4f} active_frames={row['active_frames']} hand_travel={row['hand_travel']:.4f}")
    print("10 smallest selected hand travel:")
    for row in sorted(results, key=lambda r: (r["hand_travel"], r["word"]))[:10]:
        print(f"{row['word']}: active_frames={row['active_frames']} hand_travel={row['hand_travel']:.4f} ratio={row['ratio']:.4f}")
    ratios = [row["ratio"] for row in results]
    print(f"ratio min, median, max: {min(ratios):.4f}, {statistics.median(ratios):.4f}, {max(ratios):.4f}")


if __name__ == "__main__":
    main()
