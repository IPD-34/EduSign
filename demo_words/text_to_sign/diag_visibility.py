"""Read-only diagnostic of hand and pose visibility in local clips."""

import csv
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest


DATA = Path(__file__).resolve().parent / "data"
METRICS = ("overall", "active", "leading_rest", "trailing_rest", "pose_visibility")


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def describe(rows, title):
    print(f"{title}: {len(rows)} clips")
    for name in METRICS:
        values = [row[name] for row in rows]
        print(f"  {name}: median={statistics.median(values):.6f} min={min(values):.6f}")


def main():
    print("Python:", sys.version)
    print("NumPy:", np.__version__)
    print("pytest:", pytest.__version__)
    subset = read_csv("subset.csv")
    index = read_csv("sign_index.csv")
    clips = {}
    for row in subset:
        name = row["Video file"]
        clip = (DATA / "videos" / name).resolve()
        pose = DATA / "poses" / (name[:-4] + ".npy")
        array = np.load(pose, mmap_mode="r", allow_pickle=False)
        if array.ndim != 3 or array.shape[1:] != (543, 2) or not array.shape[0]:
            raise ValueError(f"Invalid pose shape for {name}: {array.shape}")
        hand = np.any(array[:, 33:75, :] != 0, axis=(1, 2))
        body = np.any(array[:, :33, :] != 0, axis=(1, 2))
        frames = len(hand)
        hits = np.flatnonzero(hand)
        first, last = (int(hits[0]), int(hits[-1])) if len(hits) else (None, None)
        clips[clip] = {"n_frames": frames, "first": first, "last": last,
                       "overall": float(hand.mean()),
                       "active": float(hand[first:last + 1].mean()) if len(hits) else 0.0,
                       "leading_rest": first / frames if len(hits) else 1.0,
                       "trailing_rest": (frames - last - 1) / frames if len(hits) else 1.0,
                       "pose_visibility": float(body.mean())}
    selected = []
    for row in index:
        values = clips[Path(row["clip_path"]).resolve()].copy()
        values["gloss"] = row["gloss"]
        values["indexed_visibility"] = float(row["hand_visibility"])
        selected.append(values)
    low = [row for row in selected if row["indexed_visibility"] < 0.5]
    print("subset clips processed:", len(subset))
    print("No-hand convention: first/last=None, active=0, leading/trailing rest=1")
    describe(selected, "Selected")
    describe(low, "Selected below 0.5 indexed visibility")
    for threshold in (0.5, 0.7, 0.9):
        print(f"selected active below {threshold}: {sum(row['active'] < threshold for row in selected)}")
    print("10 selected clips with lowest active:")
    for row in sorted(selected, key=lambda item: (item["active"], item["gloss"]))[:10]:
        print(f"{row['gloss']} n_frames={row['n_frames']} overall={row['overall']:.6f} "
              f"active={row['active']:.6f} leading_rest={row['leading_rest']:.6f} "
              f"trailing_rest={row['trailing_rest']:.6f}")


if __name__ == "__main__":
    main()
