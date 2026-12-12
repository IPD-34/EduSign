"""Checks on the extracted poses: clip count, shapes, NaN, missing hands. Prints only."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    with open(DATA / "test_sample.csv", newline="", encoding="utf-8") as f:
        videos = [r["Video file"] for r in csv.DictReader(f)]
    with open(DATA / "pose_stats.csv", newline="", encoding="utf-8") as f:
        stats = {r["video"]: r for r in csv.DictReader(f)}

    frames, tails, dtypes = [], set(), set()
    nan_clips, mismatched = 0, 0
    right, left, either, both, pose = [], [], [], [], []
    for v in videos:
        a = np.load(DATA / "poses" / (v[:-4] + ".npy"))
        frames.append(a.shape[0])
        tails.add(a.shape[1:])
        dtypes.add(str(a.dtype))
        nan_clips += bool(np.isnan(a).any())
        mismatched += stats[v]["header_frames"] != stats[v]["decoded_frames"]
        a = a[:int(stats[v]["decoded_frames"])]
        no_r = (a[:, 33:54] == 0).all(axis=(1, 2))
        no_l = (a[:, 54:75] == 0).all(axis=(1, 2))
        right.append(no_r.mean())
        left.append(no_l.mean())
        either.append((no_r | no_l).mean())
        both.append((no_r & no_l).mean())
        pose.append((a[:, 0:33] == 0).all(axis=(1, 2)).mean())

    print("clips:", len(videos))
    print(f"shapes: (frames, {', '.join(str(t) for t in tails)}) frames min={min(frames)} "
          f"median={int(np.median(frames))} max={max(frames)} dtype={dtypes}")
    print("clips with NaN:", nan_clips)
    print("clips where header frame count != decoded frames:", mismatched)
    print("average fraction of frames, per clip:")
    print(f"  right-hand slot empty {np.mean(right):.4f}")
    print(f"  left-hand slot empty  {np.mean(left):.4f}")
    print(f"  at least one empty    {np.mean(either):.4f}")
    print(f"  both empty            {np.mean(both):.4f}")
    print(f"  no body pose          {np.mean(pose):.4f}")


if __name__ == "__main__":
    main()
