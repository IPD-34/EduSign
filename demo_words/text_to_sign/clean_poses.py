"""Remove pose arrays with no matching video or no frames."""

from pathlib import Path
import sys

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
VIDEOS = DATA / "videos"
POSES = DATA / "poses"


def main():
    print("Python", sys.version)
    print("numpy", np.__version__)
    video_stems = {path.stem for path in VIDEOS.iterdir() if path.is_file()} if VIDEOS.is_dir() else set()
    deleted = []
    for path in sorted(POSES.glob("*.npy")):
        remove = path.stem not in video_stems
        if not remove:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            remove = array.shape[0] == 0
            del array
        if remove:
            path.unlink()
            deleted.append(path.name)
    print("deleted:", len(deleted), deleted)
    print("remaining .npy count:", sum(1 for _ in POSES.glob("*.npy")))


if __name__ == "__main__":
    main()
