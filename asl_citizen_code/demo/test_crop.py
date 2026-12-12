"""20 test clips padded to 16:9 with black bars, run through live.py's capture path (with its crop)."""
import collections
import multiprocessing
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from dataset_local import DATA, LocalASLCitizen
from gate_g3 import top1
from live import SPACE, capture_loop, center_crop, sign_to_text

N, SEED, WORKERS = 20, 42, 4


def size_of(path):
    video = cv2.VideoCapture(str(path))
    return int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))


def pad_to_16_9(image):
    height, width = image.shape[:2]
    extra = max(0, round(height * 16 / 9) - width)
    return cv2.copyMakeBorder(image, 0, 0, extra // 2, extra - extra // 2, cv2.BORDER_CONSTANT, value=0)


def run_clip(job):
    video, pose_path = job
    path = DATA / "videos_test" / video
    source = cv2.VideoCapture(str(path))
    sizes = []

    def read():
        ok, image = source.read()
        if ok:
            image = pad_to_16_9(image)
            if not sizes:
                sizes.extend([image.shape[1::-1], center_crop(image).shape[1::-1]])
        return ok, image

    keys = iter([SPACE])
    result = capture_loop(read, lambda: next(keys, -1), lambda image, status: None, once=True)
    return {"source": size_of(path), "padded": sizes[0], "cropped": sizes[1],
            "batch": top1(sign_to_text(np.load(pose_path))), "live": top1(result["top5"])}


def init_worker():
    torch.set_num_threads(1)


def main():
    everything = collections.Counter(size_of(p) for p in (DATA / "videos_test").glob("*.mp4"))
    print("width x height of data/videos_test:")
    for (w, h), count in everything.most_common():
        print(f"  {w}x{h} (aspect {w / h:.3f}): {count}")

    ds = LocalASLCitizen()
    picked = np.random.default_rng(SEED).choice(len(ds), N, replace=False)
    with multiprocessing.Pool(WORKERS, initializer=init_worker) as pool:
        results = pool.map(run_clip, [(ds.video_info[i][1], ds.pose_paths[i]) for i in picked])

    print(f"\n{N} random clips (seed {SEED}), padded to 16:9, then cropped by live.py:")
    for source in sorted({r["source"] for r in results}):
        group = [r for r in results if r["source"] == source]
        print(f"  source {source} -> padded {group[0]['padded']} -> cropped {group[0]['cropped']}: "
              f"same top-1 {sum(r['live'] == r['batch'] for r in group)}/{len(group)}")
    for r in results:
        if r["live"] != r["batch"]:
            print(f"  changed: batch={r['batch']} cropped={r['live']} source={r['source']}")
    print(f"same top-1 as batch: {sum(r['live'] == r['batch'] for r in results)}/{N}")


if __name__ == "__main__":
    main()
