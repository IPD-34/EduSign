"""Gate G3: 100 of the 300 clips through live.py's capture loop, top-1 compared with the batch run."""
import multiprocessing
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import cv2
import numpy as np
import torch

from dataset_local import DATA, LocalASLCitizen
from live import NO_SIGN, SPACE, capture_loop, sign_to_text

N, SEED, WORKERS, THRESHOLD = 100, 42, 6, 0.95
OUT = DEMO / "results_gate_g3.txt"


def top1(answer):
    return NO_SIGN if answer == NO_SIGN else answer[0][0]


def run_clip(job):
    video, pose_path, gloss = job
    saved = np.load(pose_path)
    batch = top1(sign_to_text(saved))

    source = cv2.VideoCapture(str(DATA / "videos_test" / video))
    keys = iter([SPACE])  # press SPACE on the first frame; end of file stops the recording
    result = capture_loop(source.read, lambda: next(keys, -1), lambda image, status: None, once=True)
    source.release()

    live = top1(result["top5"])
    size = (int(cv2.VideoCapture(str(DATA / "videos_test" / video)).get(cv2.CAP_PROP_FRAME_WIDTH)))
    landmarks = result["landmarks"]
    return {"video": video, "true": gloss, "batch": batch, "live": live,
            "identical": np.array_equal(landmarks, saved), "width": size,
            "frames": (len(landmarks), len(saved))}


def init_worker():
    torch.set_num_threads(1)


def main():
    ds = LocalASLCitizen()
    picked = np.random.default_rng(SEED).choice(len(ds), N, replace=False)
    jobs = [(ds.video_info[i][1], ds.pose_paths[i], ds.video_info[i][2].strip()) for i in picked]

    start = time.time()
    results = []
    with multiprocessing.Pool(WORKERS, initializer=init_worker) as pool:
        for r in pool.imap_unordered(run_clip, jobs):
            results.append(r)
            if len(results) % 20 == 0:
                print(f"{len(results)}/{N} {time.time() - start:.0f}s", flush=True)

    match = sum(r["live"] == r["batch"] for r in results)
    lines = [
        f"clips: {len(results)} (random, seed {SEED})",
        f"top-1 match, capture path vs batch: {match}/{N} = {100 * match / N:.1f}%",
        f"top-1 correct: capture path {sum(r['live'] == r['true'] for r in results)}/{N}, "
        f"batch {sum(r['batch'] == r['true'] for r in results)}/{N}",
        f"landmarks identical to saved poses: {sum(r['identical'] for r in results)}/{N}",
    ]
    for width in sorted({r["width"] for r in results}):
        group = [r for r in results if r["width"] == width]
        lines.append(f"source width {width}: match {sum(r['live'] == r['batch'] for r in group)}/{len(group)}")
    for r in results:
        if r["live"] != r["batch"]:
            lines.append(f"mismatch: true={r['true']} batch={r['batch']} live={r['live']} frames={r['frames']}")
    lines.append("GATE G3: " + ("PASS" if match >= THRESHOLD * N else "FAIL (below 95%)"))
    print("\n".join(lines))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if match < THRESHOLD * N:
        sys.exit(1)


if __name__ == "__main__":
    main()
