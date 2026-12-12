"""Probe cameras 0-2: resolution, fps, brightness, Holistic detection rates. No image is kept."""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from extract_poses import extract_frame, make_holistic

N_FRAMES = 30


def probe(index):
    start = time.perf_counter()
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        print(f"camera {index}: does not open")
        return False
    opened = time.perf_counter() - start
    width, height = (int(camera.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"camera {index}: {width}x{height}, {camera.get(cv2.CAP_PROP_FPS):.1f} fps reported, "
          f"opened in {opened:.1f}s")

    frames = []
    start = time.perf_counter()
    while len(frames) < N_FRAMES:
        ok, image = camera.read()
        if not ok:
            break
        frames.append(image)
    elapsed = time.perf_counter() - start
    camera.release()
    if not frames:
        print("  no frames could be read")
        return True

    brightness = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for f in frames])
    with make_holistic() as holistic:
        found = np.array([extract_frame(holistic.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                          for f in frames])
    count = len(frames)
    del frames
    share = {name: found[:, a:b].any(axis=(1, 2)).mean()
             for name, a, b in (("pose", 0, 33), ("right hand", 33, 54), ("left hand", 54, 75))}
    del found
    print(f"  {count}/{N_FRAMES} frames, measured {count / elapsed:.1f} fps, "
          f"mean brightness {brightness:.1f} (0-255)")
    print("  fraction of frames found: " + ", ".join(f"{k} {v:.2f}" for k, v in share.items()))
    return True


if __name__ == "__main__":
    opened = [probe(i) for i in range(3)]
    if not any(opened):
        print("no camera opened")
