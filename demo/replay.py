"""Replay a clip from data/demo_words.csv with its landmarks, then show the model's answer.

    python demo/replay.py 3                    # row 3 of demo_words.csv (1 = most confident)
    python demo/replay.py 3 --skeleton-only    # landmarks on black, video hidden

q or Esc closes; r replays.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import mediapipe as mp
import numpy as np

from dataset_local import DATA
from live import ESC, format_answer, load_model, sign_to_text

WINDOW = "replay"
holistic = mp.solutions.holistic
# (first index in the 543-point layout, number of points, connections, BGR colour)
PARTS = [
    (75, 468, holistic.FACEMESH_CONTOURS, (160, 160, 160)),
    (0, 33, holistic.POSE_CONNECTIONS, (0, 200, 0)),
    (33, 21, holistic.HAND_CONNECTIONS, (0, 140, 255)),   # right hand
    (54, 21, holistic.HAND_CONNECTIONS, (255, 120, 0)),   # left hand
]


MARGIN = 0.10


def fit_view(poses, width, height):
    """(scale, source centre, target centre) that fits the whole clip's body and hands.

    Bounds are the min/max over all frames of every detected upper-body point (pose 0-16: head,
    shoulders, elbows, wrists; no hips, knees, ankles or feet) and hand point (33-74), in pixels
    of the original frame. The scale is uniform and leaves MARGIN on each side.
    Returns None when nothing was detected.
    """
    fitted = np.r_[0:17, 33:75]
    points = poses[:, fitted] * (width, height)
    detected = (poses[:, fitted] != 0).any(axis=-1)
    if not detected.any():
        return None
    low, high = points[detected].min(axis=0), points[detected].max(axis=0)
    size = np.maximum(high - low, 1e-6)
    scale = min((1 - 2 * MARGIN) * width / size[0], (1 - 2 * MARGIN) * height / size[1])
    return scale, (low + high) / 2, np.array([width, height]) / 2


def draw_skeleton(canvas, landmarks, view=None):
    height, width = canvas.shape[:2]
    scale, source, target = view if view else (1.0, 0.0, 0.0)
    for start, n, connections, colour in PARTS:
        points = landmarks[start:start + n]
        if not points.any():  # part not detected in this frame
            continue
        pixels = ((points * (width, height) - source) * scale + target).astype(int).tolist()
        for a, b in connections:
            cv2.line(canvas, pixels[a], pixels[b], colour, 1 if n == 468 else 2, cv2.LINE_AA)
        if n == 21:
            for p in pixels:
                cv2.circle(canvas, p, 3, colour, -1, cv2.LINE_AA)


def put_lines(canvas, lines):
    for i, text in enumerate(lines):
        org = (10, 30 + 30 * i)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def render(video_path, poses, skeleton_only):
    """Yields (frame with skeleton, delay in ms)."""
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        sys.exit(f"cannot open {video_path}")
    delay = max(1, round(1000 / (video.get(cv2.CAP_PROP_FPS) or 30)))
    view = None
    for landmarks in poses:
        ok, image = video.read()
        if not ok:
            break
        if skeleton_only and view is None:
            view = fit_view(poses, image.shape[1], image.shape[0])
        canvas = np.zeros_like(image) if skeleton_only else image
        draw_skeleton(canvas, landmarks, view)
        yield canvas, delay
    video.release()


def load_row(number):
    """Row `number` (from 1) of demo_words.csv, its video path and its saved landmarks."""
    with open(DATA / "demo_words.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not 1 <= number <= len(rows):
        sys.exit(f"number must be 1..{len(rows)}")
    row = rows[number - 1]
    video_path = DATA / "videos_test" / row["video file"]
    poses = np.load(DATA / "poses" / (row["video file"][:-4] + ".npy"))
    return row, video_path, poses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int, help="row number in data/demo_words.csv, from 1")
    parser.add_argument("--skeleton-only", action="store_true")
    args = parser.parse_args()

    row, video_path, poses = load_row(args.number)

    load_model()
    start = time.perf_counter()
    top5 = sign_to_text(poses)
    elapsed = time.perf_counter() - start

    lines = [f"true: {row['word']}"] + format_answer(top5)
    print("\n".join(lines))
    print(f"inference time: {1000 * elapsed:.0f} ms (preprocess + model, from saved landmarks)")

    while True:
        last = None
        for canvas, delay in render(video_path, poses, args.skeleton_only):
            last = canvas
            cv2.imshow(WINDOW, canvas)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), ESC):
                cv2.destroyAllWindows()
                return
        put_lines(last, lines)
        cv2.imshow(WINDOW, last)
        key = -1
        while key not in (ord("q"), ESC, ord("r")):
            key = cv2.waitKey(50) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # window closed
                return
        if key != ord("r"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
