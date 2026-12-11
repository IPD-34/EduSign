"""Step 5: MediaPipe Holistic keypoints for the sampled test clips.

extract() is the per-video logic of ST-GCN/pose.py (copied, since importing that file runs it):
one Holistic per video, an array of (header frame count, 543, 2) zeros, and the layout
pose 0:33, right hand 33:54, left hand 54:75, face 75:543.

    python demo/extract_poses.py --limit 5     # time 5 clips, one process
    python demo/extract_poses.py --workers 6   # all clips
"""
import argparse
import csv
import multiprocessing as mp_proc
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
VIDEOS = DATA / "videos"
POSES = DATA / "poses"
mp_holistic = mp.solutions.holistic


def make_holistic():
    return mp_holistic.Holistic(
        static_image_mode=False, min_detection_confidence=0.5)


def extract_frame(holistic_results):
    """One frame's Holistic results as (543, 2); parts that were not detected stay zero."""
    results = holistic_results
    frame = np.zeros((543, 2))

    for i in range(33):
        if results.pose_landmarks:
            frame[i][0] = results.pose_landmarks.landmark[i].x
            frame[i][1] = results.pose_landmarks.landmark[i].y

    j = 33
    for i in range(21):
        if results.right_hand_landmarks:
            frame[i+j][0] = results.right_hand_landmarks.landmark[i].x
            frame[i+j][1] = results.right_hand_landmarks.landmark[i].y

    j = 54
    for i in range(21):
        if results.left_hand_landmarks:
            frame[i+j][0] = results.left_hand_landmarks.landmark[i].x
            frame[i+j][1] = results.left_hand_landmarks.landmark[i].y

    j = 75
    for i in range(468):
        if results.face_landmarks:
            frame[i+j][0] = results.face_landmarks.landmark[i].x
            frame[i+j][1] = results.face_landmarks.landmark[i].y
    return frame


def extract(f):
    with make_holistic() as holistic:

        video = cv2.VideoCapture(f)
        total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)

        feature = np.zeros((int(total_frames), 543, 2))
        count = 0
        success = 1

        while success:
            success, image = video.read()
            if success:
                results = holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                feature[count] = extract_frame(results)
                count += 1
        video.release()
    return feature, count


def process(video_name):
    start = time.time()
    feature, decoded = extract(str(VIDEOS / video_name))
    np.save(POSES / (video_name[:-4] + ".npy"), feature)
    return {"video": video_name, "header_frames": len(feature), "decoded_frames": decoded,
            "seconds": round(time.time() - start, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    with open(DATA / "subset.csv", newline="", encoding="utf-8") as f:
        videos = [r["Video file"] for r in csv.DictReader(f)]
    available = [video for video in videos if (VIDEOS / video).is_file()]
    print(f"missing videos: {len(videos) - len(available)} dropped", flush=True)
    videos = available
    remaining = [video for video in videos if not (POSES / (video[:-4] + ".npy")).exists()]
    print(f"already extracted: {len(videos) - len(remaining)} skipped", flush=True)
    videos = remaining
    if not videos:
        return
    videos = videos[:args.limit]
    POSES.mkdir(parents=True, exist_ok=True)

    start = time.time()
    results = []
    pool = mp_proc.Pool(args.workers) if args.workers > 1 else None
    for r in (pool.imap_unordered(process, videos) if pool else map(process, videos)):
        results.append(r)
        if args.limit or len(results) % 25 == 0:
            print(f"{len(results)}/{len(videos)} {r} elapsed {time.time() - start:.0f}s", flush=True)
    if pool:
        pool.close()
        pool.join()
    total = time.time() - start
    print(f"clips={len(results)} workers={args.workers} total={total:.1f}s "
          f"wall per clip={total / len(results):.2f}s "
          f"processing per clip={sum(r['seconds'] for r in results) / len(results):.2f}s")

    if not args.limit:
        with open(DATA / "pose_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(sorted(results, key=lambda r: r["video"]))


if __name__ == "__main__":
    main()
