"""Offline checks, no window: replay rows 1-3, cold-start times, sign_to_text edge cases."""
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np

import replay
from dataset_local import DATA
from live import NO_SIGN, format_answer, sign_to_text

# Same code as the scripts, with the window calls stubbed out.
COLD = {
    "replay.py": ("import sys, cv2; sys.path.insert(0, sys.argv[1]); import replay;"
                  "cv2.imshow = lambda *a: None; cv2.waitKey = lambda *a: ord('q');"
                  "sys.argv = ['replay.py', '1']; replay.main()", "inference time"),
    "live.py": ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import live;"
                "live.load_model(); print('model ready', flush=True);"
                "live.sign_to_text(np.load(sys.argv[2])); print('first prediction', flush=True)",
                "first prediction"),
}


def cold_start(code, marker, pose_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, "-u", "-c", code, str(DEMO), str(pose_path)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    marks = {}
    for line in process.stdout:
        if line.startswith("model ready") or line.startswith(marker):
            marks[line.split(":")[0].strip()] = time.perf_counter() - start
    if process.wait() != 0 or not any(k.startswith(marker) for k in marks):
        sys.exit(f"STOP: cold-start run failed, exit code {process.returncode}")
    return marks


def main():
    print("REPLAY LOGIC, rows 1-3")
    for number in (1, 2, 3):
        row, video_path, poses = replay.load_row(number)
        if number == 1:
            print("demo_words.csv columns:", list(row))
        frames = sum(1 for _ in replay.render(video_path, poses, skeleton_only=False))
        answer = format_answer(sign_to_text(poses))
        print(f"row {number}: true {row['word']} | top-5: {'  '.join(answer)} | rendered {frames}/{len(poses)} frames")

    print("\nCOLD START (new process; the disk cache is already warm)")
    _, _, poses = replay.load_row(1)
    pose_path = DATA / "poses" / (replay.load_row(1)[0]["video file"][:-4] + ".npy")
    for name, (code, marker) in COLD.items():
        marks = cold_start(code, marker, pose_path)
        print(f"{name}: " + ", ".join(f"{k} at {v:.1f}s" for k, v in marks.items()))

    print("\nEDGE CASES through sign_to_text (real landmarks except the all-zero array)")
    clips = [np.load(p) for p in sorted((DATA / "poses").glob("*.npy"))]
    everything = np.concatenate(clips[:12])
    with_hand = everything[everything[:, 33:75].any(axis=(1, 2))]
    without_hand = everything[~everything[:, 33:75].any(axis=(1, 2))]
    cases = [
        ("0 frames", everything[:0], True),
        ("3 frames with hands", with_hand[:3], False),
        ("3 frames without hands", without_hand[:3], True),
        ("400 frames", everything[:400], False),
        ("all-zero, 60 frames", np.zeros((60, 543, 2)), True),
    ]
    failed = 0
    for title, array, expect_no_sign in cases:
        answer = sign_to_text(array)
        ok = (answer == NO_SIGN) if expect_no_sign else (isinstance(answer, list) and len(answer) == 5)
        failed += not ok
        print(f"{title:<24} shape={array.shape} -> {'  '.join(format_answer(answer))}  [{'ok' if ok else 'FAIL'}]")
    if failed:
        sys.exit(f"STOP: {failed} edge cases failed")


if __name__ == "__main__":
    main()
