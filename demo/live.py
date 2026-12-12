"""Webcam sign recognition.

    python demo/live.py [--camera 0] [--signer NAME --target WORD]

SPACE starts and stops a recording, q or Esc quits. Every frame is centre-cropped to 4:3, the
dominant aspect ratio of the test clips. The preview is mirrored for display only; the model gets
unmirrored frames. A worker thread runs MediaPipe Holistic on the recorded frames, one fresh
Holistic per recording as in extraction, so no frame is skipped when Holistic is slower than the
camera.

With --signer and --target, every attempt is appended to data/g4_log.csv, numbered by run.
"""
import argparse
import csv
import datetime
import queue
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from dataset_local import DATA, preprocess
from extract_poses import extract_frame, make_holistic
from model_local import build_model, load_gloss_list

MAX_BUFFER = 234
WARMUP_FRAMES = 15
ASPECT = 4 / 3  # width / height of most test clips (640x480)
NO_SIGN = "no sign detected"
G4_LOG = DATA / "g4_log.csv"
G4_COLUMNS = ["run", "signer", "target", "top1_hit", "top5_hit", "seconds_wait", "timestamp", "source"]
SPACE, ESC = 32, 27
WINDOW = "sign to text"
_loaded = None


def load_model():
    global _loaded
    if _loaded is None:
        _loaded = (build_model(), load_gloss_list())
    return _loaded


def has_hand(landmarks_array):
    return bool(np.any(landmarks_array[:, 33:75]))


def sign_to_text(landmarks_array):
    """(frames, 543, 2) landmarks -> list of 5 (word, softmax score), best first.

    Returns NO_SIGN instead when no frame has a hand (including when there are no frames).
    """
    if not has_hand(landmarks_array):
        return NO_SIGN
    model, glosses = load_model()
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(landmarks_array).unsqueeze(0)), dim=1)[0]
    order = torch.argsort(probs, descending=True)[:5]
    return [(glosses[i], float(probs[i])) for i in order.tolist()]


def format_answer(top5):
    """Overlay lines: rank and word only (the softmax scores are saturated)."""
    if top5 == NO_SIGN:
        return [NO_SIGN]
    return [f"{i}. {word}" for i, (word, _) in enumerate(top5, 1)]


def center_crop(image):
    """The largest centred ASPECT region of the frame."""
    height, width = image.shape[:2]
    crop_width = round(height * ASPECT)
    if width > crop_width:
        x = (width - crop_width) // 2
        return image[:, x:x + crop_width]
    crop_height = round(width / ASPECT)
    if height > crop_height:
        y = (height - crop_height) // 2
        return image[y:y + crop_height]
    return image


def log_attempt(signer, target, top5, seconds, path=G4_LOG, source="live"):
    """Append every attempt. run = earlier attempts for the same (signer, target) + 1.

    NO_SIGN counts as a miss. The header is written when the file is missing or empty.
    """
    earlier = 0
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, fieldnames=G4_COLUMNS):
                if row["run"] != "run" and row["signer"].casefold() == signer.casefold() \
                        and row["target"] == target:
                    earlier += 1
    run = earlier + 1
    words = [] if top5 == NO_SIGN else [word for word, _ in top5]
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=G4_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({"run": run, "signer": signer, "target": target,
                         "top1_hit": int(words[:1] == [target]), "top5_hit": int(target in words),
                         "seconds_wait": f"{seconds:.2f}",
                         "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                         "source": source})
    print(f"G4: logged run {run} for ({signer}, {target})")
    return run


class Recording:
    """Frames go in; a worker thread turns each one into (543, 2) landmarks, in order."""

    def __init__(self):
        self.queue = queue.Queue()
        self.landmarks = []
        self.count = 0
        self.error = None
        self.started_at = time.perf_counter()
        self.stopped_at = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        try:
            with make_holistic() as holistic:
                while (image := self.queue.get()) is not None:
                    results = holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    self.landmarks.append(extract_frame(results))
        except BaseException as e:
            self.error = e

    def add(self, image):
        self.queue.put(image)
        self.count += 1

    def stop(self):
        self.stopped_at = time.perf_counter()
        self.queue.put(None)

    def done(self):
        return not self.thread.is_alive()

    def result(self):
        """Waits for the worker. Returns the answer, the landmarks and the seconds since stop."""
        self.thread.join()
        if self.error:
            raise self.error
        landmarks = np.array(self.landmarks) if self.landmarks else np.zeros((0, 543, 2))
        top5 = sign_to_text(landmarks)
        return {"top5": top5, "landmarks": landmarks,
                "seconds": time.perf_counter() - self.stopped_at}


def capture_loop(read, read_key, show, once=False, max_frames=MAX_BUFFER, on_result=None):
    """The capture path, for a webcam or a video file.

    read() -> (ok, BGR frame); read_key() -> key code; show(frame, status lines).
    once=True returns the first recording's result, and treats the end of input as "stop".
    on_result(result) is called once for every finished recording.
    """
    recording, answer = None, ["SPACE: start / stop    q: quit"]
    while True:
        ok, image = read()
        if not ok:
            if not once:
                raise RuntimeError("camera read failed")
            if recording is None:
                return None
            if recording.stopped_at is None:
                recording.stop()
            result = recording.result()
            if on_result:
                on_result(result)
            return result
        image = center_crop(image)

        key = read_key()
        if key in (ord("q"), ESC):
            return None
        if key == SPACE:
            if recording is None:
                recording = Recording()
            elif recording.stopped_at is None:
                recording.stop()

        if recording is not None and recording.stopped_at is None:
            recording.add(image)
            if recording.count >= max_frames:
                recording.stop()

        if recording is not None and recording.stopped_at is not None and recording.done():
            result = recording.result()
            seconds = recording.stopped_at - recording.started_at
            print(f"\nrecorded {recording.count} frames in {seconds:.1f}s "
                  f"({recording.count / max(seconds, 1e-9):.1f} fps)")
            print(f"stop to answer: {result['seconds']:.2f}s")
            answer = format_answer(result["top5"])
            print("\n".join(answer))
            if on_result:
                on_result(result)
            recording = None
            if once:
                return result

        if recording is None:
            status = answer
        elif recording.stopped_at is None:
            status = [f"RECORDING {recording.count}/{max_frames}"]
        else:
            status = [f"Analysing... {int(time.perf_counter() - recording.stopped_at)} s"]
        show(image, status)


def show_mirrored(image, status):
    preview = cv2.flip(image, 1)  # a new array: the recorded frame stays unmirrored
    for i, text in enumerate(status):
        org = (10, 30 + 30 * i)
        cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, preview)


def warm_up(camera):
    """Discard the camera's first frames. SPACE is not acted on until this returns."""
    for _ in range(WARMUP_FRAMES):
        ok, image = camera.read()
        if not ok:
            raise RuntimeError("camera read failed")
        show_mirrored(center_crop(image), ["Camera warming up..."])
        cv2.waitKey(1)  # draws the window; any key pressed now is dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--signer", help="name for the G4 log (use with --target)")
    parser.add_argument("--target", help="the word being signed (use with --signer)")
    args = parser.parse_args()

    on_result = None
    if args.signer or args.target:
        if not (args.signer and args.signer.strip() and args.target):
            sys.exit("--signer and --target must be given together")
        signer, target = args.signer.strip(), args.target.strip().upper()
        if target not in load_gloss_list():
            sys.exit(f"{target!r} is not in data/gloss_list.txt")

        def on_result(result):
            log_attempt(signer, target, result["top5"], result["seconds"])

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(f"cannot open camera {args.camera}")
    width, height = (int(camera.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"camera {args.camera}: {width}x{height} at {camera.get(cv2.CAP_PROP_FPS):.1f} fps (reported)")
    cropped = center_crop(np.empty((height, width), dtype=np.uint8)).shape
    print(f"centre-cropped to {cropped[1]}x{cropped[0]}")
    load_model()
    try:
        warm_up(camera)
        capture_loop(camera.read, lambda: cv2.waitKey(1) & 0xFF, show_mirrored, on_result=on_result)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
