"""Webcam sign recognition, v2: explicit session loop and calibrated confidence.

    python demo/live_v2.py [--camera 0] [--signer NAME --target WORD] [--skeleton-only] [--quality-gate] [--mirror]

States: READY -> SPACE starts recording -> SPACE stops ("Analysing...") -> the result is shown and the
loop returns to READY by itself. q or Esc exits from any state. The 15-frame warm-up runs once at start.

If demo/calibration.json exists: logits are divided by its temperature before the softmax, the
calibrated confidence is shown and below conf_threshold "Unsure" replaces the top-1 highlight.
Only with --quality-gate, a recording whose hand coverage (share of frames with a hand) is below min_coverage shows
"Hands lost - please retry" with the top-5 labelled low quality. Without it, v2 behaves like live.py.
--skeleton-only hides the camera picture and draws the landmarks found so far (they lag the camera).
With --signer and --target every attempt is appended to data/g4_log.csv.
Only with --mirror (opt-in): the logits are the mean of those for the landmarks and for their mirror image (mirror_tta.mirror),
and the calibration is demo/calibration_mirror.json; without that file the script stops.
"""
import argparse
import csv
import datetime
import json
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
G4_COLUMNS = ["run", "signer", "target", "top1_hit", "top5_hit", "seconds_wait", "timestamp", "source",
              "coverage", "calibrated_conf"]
CALIBRATION = Path(__file__).with_name("calibration.json")
MIRROR_CALIBRATION = Path(__file__).with_name("calibration_mirror.json")     # for --mirror only
WHITE, GREEN, YELLOW, RED, ORANGE = (255, 255, 255), (0, 255, 0), (0, 255, 255), (0, 0, 255), (0, 165, 255)
READY, RECORDING, ANALYSING = "READY", "RECORDING", "ANALYSING"
SPACE, ESC = 32, 27
WINDOW = "sign to text v2"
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


def load_calibration(path=CALIBRATION):
    """The calibration dict, or None when the file is missing (then v2 behaves like live.py)."""
    if not path.exists():
        return None
    values = json.loads(path.read_text(encoding="utf-8"))
    return {key: float(values[key]) for key in ("temperature", "min_coverage", "conf_threshold")}


def hand_coverage(landmarks_array):
    """Share of frames in which at least one hand was detected."""
    if len(landmarks_array) == 0:
        return 0.0
    return float(landmarks_array[:, 33:75].any(axis=(1, 2)).mean())


def sign_logits(landmarks_array, mirror=False):
    """(1, classes) logits; with mirror, the mean of the original and the mirrored landmarks' logits."""
    model, _ = load_model()
    with torch.no_grad():
        logits = model(preprocess(landmarks_array).unsqueeze(0))
        if mirror:
            from mirror_tta import mirror as mirror_landmarks
            logits = (logits + model(preprocess(mirror_landmarks(landmarks_array)).unsqueeze(0))) / 2
    return logits


def sign_scores(landmarks_array, temperature=1.0, mirror=False):
    """NO_SIGN, or the top-5 as (word, softmax(logits / temperature)); at 1.0 this is sign_to_text."""
    if not has_hand(landmarks_array):
        return NO_SIGN
    _, glosses = load_model()
    probs = torch.softmax(sign_logits(landmarks_array, mirror) / temperature, dim=1)[0]
    order = torch.argsort(probs, descending=True)[:5]
    return [(glosses[i], float(probs[i])) for i in order.tolist()]


def answer_lines(result, calibration, quality_gate=False):
    """[(text, colour)] for the screen and the console."""
    top5 = result["top5"]
    if top5 == NO_SIGN:
        return [(NO_SIGN, WHITE)]
    if calibration is None:
        return [(line, WHITE) for line in format_answer(top5)]
    low_quality = quality_gate and result["coverage"] < calibration["min_coverage"]
    unsure = result["conf"] < calibration["conf_threshold"]
    lines = []
    if low_quality:
        lines += [("Hands lost - please retry", RED), ("top-5 (low quality):", ORANGE)]
    elif unsure:
        lines.append(("Unsure", YELLOW))
    for i, (word, prob) in enumerate(top5, 1):
        highlight = i == 1 and not low_quality and not unsure
        lines.append((f"{i}. {word}  {100 * prob:.0f}%", GREEN if highlight else WHITE))
    return lines


def ensure_columns(path):
    """An older log without the newest columns gets them added (empty) at the end; nothing else changes."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] == G4_COLUMNS:
        return
    if rows[0] != G4_COLUMNS[:len(rows[0])]:
        sys.exit(f"{path} has an unexpected header {rows[0]}; not touching it")
    padded = [G4_COLUMNS] + [row + [""] * (len(G4_COLUMNS) - len(row)) for row in rows[1:]]
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(padded)
    temporary.replace(path)


def log_attempt(signer, target, top5, seconds, path=G4_LOG, source="live", coverage=None, conf=None):
    """Append every attempt. run = earlier attempts for the same (signer, target) + 1.

    NO_SIGN counts as a miss. The header is written when the file is missing or empty.
    """
    earlier = 0
    if path.exists() and path.stat().st_size > 0:
        ensure_columns(path)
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
                         "source": source,
                         "coverage": "" if coverage is None else f"{coverage:.3f}",
                         "calibrated_conf": "" if conf is None else f"{conf:.4f}"})
    print(f"G4: logged run {run} for ({signer}, {target})")
    return run


class Recording:
    """Frames go in; a worker thread turns each one into (543, 2) landmarks, in order."""

    def __init__(self, calibration=None, mirror=False):
        self.mirror = mirror
        self.temperature = calibration["temperature"] if calibration else 1.0
        self.queue = queue.Queue()
        self.landmarks = []
        self.count = 0
        self.error = None
        self.cancelled = False
        self.started_at = time.perf_counter()
        self.stopped_at = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        try:
            with make_holistic() as holistic:
                while (image := self.queue.get()) is not None:
                    if self.cancelled:
                        break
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

    def cancel(self):
        """Quit from any state: stop the worker without waiting for the backlog."""
        self.cancelled = True
        self.queue.put(None)
        self.thread.join(timeout=5)

    def done(self):
        return not self.thread.is_alive()

    def result(self):
        """Waits for the worker. Returns the answer, landmarks, coverage, confidence, seconds since stop."""
        self.thread.join()
        if self.error:
            raise self.error
        landmarks = np.array(self.landmarks) if self.landmarks else np.zeros((0, 543, 2))
        top5 = sign_scores(landmarks, self.temperature, self.mirror)
        return {"top5": top5, "landmarks": landmarks, "coverage": hand_coverage(landmarks),
                "conf": None if top5 == NO_SIGN else top5[0][1],
                "seconds": time.perf_counter() - self.stopped_at}


def capture_loop(read, read_key, show, once=False, max_frames=MAX_BUFFER, on_result=None, calibration=None,
                 quality_gate=False, mirror=False):
    """The capture path, for a webcam or a video file.

    read() -> (ok, BGR frame); read_key() -> key code; show(frame, [(text, colour)], latest landmarks).
    once=True returns the first recording's result, and treats the end of input as "stop".
    on_result(result) is called once for every finished recording.
    """
    state, recording = READY, None
    answer = [("SPACE: start / stop    q: quit", WHITE)]
    try:
        while True:
            ok, image = read()
            if not ok:
                if not once:
                    raise RuntimeError("camera read failed")
                if state == READY:
                    return None
                if state == RECORDING:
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
                if state == READY:
                    recording, state = Recording(calibration, mirror), RECORDING
                elif state == RECORDING:
                    recording.stop()
                    state = ANALYSING            # SPACE is ignored while analysing

            if state == RECORDING:
                recording.add(image)
                if recording.count >= max_frames:
                    recording.stop()
                    state = ANALYSING

            if state == ANALYSING and recording.done():
                result = recording.result()
                seconds = recording.stopped_at - recording.started_at
                print(f"\nrecorded {recording.count} frames in {seconds:.1f}s "
                      f"({recording.count / max(seconds, 1e-9):.1f} fps), hand coverage {result['coverage']:.2f}")
                print(f"stop to answer: {result['seconds']:.2f}s")
                answer = answer_lines(result, calibration, quality_gate)
                print("\n".join(text for text, _ in answer))
                if on_result:
                    on_result(result)
                recording, state = None, READY   # back to READY by itself
                if once:
                    return result

            if state == READY:
                status = answer
            elif state == RECORDING:
                status = [(f"RECORDING {recording.count}/{max_frames}", RED)]
            else:
                status = [(f"Analysing... {int(time.perf_counter() - recording.stopped_at)} s", WHITE)]
            latest = recording.landmarks[-1] if recording is not None and recording.landmarks else None
            show(image, status, latest)
    finally:
        if recording is not None:
            recording.cancel()


def show_mirrored(image, status, landmarks=None, skeleton_only=False):
    """Display only: the frame the model gets stays unmirrored."""
    canvas = np.zeros_like(image) if skeleton_only else image
    if skeleton_only and landmarks is not None:
        from replay import draw_skeleton
        draw_skeleton(canvas, landmarks)
    preview = cv2.flip(canvas, 1)
    for i, line in enumerate(status):
        text, colour = (line, WHITE) if isinstance(line, str) else line
        org = (10, 30 + 30 * i)
        cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, preview)


def warm_up(camera, skeleton_only=False):
    """Discard the camera's first frames, once at start. Returns False if q was pressed."""
    for _ in range(WARMUP_FRAMES):
        ok, image = camera.read()
        if not ok:
            raise RuntimeError("camera read failed")
        show_mirrored(center_crop(image), [("Camera warming up...", WHITE)], None, skeleton_only)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ESC):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--signer", help="name for the G4 log (use with --target)")
    parser.add_argument("--target", help="the word being signed (use with --signer)")
    parser.add_argument("--skeleton-only", action="store_true", help="hide the camera picture, draw landmarks")
    parser.add_argument("--quality-gate", action="store_true",
                        help="flag recordings with too few hand frames as low quality (off by default)")
    parser.add_argument("--mirror", action="store_true",
                        help="average the logits with those of the mirrored landmarks, using the mirror calibration (off by default)")
    args = parser.parse_args()

    on_result = None
    if args.signer or args.target:
        if not (args.signer and args.signer.strip() and args.target):
            sys.exit("--signer and --target must be given together")
        signer, target = args.signer.strip(), args.target.strip().upper()
        if target not in load_gloss_list():
            sys.exit(f"{target!r} is not in data/gloss_list.txt")

        def on_result(result):
            log_attempt(signer, target, result["top5"], result["seconds"],
                        coverage=result["coverage"], conf=result["conf"] if calibration else None)

    if args.mirror:
        calibration = load_calibration(MIRROR_CALIBRATION)
        if calibration is None:
            sys.exit(f"--mirror needs {MIRROR_CALIBRATION} (a copy of data/calibration_val_mirror.json, written by demo/mirror_calibrate.py); "
                     f"calibration.json is not used instead")
        import mirror_tta  # noqa: F401  fail now, not after the first recording
        print(f"mirror averaging on, {MIRROR_CALIBRATION.name}")
    else:
        calibration = load_calibration()
    if calibration:
        print("calibration:", ", ".join(f"{k} {v:.4g}" for k, v in calibration.items()))
    else:
        print(f"{CALIBRATION.name} not found: behaving like live.py")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit(f"cannot open camera {args.camera}")
    width, height = (int(camera.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"camera {args.camera}: {width}x{height} at {camera.get(cv2.CAP_PROP_FPS):.1f} fps (reported)")
    cropped = center_crop(np.empty((height, width), dtype=np.uint8)).shape
    print(f"centre-cropped to {cropped[1]}x{cropped[0]}")
    load_model()

    def show(image, status, landmarks):
        show_mirrored(image, status, landmarks, args.skeleton_only)

    try:
        if warm_up(camera, args.skeleton_only):
            capture_loop(camera.read, lambda: cv2.waitKey(1) & 0xFF, show, on_result=on_result,
                         calibration=calibration, quality_gate=args.quality_gate,
                         mirror=args.mirror)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
