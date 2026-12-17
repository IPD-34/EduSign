"""Python landmarks of 10 test clips as JSON, for web/test/compare_landmarks.mjs. LOCAL ONLY, never committed.
    python demo/export_py_landmarks_json.py
Clips: the first 10 rows of data/test_sample.csv with a video in data/videos_test and landmarks in data/poses (written
by extract_poses.py; nothing is extracted again). Writes data/web_check/py_landmarks/<video name>.json {T, raw (T,75,2)},
data/web_check/py_landmarks/order.json, and data/web_check/videos_to_pick.txt.
    python demo/export_py_landmarks_json.py --all
Every clip with a video in data/videos_test and landmarks in data/poses, to data/web_check/py_landmarks_all/ (for
web/test/accuracy_browser_vs_python.mjs); also makes the empty data/web_check/browser_all/ for web/batch.html.
"""
import csv
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
import numpy as np

OUT = DATA / "web_check" / "py_landmarks"
CLIPS = 10


def write(name, folder):
    a = np.load(DATA / "poses" / f"{Path(name).stem}.npy")[:, :75]
    (folder / f"{Path(name).stem}.json").write_bytes((json.dumps({"T": len(a), "raw": a.tolist()}, separators=(",", ":")) + "\n").encode("utf-8"))


def export_all():
    out = DATA / "web_check" / "py_landmarks_all"
    videos = sorted(p.name for p in (DATA / "videos_test").iterdir() if p.suffix.lower() == ".mp4")
    names = [n for n in videos if (DATA / "poses" / f"{Path(n).stem}.npy").exists()]
    out.mkdir(parents=True, exist_ok=True)
    (DATA / "web_check" / "browser_all").mkdir(exist_ok=True)
    for name in names:
        write(name, out)
    print(f"wrote {len(names)} landmark files to {out} ({len(videos)} videos)")


def main():
    if sys.argv[1:] == ["--all"]:
        return export_all()
    if sys.argv[1:]:
        sys.exit("usage: export_py_landmarks_json.py [--all]")
    with open(DATA / "test_sample.csv", newline="", encoding="utf-8") as f:
        names = [r["Video file"] for r in csv.DictReader(f)]
    names = [n for n in names if (DATA / "videos_test" / n).exists() and (DATA / "poses" / f"{Path(n).stem}.npy").exists()][:CLIPS]
    if len(names) != CLIPS:
        sys.exit(f"STOP: only {len(names)} clips have both a video and landmarks")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        write(name, OUT)
    (OUT / "order.json").write_bytes((json.dumps([Path(n).stem for n in names]) + "\n").encode("utf-8"))
    (DATA / "web_check" / "videos_to_pick.txt").write_bytes("".join(f"{DATA / 'videos_test' / n}\n" for n in names).encode("utf-8"))
    print(f"wrote {CLIPS} landmark files to {OUT}; the videos to pick are listed in {DATA / 'web_check' / 'videos_to_pick.txt'}")


if __name__ == "__main__":
    main()
