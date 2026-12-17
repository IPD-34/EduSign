"""Raw 75-point landmarks of the 20 golden clips and preprocess_np's outputs, for web/test/real_clips.mjs.
    python demo/export_raw75.py
Writes data/web_check/clip_00.json ... clip_19.json. LOCAL ONLY: real dataset landmarks, ignored by git, never committed.
Clips: the first 20 rows of data/round_trip_results.csv, loaded as in preprocess_parity.py.
"""
import csv
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
DATA = ROOT / "data"
sys.path.insert(0, str(DEMO))
import numpy as np
import preprocess_np as pp
from round_trip import FOLDER

OUT = DATA / "web_check"
CLIPS = 20


def main():
    with open(DATA / "round_trip_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:CLIPS]
    if len(rows) != CLIPS:
        sys.exit(f"STOP: {len(rows)} rows, expected {CLIPS}")
    OUT.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        raw = np.load(FOLDER / row["file"])[:, :pp.POINTS_USED].astype(np.float64)
        data = {"T": len(raw), "raw": raw.tolist(), "preprocess": pp.preprocess(raw).tolist(),
                "preprocess_mirrored": pp.preprocess_mirrored(raw).tolist()}
        (OUT / f"clip_{i:02d}.json").write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8"))
    print(f"wrote {CLIPS} files to {OUT}")


if __name__ == "__main__":
    main()
