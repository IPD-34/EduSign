"""Python side of the JavaScript model check: data/web_check/golden_logits.json (LOCAL ONLY, ignored by git).
    python demo/export_golden_json.py
For the 20 golden clips, in the order of data/web_check/clip_00.json ... clip_19.json: the default and V2 logits of
data/v1_golden_logits.npz, and the top-5 words, calibrated confidence and "Unsure" flag of live_v2.py's own functions
(sign_scores and answer_lines) with each mode's calibration. Run export_raw75.py first.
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
import live_v2 as lv
from round_trip import FOLDER

FOLDER_OUT = DATA / "web_check"
CLIPS = 20


def main():
    golden = np.load(DATA / "v1_golden_logits.npz")
    with open(DATA / "round_trip_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:CLIPS]
    if golden["clip_id"].tolist() != [Path(r["file"]).stem for r in rows] or len(rows) != CLIPS:
        sys.exit("STOP: the golden clips are not the first 20 rows of round_trip_results.csv")
    calibration = {"default": lv.load_calibration(), "mirror": lv.load_calibration(lv.MIRROR_CALIBRATION)}
    if not all(calibration.values()):
        sys.exit("STOP: a calibration file is missing")
    clips, worst = [], 0.0
    for i, row in enumerate(rows):
        a = np.load(FOLDER / row["file"])
        exported = json.loads((FOLDER_OUT / f"clip_{i:02d}.json").read_text(encoding="utf-8"))
        if not np.array_equal(np.array(exported["raw"]), a[:, :75]):
            sys.exit(f"STOP: clip_{i:02d}.json is not the clip of row {i + 1}")
        entry = {"T": len(a)}
        for mode, mirror, key in (("default", False, "logits_original"), ("mirror", True, "logits_v2")):
            worst = max(worst, float(np.abs(lv.sign_logits(a, mirror).numpy()[0] - golden[key][i]).max()))
            top5 = lv.sign_scores(a, calibration[mode]["temperature"], mirror)
            result = {"top5": top5, "conf": top5[0][1], "coverage": lv.hand_coverage(a)}
            unsure = any(text == "Unsure" for text, _ in lv.answer_lines(result, calibration[mode]))
            entry[mode] = {"logits": golden[key][i].tolist(), "top5": [w for w, _ in top5], "confidence": top5[0][1], "unsure": unsure}
        clips.append(entry)
    if not worst < 1e-9:
        sys.exit(f"STOP: live_v2 logits differ from the golden file by {worst}")
    data = {"calibration": calibration, "clips": clips}
    (FOLDER_OUT / "golden_logits.json").write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8"))
    print(f"PASS  live_v2 logits equal data/v1_golden_logits.npz (max abs diff {worst:.2g})")
    print(f"wrote {FOLDER_OUT / 'golden_logits.json'} ({len(clips)} clips; unsure: default "
          f"{sum(c['default']['unsure'] for c in clips)}, mirror {sum(c['mirror']['unsure'] for c in clips)})")


if __name__ == "__main__":
    main()
