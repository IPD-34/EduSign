"""The full ranking behind the round trip -> data/round_trip_full.csv. Reads everything else only.

    python demo/round_trip_full.py

Model, preprocessing, matching key() and the "thank" alias are the existing ones. The file is written
only if the self-checks against data/round_trip_results.csv pass.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import preprocess          # downsample / zero-pad / shoulder normalisation
from live import has_hand, load_model         # load_model() = model_local.build_model() + gloss list
from round_trip import ALIAS, DATA, FOLDER, key

INPUT = DATA / "round_trip_results.csv"
OUT = DATA / "round_trip_full.csv"
CALIBRATION = DEMO / "calibration.json"
COLUMNS = ["word", "file", "split", "signer", "true_rank", "top1_gloss", "top5_glosses",
           "top5_raw_probs", "top1_calibrated_prob", "top1_hit", "top5_hit"]
INPUT_COLUMNS = ["word", "file", "split", "top-1 gloss", "top-5 glosses", "top1_hit", "top5_hit"]


def stop(message):
    sys.exit(f"STOP: {message}")


def participants():
    """Video file name -> (split, Participant ID) from data/csv/{train,val,test}.csv."""
    found = {}
    for split in ("train", "val", "test"):
        with open(DATA / "csv" / f"{split}.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["Video file"] in found:
                    stop(f"video name in more than one CSV row: {r['Video file']}")
                found[r["Video file"]] = (split, r["Participant ID"])
    return found


def main():
    with open(INPUT, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != INPUT_COLUMNS:
            stop(f"unexpected columns in {INPUT.name}: {reader.fieldnames}")
        previous = list(reader)
    if len(previous) != 163:
        stop(f"expected 163 rows, found {len(previous)}")
    temperature = json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"]
    people = participants()
    model, glosses = load_model()

    rows = []
    for old in previous:
        video = Path(old["file"]).stem + ".mp4"
        if video not in people or people[video][0] != old["split"]:
            stop(f"no signer for {video} in the {old['split']!r} CSV: found {people.get(video)}")
        poses = np.load(FOLDER / old["file"])
        if poses.ndim != 3 or poses.shape[1:] != (543, 2) or np.isnan(poses).any():
            stop(f"bad landmarks in {old['file']}: shape {poses.shape}")

        target = ALIAS.get(key(old["word"]), key(old["word"]))
        top, raw, rank, calibrated = [], [], "", ""
        if has_hand(poses):
            with torch.no_grad():
                logits = model(preprocess(poses).unsqueeze(0))
                probs = torch.softmax(logits, dim=1)[0]
                scaled = torch.softmax(logits / temperature, dim=1)[0]
            order = torch.argsort(probs, descending=True).tolist()     # all 2731, as sign_to_text ranks
            top = [glosses[i] for i in order[:5]]
            raw = [float(probs[i]) for i in order[:5]]
            calibrated = float(scaled[order[0]])
            # best rank among the glosses that match the word (there can be several, e.g. X1 and X2)
            rank = next((r for r, i in enumerate(order, 1) if key(glosses[i]) == target), "")

        rows.append({"word": old["word"], "file": old["file"], "split": old["split"],
                     "signer": people[video][1], "true_rank": rank,
                     "top1_gloss": top[0] if top else "no sign detected",
                     "top5_glosses": " | ".join(top),
                     "top5_raw_probs": " | ".join(f"{p:.10g}" for p in raw),
                     "top1_calibrated_prob": f"{calibrated:.10g}" if top else "",
                     "top1_hit": int(bool(top) and key(top[0]) == target),
                     "top5_hit": int(any(key(g) == target for g in top))})

    def count(column, *splits):
        group = [r for r in rows if not splits or r["split"] in splits]
        return sum(r[column] for r in group), len(group)

    checks = [
        ("top5_hit total", count("top5_hit")[0], 146),
        ("held-out (val+test) top-1", count("top1_hit", "val", "test"), (62, 102)),
        ("held-out (val+test) top-5", count("top5_hit", "val", "test"), (85, 102)),
        ("test only top-1", count("top1_hit", "test"), (49, 84)),
        ("test only top-5", count("top5_hit", "test"), (69, 84)),
        ("rows whose top1_hit and top5_hit equal round_trip_results.csv",
         sum(str(n["top1_hit"]) == o["top1_hit"] and str(n["top5_hit"]) == o["top5_hit"]
             for n, o in zip(rows, previous)), 163),
        # extra consistency checks
        ("rows with the same top-5 glosses as before",
         sum(n["top5_glosses"] == o["top-5 glosses"] for n, o in zip(rows, previous)), 163),
        ("rows where top5_hit agrees with true_rank <= 5",
         sum(n["top5_hit"] == int(n["true_rank"] != "" and n["true_rank"] <= 5) for n in rows), 163),
    ]
    failed = False
    for name, got, want in checks:
        failed |= got != want
        print(f"{'PASS' if got == want else 'FAIL'}  {name}: {got} (expected {want})")
    if failed:
        stop("self-check failed, nothing written")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    blank = [r["word"] for r in rows if r["true_rank"] == ""]
    print(f"wrote {OUT} ({len(rows)} rows); blank true_rank: {len(blank)}" + (f" ({', '.join(blank)})" if blank else ""))
    print("SHA256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
