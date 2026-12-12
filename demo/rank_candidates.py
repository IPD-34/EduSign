"""Rank the candidate clips in candidates_in/ -> data/candidates_ranked.csv (the only file written).

    python demo/rank_candidates.py

Word = 'word' column; landmark file = the FILENAME of 'video file' with .npy.
Model, preprocessing, ranking and matching are those of the round trip.
"""
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path, PureWindowsPath

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import preprocess
from live import has_hand, load_model
from round_trip import ALIAS, DATA, key
from round_trip_full import CALIBRATION, participants
from round_trip_manasi import check

INPUT_ROOT = DEMO.parent / "candidates_in"
OUT = DATA / "candidates_ranked.csv"
COLUMNS = ["file", "word", "split", "signer", "true_rank", "top5_glosses", "top1_calibrated_prob"]


def main():
    indexes = list(INPUT_ROOT.rglob("*.csv"))
    if len(indexes) != 1:
        sys.exit(f"STOP: expected one CSV under candidates_in, found {indexes}")
    with open(indexes[0], newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header, index = reader.fieldnames, list(reader)
    print("index:", indexes[0])
    print("header:", header)
    for row in index:
        print("row:", list(row.values()))
    if not {"word", "video file"} <= set(header):
        sys.exit("STOP: no 'word' / 'video file' columns")

    on_disk = collections.defaultdict(list)
    for path in INPUT_ROOT.rglob("*.npy"):
        on_disk[path.name].append(path)
    videos = [PureWindowsPath(r["video file"].strip()).name for r in index]
    names = [Path(v).stem + ".npy" for v in videos]
    print()
    ok = check("files found exactly once under candidates_in", sum(len(on_disk.get(n, [])) == 1 for n in names), len(index))
    ok &= check("distinct file names in the CSV", len(set(names)), len(index))
    if not ok:
        sys.exit("STOP: self-check failed, nothing written")
    unused = sorted(set(on_disk) - set(names))
    print(".npy files not listed in the CSV:", unused or "none")

    temperature = json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"]
    people = participants()
    model, glosses = load_model()

    rows, matches, mismatches = [], [], []
    for entry, video, name in zip(index, videos, names):
        word = entry["word"].strip()
        poses = np.load(on_disk[name][0])
        if poses.ndim != 3 or poses.shape[1:] != (543, 2) or np.isnan(poses).any():
            sys.exit(f"STOP: bad landmarks in {name}: shape {poses.shape}; nothing written")
        split, signer = people.get(video, ("unmatched", ""))
        for column, joined in (("signer", signer), ("split", split)):
            given = (entry.get(column) or "").strip()
            if column in header and given != (joined if split != "unmatched" else ""):
                mismatches.append(f"{name}: {column} in CSV {given!r}, joined {joined!r}")

        target = ALIAS.get(key(word), key(word))
        top, rank, calibrated = [], "", ""
        if has_hand(poses):
            with torch.no_grad():
                logits = model(preprocess(poses).unsqueeze(0))
                probs = torch.softmax(logits, dim=1)[0]
                scaled = torch.softmax(logits / temperature, dim=1)[0]
            order = torch.argsort(probs, descending=True).tolist()
            top = [glosses[i] for i in order[:5]]
            calibrated = f"{float(scaled[order[0]]):.10g}"
            rank = next((r for r, i in enumerate(order, 1) if key(glosses[i]) == target), "")
        matches.append(any(key(g) == target for g in top))
        rows.append({"file": name, "word": word, "split": split, "signer": signer, "true_rank": rank,
                     "top5_glosses": " | ".join(top), "top1_calibrated_prob": calibrated})

    ok = check("output rows", len(rows), len(index))
    ok &= check("rows where true_rank <= 5 exactly when a top-5 gloss matches",
                sum((r["true_rank"] != "" and r["true_rank"] <= 5) == m for r, m in zip(rows, matches)), len(rows))
    if not ok:
        sys.exit("STOP: self-check failed, nothing written")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nsigner/split mismatches: {len(mismatches)}" + "".join(f"\n  {m}" for m in mismatches))
    print(f"\n{'word':<7}{'split':<11}{'signer':<8}{'true_rank':>9}  top-1 gloss")
    for r in rows:
        top1 = r["top5_glosses"].split(" | ")[0] or "no sign detected"
        print(f"{r['word']:<7}{r['split']:<11}{r['signer']:<8}{r['true_rank']!s:>9}  {top1}")
    words = list(dict.fromkeys(r["word"] for r in rows))
    for limit in (1, 5):
        hit = [w for w in words if any(r["word"] == w and r["true_rank"] != "" and r["true_rank"] <= limit for r in rows)]
        print(f"words with a clip at true_rank <= {limit}: {len(hit)} of {len(words)}; "
              f"without: {', '.join(w for w in words if w not in hit) or 'none'}")
    print("\nSHA256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
