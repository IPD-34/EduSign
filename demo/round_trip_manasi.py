"""Round trip on the 163 clips in manasi_in/ (indexed by sign_index.csv). Writes two new files only.

    python demo/round_trip_manasi.py

Word = 'gloss' column, file = the FILENAME of 'landmark_path' (its folder is Manasi's machine).
Split and signer come from data/csv/{train,val,test}.csv by video name; no match = "unmatched".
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
from round_trip import ALIAS, DATA, FOLDER, key
from round_trip_full import CALIBRATION, COLUMNS, participants

INPUT_ROOT = DEMO.parent / "manasi_in"
OUT = DATA / "round_trip_manasi_results.csv"
DICTIONARY = DEMO / "verified_dictionary_manasi.json"


def check(name, got, want):
    print(f"{'PASS' if got == want else 'FAIL'}  {name}: {got} (expected {want})")
    return got == want


def main():
    indexes = list(INPUT_ROOT.rglob("sign_index.csv"))
    if len(indexes) != 1:
        sys.exit(f"STOP: expected one sign_index.csv under manasi_in, found {indexes}")
    with open(indexes[0], newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header, index = reader.fieldnames, list(reader)
    print("index:", indexes[0])
    print("header:", header)
    for row in index[:3]:
        print("row:", list(row.values()))
    if not {"gloss", "landmark_path"} <= set(header):
        sys.exit("STOP: no 'gloss' / 'landmark_path' columns")

    on_disk = collections.defaultdict(list)
    for path in INPUT_ROOT.rglob("*.npy"):
        on_disk[path.name].append(path)
    names = [PureWindowsPath(r["landmark_path"]).name for r in index]
    found = sum(len(on_disk.get(n, [])) == 1 for n in names)
    print()
    ok = check("rows in sign_index.csv", len(index), 163)
    ok &= check("CSV files found exactly once under manasi_in", found, len(index))
    ok &= check("distinct file names in the CSV", len(set(names)), len(names))
    if not ok:
        sys.exit("STOP: self-check failed, nothing written")

    temperature = json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"]
    people = participants()
    model, glosses = load_model()

    rows = []
    for entry, name in zip(index, names):
        word = entry["gloss"].strip()
        path = on_disk[name][0]
        poses = np.load(path)
        if poses.ndim != 3 or poses.shape[1:] != (543, 2) or np.isnan(poses).any():
            sys.exit(f"STOP: bad landmarks in {name}: shape {poses.shape}; nothing written")
        split, signer = people.get(Path(name).stem + ".mp4", ("unmatched", ""))

        target = ALIAS.get(key(word), key(word))
        top, raw, rank, calibrated = [], [], "", None
        if has_hand(poses):
            with torch.no_grad():
                logits = model(preprocess(poses).unsqueeze(0))
                probs = torch.softmax(logits, dim=1)[0]
                scaled = torch.softmax(logits / temperature, dim=1)[0]
            order = torch.argsort(probs, descending=True).tolist()
            top = [glosses[i] for i in order[:5]]
            raw = [float(probs[i]) for i in order[:5]]
            calibrated = float(scaled[order[0]])
            rank = next((r for r, i in enumerate(order, 1) if key(glosses[i]) == target), "")

        rows.append({"word": word, "file": path.relative_to(INPUT_ROOT).as_posix(), "split": split,
                     "signer": signer, "true_rank": rank,
                     "top1_gloss": top[0] if top else "no sign detected",
                     "top5_glosses": " | ".join(top),
                     "top5_raw_probs": " | ".join(f"{p:.10g}" for p in raw),
                     "top1_calibrated_prob": f"{calibrated:.10g}" if top else "",
                     "top1_hit": int(bool(top) and key(top[0]) == target),
                     "top5_hit": int(any(key(g) == target for g in top))})

    ok = check("output rows", len(rows), 163)
    ok &= check("rows where top5_hit agrees with true_rank <= 5",
                sum(r["top5_hit"] == int(r["true_rank"] != "" and r["true_rank"] <= 5) for r in rows), len(rows))
    if not ok:
        sys.exit("STOP: self-check failed, nothing written")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    verified = sorted(r["word"] for r in rows if r["top5_hit"])
    unverified = sorted(r["word"] for r in rows if not r["top5_hit"])
    DICTIONARY.write_text(json.dumps({"verified_words": verified, "unverified": unverified}, indent=2) + "\n",
                          encoding="utf-8")

    print(f"\nunmatched clips: {sum(r['split'] == 'unmatched' for r in rows)}")
    for label, splits in (("train", {"train"}), ("val", {"val"}), ("test", {"test"}),
                          ("held-out (val+test)", {"val", "test"}), ("all", {"train", "val", "test", "unmatched"})):
        group = [r for r in rows if r["split"] in splits]
        signers = sorted({r["signer"] for r in group if r["signer"]})
        print(f"{label}: {len(group)} clips, {len(signers)} signers {signers}; "
              f"top-1 {sum(r['top1_hit'] for r in group)}/{len(group)}, top-5 {sum(r['top5_hit'] for r in group)}/{len(group)}")
    print(f"verified words: {len(verified)}; unverified ({len(unverified)}): {', '.join(unverified)}")

    # information only: is this really a different set from the earlier round trip?
    previous = {p.name: p for p in FOLDER.rglob("*.npy")}
    shared = [n for n in names if n in previous]
    same = sum(np.array_equal(np.load(on_disk[n][0]), np.load(previous[n])) for n in shared)
    print(f"\nfile names also in data/manasi_landmarks: {len(shared)} of {len(names)}; identical arrays: {same}")
    if "signer_id" in header:
        print("signer_id in sign_index.csv equals Participant ID on",
              sum(e["signer_id"] == r["signer"] for e, r in zip(index, rows)), "of", len(rows), "rows")

    print()
    for path in (OUT, DICTIONARY):
        print(f"SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")


if __name__ == "__main__":
    main()
