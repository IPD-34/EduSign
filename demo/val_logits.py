"""Logits of the 1,000 validation-signer clips of data/val_calib/ -> data/features_val_calib.npz.
    python demo/val_logits.py [--vocab PATH]
The code path of enrol_features_test_signers.py and calibrate_val.py: live.load_model() (released weights, CPU,
float64), dataset_local.preprocess, batches of 50, logits from the forward pass. Nothing is scaled. Keys: logits
(1000, 2731), true_idx, clip_id, signer, in the order of data/val_calib/sample.csv. Written with fixed zip
timestamps; run it twice: the second run checks that the bytes are the same.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
from dataset_local import DATA, preprocess
from enrol_features_test_signers import check, npz_bytes, sha
from live import load_model
from reliability_eval import hits

ROOT = DATA / "val_calib"
SAMPLE, POSES = ROOT / "sample.csv", ROOT / "poses"
OUT = DATA / "features_val_calib.npz"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
N, BATCH, TOP1 = 1000, 50, 660


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=VOCAB, help="path to vocab.json")
    args = parser.parse_args()
    raw = args.vocab.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    print(f"vocab.json SHA256 {digest}: {'PASS' if digest == VOCAB_SHA256 else 'FAIL'}")
    if digest != VOCAB_SHA256:
        sys.exit("STOP: vocab.json is not the required file")
    vocab = json.loads(raw.decode("utf-8"))
    position = {gloss: i for i, gloss in enumerate(vocab)}

    sample = read_csv(SAMPLE)
    val = {r["Video file"]: r for r in read_csv(DATA / "csv" / "val.csv")}
    clip_id = [Path(r["Video file"]).stem for r in sample]
    signer = [r["Participant ID"] for r in sample]
    true_idx = np.array([position.get(val[r["Video file"]]["Gloss"].strip(), -1) for r in sample], dtype=np.int64)
    paths = [POSES / f"{c}.npy" for c in clip_id]
    missing = sum(not p.exists() for p in paths)
    if missing:
        sys.exit(f"STOP: {missing} landmark files missing; run extract_val_calib.py")
    lines = check([
        (f"sample rows = {N}, no duplicate clip IDs", len(sample) == N and len(set(clip_id)) == N),
        ("every sample row is in val.csv with the same signer, and every gloss is in vocab.json",
         all(r["Video file"] in val and val[r["Video file"]]["Participant ID"] == r["Participant ID"] for r in sample)
         and bool((true_idx >= 0).all()))])

    torch.use_deterministic_algorithms(True)
    model, glosses = load_model()
    if list(glosses) != vocab:
        sys.exit("STOP: the model's gloss list (data/gloss_list.txt) differs from vocab.json")
    logits, shapes_ok = [], True
    for start in range(0, N, BATCH):
        x = [preprocess(np.load(p)) for p in paths[start:start + BATCH]]
        shapes_ok &= all(tuple(t.shape) == (2, 128, 27) for t in x)
        with torch.no_grad():
            logits.append(model(torch.stack(x)).numpy())
        print(f"scored {start + len(x)}/{N}", file=sys.stderr, flush=True)
    arrays = {"logits": np.concatenate(logits), "true_idx": true_idx,
              "clip_id": np.array(clip_id), "signer": np.array(signer)}
    blob = npz_bytes(arrays)
    saved = np.load(io.BytesIO(blob))
    top1, _ = hits(saved["logits"], saved["true_idx"])
    second_run = OUT.exists()
    lines += check([
        ("x shape is (2, 128, 27) for every clip", shapes_ok),
        (f"logits {saved['logits'].shape}, no NaN or inf",
         saved["logits"].shape == (N, 2731) and bool(np.isfinite(saved["logits"]).all())),
        (f"top-1 on the {N} clips = {int(top1.sum())}/{N}, required {TOP1}/{N}", int(top1.sum()) == TOP1),
        ("order of clip_id and signer matches sample.csv",
         saved["clip_id"].tolist() == clip_id and saved["signer"].tolist() == signer)] + (
        [("running twice gives the same npz hash", hashlib.sha256(blob).hexdigest() == sha(OUT))] if second_run else []))
    if not second_run:
        OUT.write_bytes(blob)
        print("first run: the npz is written; run the script again for the repeat check")
    print("SHA256:", sha(OUT), OUT.name)


if __name__ == "__main__":
    main()
