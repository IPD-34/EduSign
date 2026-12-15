"""256-d encoder features of the 1,000 validation-signer clips of data/val_calib/ -> data/features_val_calib_feats.npz.
    python demo/val_features.py [--vocab PATH]
val_logits.py's code path plus the forward pre-hook on model.decoder.classifier of enrol_features_test_signers.py
(released weights, CPU, float64, batches of 50). Keys: feats (1000, 256), clip_id, signer, in the order of
data/val_calib/sample.csv. Checks that the logits of this pass equal data/features_val_calib.npz's exactly, and top-1 is
660/1000. Needed because features_val_calib.npz holds only logits. Fixed zip timestamps; run it twice: the second run
checks that the bytes are the same.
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
from val_logits import BATCH, N, POSES, SAMPLE, TOP1, VOCAB, VOCAB_SHA256, read_csv

OUT = DATA / "features_val_calib_feats.npz"
LOGITS = DATA / "features_val_calib.npz"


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
    sample = read_csv(SAMPLE)
    clip_id = [Path(r["Video file"]).stem for r in sample]
    signer = [r["Participant ID"] for r in sample]
    paths = [POSES / f"{c}.npy" for c in clip_id]
    if sum(not p.exists() for p in paths):
        sys.exit("STOP: landmark files missing; run extract_val_calib.py")
    torch.use_deterministic_algorithms(True)
    model, glosses = load_model()
    if list(glosses) != vocab:
        sys.exit("STOP: the model's gloss list differs from vocab.json")
    final = model.decoder.classifier
    captured = []
    hook = final.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
    logits, shapes_ok = [], True
    for start in range(0, N, BATCH):
        x = [preprocess(np.load(p)) for p in paths[start:start + BATCH]]
        shapes_ok &= all(tuple(t.shape) == (2, 128, 27) for t in x)
        with torch.no_grad():
            logits.append(model(torch.stack(x)).numpy())
        print(f"scored {start + len(x)}/{N}", file=sys.stderr, flush=True)
    hook.remove()
    logits = np.concatenate(logits)
    blob = npz_bytes({"feats": np.concatenate([t.numpy() for t in captured]), "clip_id": np.array(clip_id), "signer": np.array(signer)})
    saved = np.load(io.BytesIO(blob))
    old = np.load(LOGITS)
    top1, _ = hits(logits, old["true_idx"])
    second_run = OUT.exists()
    check([
        ("x shape is (2, 128, 27) for every clip", shapes_ok),
        (f"feats {saved['feats'].shape}, no NaN or inf", saved["feats"].shape == (N, 256) and bool(np.isfinite(saved["feats"]).all())),
        ("this pass's logits equal data/features_val_calib.npz's logits exactly", bool(np.array_equal(logits, old["logits"]))),
        (f"top-1 = {int(top1.sum())}/{N}, required {TOP1}/{N}", int(top1.sum()) == TOP1),
        ("clip_id and signer equal those of features_val_calib.npz, in order",
         saved["clip_id"].tolist() == old["clip_id"].tolist() and saved["signer"].tolist() == old["signer"].tolist())] + (
        [("running twice gives the same npz hash", hashlib.sha256(blob).hexdigest() == sha(OUT))] if second_run else []))
    if not second_run:
        OUT.write_bytes(blob)
        print("first run: the npz is written; run again for the repeat check")
    print("SHA256:", sha(OUT), OUT.name)


if __name__ == "__main__":
    main()
