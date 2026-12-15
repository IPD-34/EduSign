"""256-d encoder features and logits of the 1,500 test-signer clips -> data/features_test_signers.npz.
    python demo/enrol_features_test_signers.py [--vocab PATH]
The code path of enrol_features.py: live.load_model() (released weights, CPU, float64), dataset_local.preprocess,
features from a forward pre-hook on model.decoder.classifier, logits from the forward pass. Clips are scored in
batches of 50 (the 1,500 do not fit in one batch). Input: data/test_signers_index.csv and the landmarks in
data/test_signers/poses/ (extract_test_signers.py). Keys as in features_eval300.npz: feats, logits, true_idx,
clip_id, signer, word_key, in the order of the index CSV. The npz is written with fixed zip timestamps, so
equal arrays give equal bytes. Run it twice: the second run compares its bytes with the file of the first run
and then writes demo/results_test_signers_baseline.txt. Nothing is scaled or calibrated.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
from dataset_local import DATA, preprocess
from live import load_model
from reliability_eval import hits
from round_trip import key

POSES = DATA / "test_signers" / "poses"
INDEX = DATA / "test_signers_index.csv"
OUT = DATA / "features_test_signers.npz"
REPORT = DEMO / "results_test_signers_baseline.txt"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
N, SIGNERS, PER_SIGNER, BATCH = 1500, 5, 300, 50


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npz_bytes(arrays):
    """np.savez without the changing zip timestamps (stored, not compressed; np.load reads it as usual)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            with archive.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(array), allow_pickle=False)
    return buffer.getvalue()


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")
    return [f"PASS  {name}" for name, _ in checks]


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

    with open(INDEX, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["clip_id", "signer", "gloss", "class_index"]:
            sys.exit(f"STOP: unexpected columns in {INDEX.name}: {reader.fieldnames}")
        index = list(reader)
    with open(DATA / "csv" / "test.csv", newline="", encoding="utf-8") as f:
        test = {Path(r["Video file"]).stem: r for r in csv.DictReader(f)}
    clip_id = [r["clip_id"] for r in index]
    signer = [r["signer"] for r in index]
    true_idx = np.array([position.get(r["gloss"], -1) for r in index], dtype=np.int64)
    counts = collections.Counter(signer)
    paths = [POSES / f"{c}.npy" for c in clip_id]
    missing = sum(not p.exists() for p in paths)
    if missing:
        sys.exit(f"STOP: {missing} landmark files missing; run extract_test_signers.py")
    lines = check([
        (f"index rows = {N}, {SIGNERS} signers with {PER_SIGNER} each",
         len(index) == N and len(counts) == SIGNERS and set(counts.values()) == {PER_SIGNER}),
        ("signer and gloss of every index row equal test.csv's (all in the test split)",
         all(c in test and test[c]["Participant ID"] == r["signer"] and test[c]["Gloss"].strip() == r["gloss"]
             for c, r in zip(clip_id, index))),
        ("every gloss in vocab.json, and class_index equals its position there",
         bool((true_idx >= 0).all()) and all(int(r["class_index"]) == t for r, t in zip(index, true_idx)))])

    torch.use_deterministic_algorithms(True)
    model, glosses = load_model()
    if list(glosses) != vocab:
        sys.exit("STOP: the model's gloss list (data/gloss_list.txt) differs from vocab.json")
    final = model.decoder.classifier                      # the final FC layer (torch.nn.Linear)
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
    feats_batches = [t.numpy() for t in captured]
    arrays = {"feats": np.concatenate(feats_batches), "logits": np.concatenate(logits), "true_idx": true_idx,
              "clip_id": np.array(clip_id), "signer": np.array(signer),
              "word_key": np.array([key(r["gloss"]) for r in index])}
    blob = npz_bytes(arrays)
    saved = np.load(io.BytesIO(blob))                     # check exactly what will be written
    with torch.no_grad():                                 # the classifier on the saved features, batch by batch
        again = np.concatenate([final(torch.from_numpy(saved["feats"][s:s + BATCH])).numpy() for s in range(0, N, BATCH)])
        whole = final(torch.from_numpy(saved["feats"])).numpy()
    difference = float(np.abs(again - saved["logits"]).max())
    print(f"information: max abs difference when the classifier is applied to all {N} features at once: "
          f"{float(np.abs(whole - saved['logits']).max()):.3g}")

    second_run = OUT.exists()
    lines += check([
        ("x shape is (2, 128, 27) for every clip", shapes_ok),
        (f"N = {N}; feats {saved['feats'].shape}, logits {saved['logits'].shape}",
         len(saved["true_idx"]) == N and saved["feats"].shape == (N, 256) and saved["logits"].shape == (N, 2731)),
        ("order of clip_id and signer matches the index CSV",
         saved["clip_id"].tolist() == clip_id and saved["signer"].tolist() == signer),
        ("no NaN or inf in feats and logits", bool(np.isfinite(saved["feats"]).all() and np.isfinite(saved["logits"]).all())),
        (f"classifier applied to the saved features (in the batches of the forward pass) reproduces the saved logits: "
         f"max abs diff {difference:.3g}", difference == 0.0)] + (
        [("running twice gives the same npz hash", hashlib.sha256(blob).hexdigest() == sha(OUT))] if second_run else []))
    if not second_run:
        OUT.write_bytes(blob)
        print("first run: the npz is written; run the script again for the repeat check and the results file")
        print("SHA256:", sha(OUT))
        return

    top1, top5 = hits(saved["logits"], saved["true_idx"])
    report = ["BASELINE OF THE 1,500 TEST-SIGNER CLIPS (no scaling, no calibration)", "",
              f"N = {N}", f"feats {saved['feats'].shape} {saved['feats'].dtype}, logits {saved['logits'].shape} "
              f"{saved['logits'].dtype}, true_idx {saved['true_idx'].shape} {saved['true_idx'].dtype}",
              "", f"{'signer':<8}{'clips':>6}{'top-1':>18}{'top-5':>18}"]
    names = sorted(counts, key=lambda s: int(s[1:]))
    for name in names + ["pooled"]:
        mask = np.ones(N, bool) if name == "pooled" else saved["signer"] == name
        n, a, b = int(mask.sum()), int(top1[mask].sum()), int(top5[mask].sum())
        report.append(f"{name:<8}{n:>6}{f'{a}/{n} {100 * a / n:.2f}%':>18}{f'{b}/{n} {100 * b / n:.2f}%':>18}")
    report += [""] + lines + ["", "SHA256",
                              f"  {sha(OUT)}  data\\features_test_signers.npz",
                              f"  {sha(Path(__file__))}  demo\\enrol_features_test_signers.py"]
    print("\n".join(report))
    REPORT.write_bytes(("\n".join(report) + "\n").encode("utf-8"))
    print(f"\nSHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
