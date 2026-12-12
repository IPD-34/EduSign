"""Save the 256-d encoder features and logits of the 300 test clips -> data/features_eval300.npz.

    python demo/enrol_features.py

Same clips, preprocessing, labels and model loading as reliability_eval.py; the model code is unchanged.
The file is written only if the self-checks pass.
"""
import hashlib
import io
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

from dataset_local import DATA, LocalASLCitizen
from live import load_model
from reliability_eval import hits, logits_of
from round_trip import key

OUT = DATA / "features_eval300.npz"


def main():
    ds = LocalASLCitizen()
    missing = [p.name for p in ds.pose_paths if not p.exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} poses missing")
    model, glosses = load_model()
    final = model.decoder.classifier                      # the final FC layer (torch.nn.Linear)

    captured = []
    hook = final.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
    logits = logits_of(model, [np.load(p) for p in ds.pose_paths])
    hook.remove()
    print("features obtained with a forward pre-hook on model.decoder.classifier (its input); model code unchanged")

    video = [info[1] for info in ds.video_info]
    arrays = {"feats": torch.cat(captured).numpy(), "logits": logits,
              "true_idx": np.array(ds.labels, dtype=np.int64),
              "clip_id": np.array([Path(v).stem for v in video]),
              "signer": np.array([info[0] for info in ds.video_info]),
              "word_key": np.array([key(glosses[i]) for i in ds.labels])}

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    buffer.seek(0)
    saved = np.load(buffer)                               # check exactly what will be written

    n = len(saved["true_idx"])
    print("N =", n)
    top1, top5 = hits(saved["logits"], saved["true_idx"])
    with torch.no_grad():
        again = final(torch.from_numpy(saved["feats"])).numpy()
    difference = float(np.abs(again - saved["logits"]).max())
    checks = [("N = 300", n == 300, n),
              ("feats shape (N, 256) and logits shape (N, 2731)",
               saved["feats"].shape == (n, 256) and saved["logits"].shape == (n, 2731),
               (saved["feats"].shape, saved["logits"].shape)),
              ("top-1 from saved logits = 183/300", int(top1.sum()) == 183, f"{int(top1.sum())}/{n}"),
              ("top-5 from saved logits = 250/300", int(top5.sum()) == 250, f"{int(top5.sum())}/{n}"),
              ("FC(feats) matches saved logits within 1e-6", difference <= 1e-6, f"max difference {difference:.3g}")]
    for name, ok, got in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {got}")
    if not all(ok for _, ok, _ in checks):
        sys.exit("STOP: self-check failed, nothing written")

    OUT.write_bytes(buffer.getvalue())
    print("wrote", OUT, "| dtypes:", ", ".join(f"{k} {saved[k].dtype}" for k in saved.files))
    print("SHA256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
