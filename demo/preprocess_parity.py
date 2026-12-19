"""preprocess_np.py against the real torch path, and the ONNX model on numpy-preprocessed inputs.
    python demo/preprocess_parity.py
The real path is live_v2.preprocess (dataset_local.preprocess) and mirror_tta.mirror, called, not copied. Clips: the 163
of data/round_trip_results.csv and, as a second set, the 20 golden clips (their first 20 rows). Logits are compared with
data/v1_golden_logits.npz at 1e-3. Writes demo/results_preprocess_parity.txt. Stops, writing nothing, if a check fails.
"""
import ast
import csv
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
DATA = ROOT / "data"
sys.path.insert(0, str(DEMO))
import numpy as np
import onnxruntime as ort
import live_v2 as lv
import mirror_tta as mt
import preprocess_np as pp
from export_onnx import ONNX_FILE
from round_trip import FOLDER

GOLDEN = DATA / "v1_golden_logits.npz"
CLIP_LIST = DATA / "round_trip_results.csv"
FIXTURE = DEMO / "preprocess_fixture.json"
RESULTS = DEMO / "results_preprocess_parity.txt"
TENSOR_TOLERANCE, LOGIT_TOLERANCE = 1e-6, 1e-3
CHECKS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}", flush=True)
    if not ok:
        sys.exit("STOP: self-check failed, results not written")
    CHECKS.append(f"PASS  {name}")


def paths(a, mirrored):
    """(torch float64 model input, numpy float64, numpy float32) for one clip."""
    real = lv.preprocess(mt.mirror(a) if mirrored else a)
    n64 = pp.preprocess64(pp.mirror(a) if mirrored else a)
    n32 = pp.preprocess_mirrored(a) if mirrored else pp.preprocess(a)
    return real, n64, n32


def main():
    imports = sorted({n.names[0].name if isinstance(n, ast.Import) else n.module
                      for n in ast.walk(ast.parse((DEMO / "preprocess_np.py").read_text(encoding="utf-8")))
                      if isinstance(n, (ast.Import, ast.ImportFrom))})
    check(f"preprocess_np.py imports only numpy (import list by ast: {imports})", imports == ["numpy"])

    with open(CLIP_LIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    poses = [np.load(FOLDER / r["file"]) for r in rows]
    golden = np.load(GOLDEN)
    ids = golden["clip_id"].tolist()
    check(f"clips: {len(ids)} golden (first rows of the list) and {len(poses)} demo",
          len(ids) == 20 and len(poses) == 163 and ids == [Path(r["file"]).stem for r in rows[:20]])

    # the face is not used, by the real path or by numpy
    a = poses[0]
    changed = a.copy()
    changed[:, 75:543] = np.random.default_rng(0).uniform(-5, 5, changed[:, 75:543].shape)
    check("replacing the face points 75:543 of a real clip changes neither the real nor the numpy input (original and mirrored), "
          "and (T, 75, 2) gives the same as (T, 543, 2)",
          not np.array_equal(changed, a) and all(
              bool((paths(a, m)[0] == paths(changed, m)[0]).all()) and np.array_equal(paths(a, m)[1], paths(changed, m)[1])
              and np.array_equal(paths(a, m)[1], paths(a[:, :75], m)[1]) for m in (False, True)))

    table, x = [], {False: [], True: []}
    gap = {}
    for m in (False, True):
        g64, g32 = [], []
        for a in poses:
            real, n64, n32 = paths(a, m)
            if tuple(real.shape) != n64.shape or n32.shape != (2, 128, 27) or n32.dtype != np.float32:
                sys.exit(f"STOP: shape or dtype differs: {tuple(real.shape)} {n64.shape} {n32.shape} {n32.dtype}")
            g64.append(np.abs(real.numpy() - n64).max())
            g32.append(np.abs(real.float().numpy() - n32).max())
            x[m].append(n32[None])
        gap[m] = (g64, g32)
    for label, count in (("20 golden clips", 20), ("163 demo clips", 163)):
        for m in (False, True):
            g64, g32 = gap[m]
            table.append(f"{label + (', mirrored' if m else ', original'):<28}{max(g64[:count]):>14.3g}{max(g32[:count]):>14.3g}")
    worst = max(max(gap[m][1]) for m in (False, True))
    check(f"numpy input equals the real path input within 1e-6 (float32) on every clip, original and mirrored: max {worst:.3g}",
          worst <= TENSOR_TOLERANCE)

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    worst = 0.0
    for case in fixture["cases"]:
        a = np.array(case["input"])
        for m, key in ((False, "preprocess"), (True, "preprocess_mirrored")):
            worst = max(worst, float(np.abs(paths(a, m)[0].float().numpy() - np.array(case[key])).max()))
    check(f"the {len(fixture['cases'])} synthetic fixtures' expected outputs match the real path within 2e-6 (stored to 6 decimals): max {worst:.3g}",
          worst <= 2e-6)

    session = ort.InferenceSession(str(ONNX_FILE), providers=["CPUExecutionProvider"])
    run = lambda v: session.run(["logits"], {"pose": v})[0].astype(np.float64)
    original = np.concatenate([run(v) for v in x[False][:20]])
    v2 = (original + np.concatenate([run(v) for v in x[True][:20]])) / 2
    logits, ok = [], []
    for name, got, key in (("default", original, "logits_original"), ("mirrored V2", v2, "logits_v2")):
        d = np.abs(got - golden[key])
        top1 = int((got.argmax(1) == golden[key].argmax(1)).sum())
        ok.append(bool(d.max() <= LOGIT_TOLERANCE))
        logits.append(f"{name:<28}{d.max():>14.3g}{d.mean():>14.3g}{f'{top1}/20':>10}   {'PASS' if ok[-1] else 'FAIL'}")
    check("golden logits parity (ONNX on numpy inputs, tolerance 1e-3) holds for default and V2", all(ok))

    text = ["PREPROCESSING PARITY: demo/preprocess_np.py AGAINST THE REAL TORCH PATH", "",
            ", ".join(f"{n} {metadata.version(n)}" for n in ("numpy", "torch", "onnxruntime")),
            "", "Model input tensor, max abs difference", f"{'set':<28}{'float64':>14}{'float32':>14}", *table, "",
            f"ONNX logits on numpy-preprocessed inputs against the golden logits (PyTorch float64), tolerance {LOGIT_TOLERANCE:g}",
            f"{'20 golden clips':<28}{'max |d|':>14}{'mean |d|':>14}{'top-1':>10}", *logits, "", "SELF-CHECKS", *CHECKS, "", "SHA256"]
    text += [f"  {sha(p)}  {p.relative_to(ROOT)}" for p in (DEMO / "preprocess_np.py", DEMO / "preprocess_parity.py", FIXTURE,
                                                           DEMO / "dataset_local.py", DEMO / "mirror_tta.py", ONNX_FILE, GOLDEN, CLIP_LIST)]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    RESULTS.write_bytes(blob)
    print("\n" + blob.decode("utf-8"))
    print("results SHA256:", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
