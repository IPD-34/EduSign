"""ONNX parity (gate G4) and ONNX Runtime latency for recogniser v1: weights/stgcn_v1.onnx, written by export_onnx.py.
    python demo/onnx_parity.py
Reference: PyTorch float64 through live_v2.sign_logits (the live path). ONNX gets the same preprocessed array cast to
float32; V2 is the mean of the logits for the original and the mirrored landmarks (mirror_tta.mirror).
Writes demo/results_onnx_parity.txt. Parity is recomputed every run. Latency is measured once per (ONNX file, this script,
onnxruntime version) on mains power, kept in data/onnx_timing.json and reused, so reruns give the same results file.
"""
import csv
import ctypes
import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
DATA = ROOT / "data"
sys.path.insert(0, str(DEMO))
import numpy as np
import onnxruntime as ort
import torch
import live_v2 as lv
import mirror_tta as mt
from export_onnx import ONNX_FILE, frozen_weights_sha, sha
from freeze_v1 import cpu_name
from model_local import WEIGHTS, build_model
from round_trip import FOLDER

GOLDEN = DATA / "v1_golden_logits.npz"
CLIP_LIST = DATA / "round_trip_results.csv"
LATENCY = DEMO / "results_mirror_latency.txt"
TIMING = DATA / "onnx_timing.json"
RESULTS = DEMO / "results_onnx_parity.txt"
TOLERANCE, WARMUP, REPEATS = 1e-3, 3, 3


def stop(message):
    sys.exit(f"STOP: {message}")


def session(threads=None):
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(ONNX_FILE), options, providers=["CPUExecutionProvider"])


def on_mains():
    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("rest", ctypes.c_byte * 11)]
    status = Status()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))) and status.ac == 1


def measure(singles, pairs):
    """[{threads, batch, median, mean, p95}] in ms; only session.run is timed."""
    out = []
    for threads, label in ((1, "1"), (None, "default")):
        s = session(threads)
        for batch, inputs in ((1, singles), (2, pairs)):
            for x in inputs[:WARMUP]:
                s.run(["logits"], {"pose": x})
            ms = []
            for _ in range(REPEATS):
                for x in inputs:
                    started = time.perf_counter()
                    s.run(["logits"], {"pose": x})
                    ms.append(1000 * (time.perf_counter() - started))
            out.append({"threads": label, "batch": batch, "n": len(ms), "median": float(np.median(ms)),
                        "mean": float(np.mean(ms)), "p95": float(np.percentile(ms, 95))})
            print(f"timed: intra-op threads {label}, batch {batch}: median {out[-1]['median']:.1f} ms", flush=True)
    return out


def compare(name, onnx_logits, reference, temperature):
    """One table row and whether G4 holds."""
    difference = np.abs(onnx_logits - reference)
    n = len(reference)
    top1 = int((onnx_logits.argmax(1) == reference.argmax(1)).sum())
    five = sum(set(np.argsort(-a)[:5]) == set(np.argsort(-b)[:5]) for a, b in zip(onnx_logits, reference))
    p, q = (torch.softmax(torch.from_numpy(np.asarray(v, np.float64)) / temperature, 1).numpy() for v in (onnx_logits, reference))
    best, rows = reference.argmax(1), np.arange(n)
    dp = float(np.abs(p[rows, best] - q[rows, best]).max())
    ok = bool(difference.max() <= TOLERANCE)
    return (f"{name:<52}{difference.max():>10.3g}{difference.mean():>11.3g}{f'{top1}/{n}':>10}{f'{five}/{n}':>10}{dp:>12.3g}   "
            f"{'PASS' if ok else 'FAIL'}"), ok


def main():
    if sha(WEIGHTS) != frozen_weights_sha():
        stop("the weights differ from demo/RECOGNISER_V1.md")
    if not ONNX_FILE.exists():
        stop(f"{ONNX_FILE} is missing (run demo/export_onnx.py)")
    checks = ["PASS  weights SHA256 equals demo/RECOGNISER_V1.md"]
    base = session()
    io = [f"  {kind}: {v.name} {v.shape} {v.type}" for kind, values in (("input", base.get_inputs()), ("output", base.get_outputs())) for v in values]
    if [v.name for v in base.get_inputs()] != ["pose"] or [v.name for v in base.get_outputs()] != ["logits"]:
        stop(f"unexpected input or output names: {io}")
    checks.append("PASS  ONNX file loads with input 'pose' and output 'logits'")
    run = lambda x: base.run(["logits"], {"pose": x})[0].astype(np.float64)
    single32 = build_model().float().eval()           # PyTorch float32, only to locate any error
    lv.load_model()                                    # the float64 reference (sets the float64 default)

    with open(CLIP_LIST, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    if len(clips) != 163 or len({r["file"] for r in clips}) != 163:
        stop(f"{len(clips)} clips in {CLIP_LIST.name}, expected 163 distinct")
    poses = [np.load(FOLDER / r["file"]) for r in clips]
    if not all(lv.has_hand(a) for a in poses):
        stop("a clip has no hand")
    x = [lv.preprocess(a).numpy().astype(np.float32)[None] for a in poses]
    xm = [lv.preprocess(mt.mirror(a)).numpy().astype(np.float32)[None] for a in poses]
    pairs = [np.concatenate([a, b]) for a, b in zip(x, xm)]

    golden = np.load(GOLDEN)
    ids = golden["clip_id"].tolist()
    if ids != [Path(r["file"]).stem for r in clips[:len(ids)]] or len(ids) != 20:
        stop("the golden clips are not the first 20 rows of round_trip_results.csv")
    ref = np.concatenate([lv.sign_logits(a).numpy() for a in poses])
    ref_v2 = np.concatenate([lv.sign_logits(a, True).numpy() for a in poses[:20]])
    g_orig = float(np.abs(ref[:20] - golden["logits_original"]).max())
    g_v2 = float(np.abs(ref_v2 - golden["logits_v2"]).max())
    if not (g_orig < 1e-9 and g_v2 < 1e-9):
        stop(f"PyTorch logits differ from the golden file: default {g_orig}, V2 {g_v2}")
    checks.append(f"PASS  PyTorch default and V2 logits equal data\\v1_golden_logits.npz (max abs diff {g_orig:.2g} and {g_v2:.2g}, < 1e-9)")

    one = np.concatenate([run(a) for a in x])
    mirrored = np.concatenate([run(a) for a in xm[:20]])
    v2_separate = (one[:20] + mirrored) / 2
    both = np.stack([run(p) for p in pairs[:20]])
    v2_batch = (both[:, 0] + both[:, 1]) / 2
    gap = float(np.abs(v2_batch - v2_separate).max())
    if not gap <= TOLERANCE:
        stop(f"V2 from one batch-2 call and from two calls differ by {gap}")
    checks.append(f"PASS  V2 through one batch-2 call agrees with two separate calls (max abs diff {gap:.3g})")

    T = lv.load_calibration()["temperature"]
    header = f"{'set':<52}{'max |d|':>10}{'mean |d|':>11}{'top-1':>10}{'top-5 set':>10}{'max |dp1|':>12}   G4"
    rows = [compare("(a) 20 golden, default", one[:20], ref[:20], T),
            compare("(a) 20 golden, V2, one batch-2 call", v2_batch, ref_v2, T),
            compare("(a) 20 golden, V2, two calls", v2_separate, ref_v2, T),
            compare("(b) 163 demo clips, default", one, ref, T)]
    g4 = all(ok for _, ok in rows)
    with torch.no_grad():
        f32 = np.concatenate([single32(torch.from_numpy(a)).numpy() for a in x]).astype(np.float64)
        f32_v2 = (f32[:20] + np.concatenate([single32(torch.from_numpy(a)).numpy() for a in xm[:20]]).astype(np.float64)) / 2
    extra = [compare("ONNX float32 vs PyTorch float32, 163 default", one, f32, T)[0],
             compare("ONNX float32 vs PyTorch float32, 20 V2", v2_separate, f32_v2, T)[0],
             compare("PyTorch float32 vs PyTorch float64, 163 default", f32, ref, T)[0],
             compare("PyTorch float32 vs PyTorch float64, 20 V2", f32_v2, ref_v2, T)[0]]

    print("\n".join([header, *[r for r, _ in rows], f"G4: {'PASS' if g4 else 'FAIL'}", *extra, *checks]), flush=True)
    key = f"{sha(ONNX_FILE)} {sha(__file__)} {ort.__version__}"
    saved = json.loads(TIMING.read_text(encoding="utf-8")) if TIMING.exists() else None
    if saved is None or saved["key"] != key:
        if not on_mains():
            stop("not on mains power; plug in before timing")
        saved = {"key": key, "date": time.strftime("%Y-%m-%d %H:%M"), "rows": measure(x, pairs)}
        TIMING.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")

    latency = LATENCY.read_text(encoding="utf-8").splitlines()
    pytorch = [l for l in latency if l.startswith("(i) model forward only") and "ratio" not in l]
    conditions = [l for l in latency if l.startswith("CPU:")]
    text = ["ONNX PARITY (G4) AND ONNX RUNTIME LATENCY, RECOGNISER V1", "",
            f"CPU: {cpu_name()} ({os.cpu_count()} logical processors)",
            f"Python {platform.python_version()}, " + ", ".join(f"{n} {metadata.version(n)}" for n in
                                                              ("torch", "onnx", "onnxruntime", "onnxscript", "numpy", "protobuf")),
            "ONNX file (weights\\stgcn_v1.onnx, holds the released weights, not committed):", *io,
            f"  opset {session_opset()}, exported by demo\\export_onnx.py (torch.export based exporter); CPUExecutionProvider", "",
            f"PARITY. d = ONNX logits - PyTorch float64 logits (unless the row says otherwise); G4 passes when max |d| <= {TOLERANCE:g}.",
            f"max |dp1| = largest difference in the calibrated probability of the reference's top-1 word, T = {T!r} (demo\\calibration.json).",
            f"Clips: (a) {len(ids)}, (b) {len(clips)}.", "", header, *[r for r, _ in rows], "",
            f"G4 (logit tolerance {TOLERANCE:g}): {'PASS' if g4 else 'FAIL'}", "",
            "Where the difference comes from (diagnostic, not part of G4; the last column applies the same 1e-3):", header, *extra, "",
            f"LATENCY, model only, ms. ONNX Runtime: float32, {WARMUP} warm-up calls, then {len(clips)} clips x {REPEATS} repeats per line; "
            f"measured {saved['date']} on mains power.",
            f"{'intra-op threads':<20}{'batch':>6}{'n':>6}{'median':>10}{'mean':>10}{'p95':>10}"]
    text += [f"{r['threads']:<20}{r['batch']:>6}{r['n']:>6}{r['median']:>10.1f}{r['mean']:>10.1f}{r['p95']:>10.1f}" for r in saved["rows"]]
    text += ["('default' = onnxruntime's own choice. batch 2 = original and mirrored clip in one call.)", "",
             "PyTorch for comparison, copied from demo\\results_mirror_latency.txt (columns: mode, n, median, mean, p95; "
             "default = one batch-1 call, --mirror = two batch-1 calls):", *conditions, *pytorch, "",
             "SELF-CHECKS", *checks, f"PASS  clip counts: golden {len(ids)}, demo {len(clips)}", "", "SHA256"]
    text += [f"  {sha(p)}  {p.relative_to(ROOT)}" for p in (WEIGHTS, ONNX_FILE, DEMO / "export_onnx.py", DEMO / "onnx_parity.py", GOLDEN, LATENCY)]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    if RESULTS.exists() and RESULTS.read_bytes() != blob:
        stop(f"{RESULTS.name} exists and this run differs from it; not overwriting")
    RESULTS.write_bytes(blob)
    print(blob.decode("utf-8"))
    print("results SHA256:", hashlib.sha256(blob).hexdigest())


def session_opset():
    import onnx
    return next(o.version for o in onnx.load(str(ONNX_FILE)).opset_import if o.domain == "")


if __name__ == "__main__":
    main()
