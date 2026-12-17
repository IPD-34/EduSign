"""Freeze recogniser v1 (record only): hashes, versions, golden logits and known gaps. Changes nothing in the recogniser.
    python demo/freeze_v1.py            # write demo/RECOGNISER_V1.md and data/v1_golden_logits.npz
    python demo/freeze_v1.py --verify   # recompute everything and compare; prints OK, or the differences and exits 1
    python demo/freeze_v1.py --refreeze # like the default, but may overwrite RECOGNISER_V1.md (never the golden file)
Golden logits: the first 20 clips of data/round_trip_results.csv (landmarks in data/manasi_landmarks/, as in
mirror_latency.py; the document records the SHA256 of their newline-joined ids, not the ids), through live_v2.sign_logits: original, and V2 (mean of original and mirrored). float64, CPU. Neither file
is overwritten if a new run gives something else: the run stops.
"""
import argparse
import csv
import difflib
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
DATA = ROOT / "data"
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import live_v2 as lv
import mirror_tta as mt
import model_local
from enrol_features_test_signers import npz_bytes
from round_trip import FOLDER

DOC = DEMO / "RECOGNISER_V1.md"
GOLDEN = DATA / "v1_golden_logits.npz"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
CAL_DEFAULT, CAL_MIRROR = DEMO / "calibration.json", DEMO / "calibration_mirror.json"
CAL_VAL, CAL_VAL_MIRROR = DATA / "calibration_val.json", DATA / "calibration_val_mirror.json"   # where the two above come from
CAL_OLD = DEMO / "calibration_old_test300.json"                                                    # superseded default
CLIPS = 20


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def show(path):
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def stop_unless(name, ok, lines):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        sys.exit("STOP: self-check failed, nothing written")
    lines.append(f"- PASS: {name}")


def rows():
    with open(DATA / "round_trip_results.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))[:CLIPS]


def golden():
    """(npz bytes, ids, original, v2, mirrored-only-pass) through the live code."""
    model, _ = lv.load_model()
    ids, orig, mirrored, v2 = [], [], [], []
    for r in rows():
        a = np.load(FOLDER / r["file"])
        ids.append(Path(r["file"]).stem)
        orig.append(lv.sign_logits(a).numpy()[0])
        with torch.no_grad():
            mirrored.append(model(lv.preprocess(mt.mirror(a)).unsqueeze(0)).numpy()[0])
        v2.append(lv.sign_logits(a, mirror=True).numpy()[0])
    orig, mirrored, v2 = np.stack(orig), np.stack(mirrored), np.stack(v2)
    assert orig.dtype == v2.dtype == np.float64
    blob = npz_bytes({"clip_id": np.array(ids), "logits_original": orig, "logits_mirrored": mirrored, "logits_v2": v2})
    return blob, ids, orig, mirrored, v2


# files opened and modules loaded by live_v2 in one mode, found by running it
PROBE = r'''
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
root, demo, clip, mirror = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
sys.path.insert(0, str(demo))
import numpy as np
poses = np.load(clip)
opened = set()
def hook(event, args):
    if event == "open" and isinstance(args[0], str):
        opened.add(args[0])
sys.addaudithook(hook)
import live_v2 as lv
lv.load_model()
lv.load_calibration(lv.MIRROR_CALIBRATION if mirror else lv.CALIBRATION)
if mirror:
    import mirror_tta
lv.sign_scores(poses, 1.0, mirror)
opened |= {getattr(m, "__file__", None) or "" for m in list(sys.modules.values())}
found = set()
for name in opened:
    p = Path(name)
    if not name or not p.is_file():
        continue
    p = p.resolve()
    if p.is_relative_to(root) and not {".venv", "__pycache__"} & set(p.parts):
        found.add(p.relative_to(root).as_posix())
print(json.dumps(sorted(found)))
'''


def loaded_files(mirror):
    out = subprocess.run([sys.executable, "-B", "-c", PROBE, str(ROOT), str(DEMO), str(FOLDER / rows()[0]["file"]), "1" if mirror else "0"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def ignored(rel):
    """Excluded by an ignore rule, so absent from a fresh clone (git check-ignore only reads)."""
    return subprocess.run(["git", "check-ignore", "-q", "--no-index", rel], cwd=ROOT).returncode == 0


def cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def build():
    """(document text, golden npz bytes). Stops on a failed self-check."""
    lines = []
    stop_unless(f"vocab.json SHA256 equals {VOCAB_SHA256}", sha(VOCAB) == VOCAB_SHA256, lines)
    stop_unless("data/gloss_list.txt (the word list live_v2 loads) equals vocab.json's list, in order",
                json.loads(VOCAB.read_text(encoding="utf-8")) == model_local.load_gloss_list(), lines)
    stop_unless("live_v2's calibration files are demo/calibration.json (default) and demo/calibration_mirror.json (--mirror)",
                lv.CALIBRATION.resolve() == CAL_DEFAULT and lv.MIRROR_CALIBRATION.resolve() == CAL_MIRROR, lines)
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    stop_unless("demo/calibration.json carries the values of data/calibration_val.json", read(CAL_DEFAULT) == read(CAL_VAL), lines)
    stop_unless("demo/calibration_mirror.json is a byte copy of data/calibration_val_mirror.json", CAL_MIRROR.read_bytes() == CAL_VAL_MIRROR.read_bytes(), lines)
    blob, ids, orig, mirrored, v2 = golden()
    stop_unless("V2 golden logits equal (original + mirrored) / 2 of the two passes exactly", np.array_equal(v2, (orig + mirrored) / 2), lines)

    # comparisons with saved outputs
    probs = torch.softmax(torch.from_numpy(orig), dim=1).numpy()
    with open(DATA / "round_trip_full.csv", newline="", encoding="utf-8") as f:
        saved = {Path(r["file"]).stem: r for r in csv.DictReader(f)}
    worst = max(float(np.abs(np.sort(probs[i])[::-1][:5] - [float(x) for x in saved[c]["top5_raw_probs"].split(" | ")]).max()) for i, c in enumerate(ids))
    stop_unless(f"all 20 clips: top-5 softmax probabilities of the default logits reproduce data/round_trip_full.csv (saved probabilities, not logits), max abs diff {worst:.2g} < 1e-9",
                worst < 1e-9, lines)
    e300 = np.load(DATA / "features_eval300.npz")
    where = {c: i for i, c in enumerate(e300["clip_id"].tolist())}
    both = [(i, where[c]) for i, c in enumerate(ids) if c in where]
    with open(DATA / "sealed_signers_index.csv", newline="", encoding="utf-8") as f:
        sealed = [r["clip_id"] for r in csv.DictReader(f)]
    sboth = [(i, sealed.index(c)) for i, c in enumerate(ids) if c in sealed]
    stop_unless(f"saved logits exist for {len(both)} of the 20 clips in data/features_eval300.npz and {len(sboth)} in data/mirror_confirm_progress (mirror confirmation)",
                len(both) + len(sboth) > 0, lines)
    for i, j in both:
        d = float(np.abs(orig[i] - e300["logits"][j]).max())
        stop_unless(f"row {i + 1}: default logits against data/features_eval300.npz, max abs diff {d:.2g} < 1e-9", d < 1e-9, lines)
    for i, j in sboth:
        unit = np.load(mt.DATA / "mirror_confirm_progress" / f"{mt.stamp()}_sealed_{j // mt.BATCH:02d}.npz")
        a, m = unit["orig"][j % mt.BATCH], unit["mir"][j % mt.BATCH]
        d, d2 = float(np.abs(orig[i] - a).max()), float(np.abs(v2[i] - (a + m) / 2).max())
        stop_unless(f"row {i + 1}: default logits against the mirror confirmation's saved logits, max abs diff {d:.2g}; V2 against its saved V2, {d2:.2g} (both < 1e-9)",
                    d < 1e-9 and d2 < 1e-9, lines)

    files = {False: loaded_files(False), True: loaded_files(True)}
    cals = [(CAL_DEFAULT, "default mode (mirror off): val-fitted values"), (CAL_MIRROR, "--mirror"),
            (CAL_VAL, "not loaded (source of calibration.json)"), (CAL_VAL_MIRROR, "not loaded (source of calibration_mirror.json)"),
            (CAL_OLD, "not loaded: SUPERSEDED default, fitted on the 300 test clips")]
    values = {p: read(p) for p, _ in cals}
    main_files = [model_local.WEIGHTS, VOCAB, model_local.GLOSS_FILE, CAL_DEFAULT, CAL_MIRROR, CAL_OLD, CAL_VAL, CAL_VAL_MIRROR, DEMO / "live_v2.py", DEMO / "mirror_tta.py", DEMO / "freeze_v1.py",
                  ROOT / ".gitignore"]

    t = ["# Recogniser v1 (frozen record)", "", "Written by `demo/freeze_v1.py`; check with `python demo/freeze_v1.py --verify`. It records, it does not change anything.",
         "", "**Default mode = mirror OFF.** Mirror averaging is opt-in (`--mirror`).", "", "## Run", "", "```powershell",
         r".venv\Scripts\python.exe demo\live_v2.py", "```", "", "```powershell", r".venv\Scripts\python.exe demo\live_v2.py --mirror", "```", "",
         "## Files", "", "| file | bytes | SHA256 |", "|---|---|---|"]
    t += [f"| `{show(p) if p != VOCAB else '~/Downloads/vocab.json'}` | {Path(p).stat().st_size} | `{sha(p)}` |" for p in main_files]
    t += ["", "`vocab.json` is not read by `live_v2.py`: it reads `data/gloss_list.txt`, which holds the same words in the same order.",
          "", "## Calibration", "", "| file | T | min_coverage | conf_threshold | loaded today by |", "|---|---|---|---|---|"]
    t += [f"| `{show(p)}` | {values[p]['temperature']!r} | {values[p]['min_coverage']!r} | {values[p]['conf_threshold']!r} | {who} |" for p, who in cals]
    t += ["", "`min_coverage` is applied only with `--quality-gate`.", "",
          "Superseded: default mode used `calibration_old_test300.json` (the former `demo/calibration.json`) until this freeze, and `--mirror` read "
          "`data/calibration_val_mirror.json` directly.", "", "## Environment", "",
          f"- Python {platform.python_version()}", f"- torch {torch.__version__}", f"- numpy {np.__version__}",
          f"- mediapipe {__import__('mediapipe').__version__}", f"- CPU: {cpu_name()} ({os.cpu_count()} logical processors)",
          f"- torch threads: {torch.get_num_threads()}; float64, CPU", "",
          "## Files of this repository that `live_v2.py` loads", "",
          "Found by running it on one saved clip in each mode. Not listed: Python and package files under `.venv` (MediaPipe's own model files are among them; "
          "they are loaded when the camera path starts), and `demo/replay.py`, which is loaded only with `--skeleton-only`.", "",
          "| file | default | --mirror | in a fresh clone | SHA256 |", "|---|---|---|---|---|"]
    for rel in sorted(set(files[False]) | set(files[True])):
        t.append(f"| `{rel}` | {'yes' if rel in files[False] else 'no'} | {'yes' if rel in files[True] else 'no'} | {'no (ignored)' if ignored(rel) else 'yes, once committed'} | `{sha(ROOT / rel)}` |")
    missing = [rel for rel in files[True] if ignored(rel)]
    t += ["", "## Golden logits", "", f"`data/v1_golden_logits.npz` (local, never committed), SHA256 `{sha_bytes(blob)}`.",
          "Arrays: `clip_id`, `logits_original`, `logits_mirrored`, `logits_v2` (20 x 2731, float64). Reference for the later ONNX parity check (G4, tolerance 1e-3).", "",
          f"Clips: the first {CLIPS} rows of `data/round_trip_results.csv`, in order. SHA256 of their newline-joined ids: `{sha_bytes(chr(10).join(ids).encode())}`."]
    t += ["", "## Known gaps (reported, not fixed)", "",
          f"**(a) Does a fresh clone have every file `--mirror` needs? {'NO' if missing else 'YES'}.** Excluded by ignore rules: {', '.join(f'`{m}`' for m in missing) or 'none'} "
          "(how to get them: \"Clean install\" in `demo/README.md`). Files marked \"yes, once committed\" still have to be committed; this record does not check that.",
          f"**(b) Is the default calibration the val-fitted one of the reported numbers? {'YES' if values[CAL_DEFAULT] == values[CAL_VAL] else 'NO'}.** "
          f"`demo/calibration.json`: T = {values[CAL_DEFAULT]['temperature']!r}. `data/calibration_val.json`: T = {values[CAL_VAL]['temperature']!r}.",
          f"**(c) Does the `--mirror` confidence threshold differ from the default one? {'YES' if values[CAL_MIRROR]['conf_threshold'] != values[CAL_DEFAULT]['conf_threshold'] else 'NO'}.** "
          f"`--mirror`: {values[CAL_MIRROR]['conf_threshold']!r}. Default: {values[CAL_DEFAULT]['conf_threshold']!r}.",
          "", "## Self-checks", ""] + lines
    return "\n".join(t) + "\n", blob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="recompute and compare with RECOGNISER_V1.md")
    parser.add_argument("--refreeze", action="store_true", help="allow overwriting RECOGNISER_V1.md (the golden file is never overwritten)")
    parser.add_argument("--golden-hash", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.golden_hash:
        print(sha_bytes(golden()[0]))
        return
    text, blob = build()
    if args.verify:
        old = DOC.read_text(encoding="utf-8")
        problems = [l for l in difflib.unified_diff(old.splitlines(), text.splitlines(), "recorded", "recomputed", lineterm="", n=0)]
        if not GOLDEN.exists() or sha(GOLDEN) != sha_bytes(blob):
            problems.append(f"data/v1_golden_logits.npz on disk: {sha(GOLDEN) if GOLDEN.exists() else 'missing'}, recomputed: {sha_bytes(blob)}")
        if problems:
            print("MISMATCH")
            print("\n".join(problems))
            sys.exit(1)
        print("OK")
        return
    second = subprocess.run([sys.executable, "-B", __file__, "--golden-hash"], capture_output=True, text=True, check=True).stdout.split()[-1]
    print(f"golden step, run 1: {sha_bytes(blob)}\ngolden step, run 2 (new process): {second}")
    if second != sha_bytes(blob):
        sys.exit("STOP: the golden step is not repeatable, nothing written")
    for path, new in ((GOLDEN, blob), (DOC, text.encode("utf-8"))):
        if path.exists() and path.read_bytes() != new and not (path == DOC and args.refreeze):
            sys.exit(f"STOP: {path} exists and differs; not overwriting it")
        path.write_bytes(new)
    print(f"wrote {DOC} and {GOLDEN}")


if __name__ == "__main__":
    main()
