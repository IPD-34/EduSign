"""Latency of the live recogniser with and without --mirror, on the 163 demo clips.
    python demo/mirror_latency.py
Clips: data/round_trip_results.csv, landmarks in data/manasi_landmarks/ (some are from the training split: accuracy here is
not evidence). The code measured is live_v2.py's own (sign_logits, sign_scores, hand_coverage, answer_lines), with
demo/calibration.json by default and data/calibration_val_mirror.json with mirroring. Timed per clip: (i) the model
forward only (inputs prepared beforehand; with mirroring two forwards and their mean); (ii) preprocessing + forward +
calibration (sign_scores, hand coverage and the screen lines). MediaPipe, the camera and loading the files are not timed.
3 warm-up clips are discarded, then all clips, 3 repeats, both modes on each clip, the order alternating by repeat.
The first run writes demo/results_mirror_latency.txt. A second run does not overwrite it: it checks that the accuracy
numbers are the same and prints its own timings.
"""
import csv
import os
import platform
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import live_v2 as lv
import mirror_tta as mt
from dataset_local import DATA, preprocess
from round_trip import ALIAS, FOLDER, key

REPORT = DEMO / "results_mirror_latency.txt"
N, WARMUP, REPEATS, P15_CLIPS = 163, 3, 3, 20
MODES = ("default", "--mirror")
ACCURACY = "ACCURACY ON THE 163 CLIPS"


def cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")
    return [f"PASS  {name}" for name, _ in checks]


def reproduce_p15():
    d = np.load(mt.SETS["test"][0])
    saved = (np.load(mt.unit_path("test", 0))["orig"] + np.load(mt.unit_path("test", 0))["mir"]) / 2
    worst = 0.0
    for i, c in enumerate(d["clip_id"][:P15_CLIPS].tolist()):
        logits = lv.sign_logits(np.load(mt.SETS["test"][1] / f"{c}.npy"), mirror=True).numpy()[0]
        worst = max(worst, float(np.abs(logits - saved[i]).max()))
    ok = set(d["signer"][:P15_CLIPS].tolist()) == {"P15"} and worst < 1e-9
    return (f"live_v2's mirror logits on {P15_CLIPS} P15 clips reproduce the saved V2 logits of mirror_tta.py: maximum absolute difference {worst:.2g} (required < 1e-9)", ok)


def forward_only(model, x, xm, mirror):
    t = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        if mirror:
            logits = (logits + model(xm)) / 2
    return 1000 * (time.perf_counter() - t)


def full(poses, calibration, mirror):
    t = time.perf_counter()
    top5 = lv.sign_scores(poses, calibration["temperature"], mirror)
    result = {"top5": top5, "coverage": lv.hand_coverage(poses), "conf": None if top5 == lv.NO_SIGN else top5[0][1]}
    lv.answer_lines(result, calibration)
    return 1000 * (time.perf_counter() - t), top5


def main():
    model, _ = lv.load_model()
    calibration = {"default": lv.load_calibration(), "--mirror": lv.load_calibration(lv.MIRROR_CALIBRATION)}
    if not all(calibration.values()):
        sys.exit("STOP: a calibration file is missing")
    with open(DATA / "round_trip_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    poses = [np.load(FOLDER / r["file"]) for r in rows]
    targets = [ALIAS.get(key(r["word"]), key(r["word"])) for r in rows]
    hands = [lv.has_hand(a) for a in poses]
    lines = check([(f"{len(rows)} clips (required {N}), {len({r['file'] for r in rows})} distinct landmark files", len(rows) == N and len({r['file'] for r in rows}) == N),
                   reproduce_p15()])

    inputs = [(preprocess(a).unsqueeze(0), preprocess(mt.mirror(a)).unsqueeze(0)) if h else None for a, h in zip(poses, hands)]
    for i in [i for i in range(N) if hands[i]][:WARMUP]:
        for mode in MODES:
            forward_only(model, *inputs[i], mode == "--mirror")
            full(poses[i], calibration[mode], mode == "--mirror")
    times = {(mode, part): [] for mode in MODES for part in ("forward", "full")}
    answers = {}
    for repeat in range(REPEATS):
        order = MODES if repeat % 2 == 0 else MODES[::-1]
        for i in range(N):
            for mode in order:
                if hands[i]:
                    times[mode, "forward"].append(forward_only(model, *inputs[i], mode == "--mirror"))
                    ms, top5 = full(poses[i], calibration[mode], mode == "--mirror")
                    times[mode, "full"].append(ms)
                else:
                    top5 = lv.NO_SIGN
                answers.setdefault((mode, repeat), []).append([] if top5 == lv.NO_SIGN else [key(w) for w, _ in top5])
        print(f"repeat {repeat + 1}/{REPEATS} done", file=sys.stderr, flush=True)
    lines += check([("every repeat gives the same top-5 words in both modes", all(answers[m, r] == answers[m, 0] for m in MODES for r in range(REPEATS)))])

    stats = {k: (float(np.median(v)), float(np.mean(v)), float(np.percentile(v, 95))) for k, v in times.items()}
    head = ["LATENCY OF THE LIVE RECOGNISER, DEFAULT AND --mirror, ON THE 163 DEMO CLIPS", "",
            f"CPU: {cpu_name()} ({os.cpu_count()} logical processors); torch {torch.__version__}, float64, CPU, single process, torch threads {torch.get_num_threads()}",
            f"{N} clips, {sum(hands)} with a hand (the others return '{lv.NO_SIGN}' without running the model and are not timed); {WARMUP} warm-up clips discarded; {REPEATS} repeats",
            f"default: calibration.json {calibration['default']}", f"--mirror: calibration_val_mirror.json {calibration['--mirror']}",
            "Not timed: camera, MediaPipe landmark extraction, file loading.", ""]
    timing = [f"{'time per clip, ms':<44}{'mode':<10}{'measurements':>13}{'median':>9}{'mean':>9}{'p95':>9}"]
    for part, label in (("forward", "(i) model forward only"), ("full", "(ii) preprocessing + forward + calibration")):
        for mode in MODES:
            timing.append(f"{label:<44}{mode:<10}{len(times[mode, part]):>13}" + "".join(f"{v:>9.1f}" for v in stats[mode, part]))
        ratio = [b / a for a, b in zip(stats["default", part], stats["--mirror", part])]
        timing.append(f"{label:<44}{'ratio':<10}{'':>13}" + "".join(f"{v:>9.2f}" for v in ratio))
    accuracy = [ACCURACY, "These clips are not an unseen-signer test (some are from the training split), so accuracy here is not evidence.",
                f"{'mode':<10}{'clips':>6}{'top-1':>16}{'top-5':>16}"]
    for mode in MODES:
        one = sum(a[:1] == [t] for a, t in zip(answers[mode, 0], targets))
        five = sum(t in a for a, t in zip(answers[mode, 0], targets))
        accuracy.append(f"{mode:<10}{N:>6}{f'{one}/{N} {100 * one / N:.2f}%':>16}{f'{five}/{N} {100 * five / N:.2f}%':>16}")
    print("\n".join(head + timing + [""] + accuracy))
    if REPORT.exists():
        first = REPORT.read_text(encoding="utf-8").split(ACCURACY, 1)[1].split("\n\n", 1)[0]
        same = (ACCURACY + first).strip() == "\n".join(accuracy).strip()
        check([("this second run gives the same accuracy numbers as the results file", same)])
    else:
        import hashlib
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        text = head + timing + [""] + accuracy + [""] + lines + ["", "SHA256"]
        text += [f"  {sha(p)}  data\\{p.name}" for p in (DATA / "round_trip_results.csv", lv.MIRROR_CALIBRATION, mt.SETS["test"][0])]
        text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("mirror_latency.py", "live_v2.py", "mirror_tta.py", "calibration.json", "dataset_local.py", "model_local.py")]
        REPORT.write_bytes(("\n".join(text) + "\n").encode("utf-8"))
        print("first run: results written; run again to check the accuracy numbers")
    print(f"SHA256 of {REPORT.name}: {__import__('hashlib').sha256(REPORT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
