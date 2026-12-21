"""Unattended, resumable driver of the whole training experiment. It only calls the existing scripts as subprocesses; no logic of theirs is rewritten.

    .venv_train\\Scripts\\python.exe demo\\run_training_pipeline.py --dry-run
    .venv_train\\Scripts\\python.exe demo\\run_training_pipeline.py                 # the full pipeline, stages 1-6
    .venv_train\\Scripts\\python.exe demo\\run_training_pipeline.py --stages 2,3     # only the two trainings

Stages (0 always runs first; a stage skips itself when its output exists and is complete, and the skip and its reason are printed and logged):
 0 preflight   counts only (finished chunks, clips, held-out clips, classes), GPU name, free disk; refuses when there are 0 held-out clips.
 1 reproduce   eval_checkpoint.py, released weights, float64, the test signers; pooled default top-1/top-5 must equal the pooled line of
               demo/results_test_signers_baseline.txt (read from the file). A mismatch STOPs the pipeline: the evaluation chain is not trusted.
 2 baseline    train_stgcn.py --variant baseline (float32, --device, --epochs, --seed, --batch-size, --data-dir, --max-clips); <out-dir>/baseline_seed<seed>
 3 mirror      the same with --variant mirror;                                                                                  <out-dir>/mirror_seed<seed>
 4 evaluate    eval_checkpoint.py: baseline best.pt (A) vs mirror best.pt (B), float32, --device; and the released weights as a reference.
 5 export      export_onnx_candidate.py for BOTH best.pt files -> stgcn_v2_baseline.onnx and stgcn_v2_mirror.onnx (+ parity). RULE (also logged): each
               best.pt is the epoch with the highest held-out VALIDATION top-1 from training; nothing is selected on the test set, both are exported.
 6 summary     <eval-dir>/pipeline_summary.txt, aggregate numbers only.
Resume: a stage with a resume.pt that has not reached --epochs continues with train_stgcn.py --resume; finished stages are skipped. Stops at the first
error with the failing command and its last 20 lines in the log. Nothing is ever deleted; stgcn_v1.onnx is never written; there is no --allow-sealed.
The log (<out-dir>/pipeline_log.txt) and every result hold aggregate numbers only.
"""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

import train_stgcn as t

torch.set_num_threads(1)
ROOT, DATA = t.ROOT, t.DATA
WEIGHTS_DIR = ROOT / "weights"
RELEASED = WEIGHTS_DIR / "ASL_citizen_stgcn_weights.pt"
BASELINE_FILE = DEMO / "results_test_signers_baseline.txt"
STAGE_NAMES = {1: "reproduce", 2: "train baseline", 3: "train mirror", 4: "evaluate", 5: "export", 6: "summary"}
VARIANTS = {2: "baseline", 3: "mirror"}
MIN_FREE_GB = 5                                           # my choice: checkpoints are small, this only guards against a nearly full disk
TEST_CLIPS = 1500

# eval_checkpoint.table() right-aligns every cell "<count>/<clips> <percent>%" in 16 characters, so a 16-character cell such as "1231/1500 82.07%"
# leaves NO space before the next cell: the fields are separated by "%" and optional white space, never by a required space.
CELL = r"(\d+)/\d+ [\d.]+%"
TWO_CELLS = re.compile(r"^pooled\s+(\d+)\s+" + CELL + r"\s*" + CELL, re.M)
FOUR_CELLS = re.compile(r"^pooled\s+(\d+)\s+" + r"\s*".join([CELL] * 4), re.M)


# ---- results text

def expected_baseline(path=BASELINE_FILE):
    """(clips, top-1 count, top-5 count) of the pooled line of the baseline results file."""
    match = TWO_CELLS.search(Path(path).read_text(encoding="utf-8"))
    if not match:
        sys.exit(f"STOP: no pooled line in {Path(path).name}")
    return tuple(int(g) for g in match.groups())


def parse_results(text):
    """(clips, [{'clips', 'default1', 'default5', 'mirror1', 'mirror5'} per checkpoint table in the file, in order])."""
    set_line = re.search(r"set: \w+ signers, (\d+) clips", text)
    tables = [dict(zip(("clips", "default1", "default5", "mirror1", "mirror5"), map(int, m.groups()))) for m in FOUR_CELLS.finditer(text)]
    if not set_line or not tables:
        sys.exit("STOP: a results file of eval_checkpoint.py could not be read")
    return int(set_line.group(1)), tables


def paired_section(text):
    """The paired B-minus-A block as printed by eval_checkpoint.main (from its 'PAIRED DIFFERENCES' line to the line before 'per-clip logits')."""
    if "PAIRED DIFFERENCES" not in text or "per-clip logits" not in text:
        sys.exit("STOP: the results file of eval_checkpoint.py has no paired section (was it run without --ckpt-b?)")
    return text[text.index("PAIRED DIFFERENCES"):text.index("per-clip logits")].rstrip()


def read_resume(folder):
    """The resume.pt of a training folder (our own file), or None."""
    path = Path(folder) / "resume.pt"
    return torch.load(path, map_location="cpu", weights_only=False) if path.is_file() else None


def hms(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"


def py(script, *args):
    return [sys.executable, "-I", "-B", str(DEMO / script), *[str(a) for a in args]]


# ---- preflight

def preflight(data_dir):
    """Counts only: {'chunks', 'clips', 'held_clips', 'classes'}. Refuses (SystemExit) with 0 finished chunks or 0 held-out clips."""
    import csv
    chunks = t.finished_chunks(data_dir) if Path(data_dir).is_dir() else {}
    ids, glosses = [], []
    for path in chunks.values():
        with np.load(path) as chunk:
            ids.append(chunk["clip_id"])
            glosses.append(chunk["gloss_id"])
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    glosses = np.concatenate(glosses) if glosses else np.zeros(0, np.int64)
    with open(DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
        participants = [r["Participant ID"] for r in csv.DictReader(f)]
    if len(ids) and int(ids.max()) >= len(participants):
        sys.exit("STOP: a chunk has a clip_id beyond the rows of train.csv")
    held = t.signer_split(participants)
    held_clips = int(sum(participants[int(i)] in held for i in ids))
    counts = {"chunks": len(chunks), "clips": int(len(ids)), "held_clips": held_clips, "classes": int(len(np.unique(glosses)))}
    if held_clips == 0:
        sys.exit(f"STOP: preflight refuses: {counts['clips']} clips in {counts['chunks']} finished chunks, 0 held-out clips "
                 f"(training needs held-out clips for validation)")
    return counts


# ---- the pipeline

class Pipeline:
    def __init__(self, args):
        self.args = args
        self.out_dir = Path(args.out_dir)
        self.eval_dir = Path(args.eval_dir)
        self.onnx_dir = Path(args.onnx_dir)
        self.log_path = self.out_dir / "pipeline_log.txt"
        self.state_path = self.out_dir / "pipeline_state.json"
        self.stage = 0

    # logging and state
    def log(self, message):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [stage {self.stage}] {message}"
        print(line, flush=True)
        if not self.args.dry_run:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def state(self):
        return json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}

    def add_seconds(self, stage, seconds):
        state = self.state()
        state[str(stage)] = round(state.get(str(stage), 0) + seconds, 1)
        temporary = self.state_path.with_name(self.state_path.name + ".tmp")
        temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(temporary, self.state_path)

    # subprocesses
    def run_command(self, command):
        self.log("running: " + " ".join(command))
        tail = collections.deque(maxlen=20)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                   cwd=ROOT, env=env)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                tail.append(line.rstrip())
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
            self.log("stopped by Ctrl+C; run the same command again to continue")
            raise SystemExit(130)
        if code != 0:
            self.log(f"FAILED (exit code {code}): " + " ".join(command))
            self.log("last 20 lines of its output:")
            for line in tail:
                self.log("| " + line)
            sys.exit(f"STOP: a command failed (exit code {code}); see {self.log_path}")

    # paths
    def run_folder(self, stage):
        return self.out_dir / f"{VARIANTS[stage]}_seed{self.args.seed}"

    def results_path(self, name):
        return self.eval_dir / name

    def onnx_paths(self, variant):
        return self.onnx_dir / f"stgcn_v2_{variant}.onnx", self.eval_dir / f"stgcn_v2_{variant}_parity.txt"

    # status of every stage: ("skip" | "run" | "resume", reason)
    def status(self, stage):
        a = self.args
        if stage == 1:
            path = self.results_path("reproduce_released_float64.txt")
            if path.is_file():
                clips, _ = parse_results(path.read_text(encoding="utf-8"))
                return "skip", f"{path.name} exists with {clips} clips (evaluation not repeated; the comparison with the baseline file is still made)"
            return "run", "no result file yet"
        if stage in VARIANTS:
            folder = self.run_folder(stage)
            state = read_resume(folder)
            if state is None:
                return "run", "no resume.pt: a fresh training"
            cfg = state["config"]
            for key, want in (("variant", VARIANTS[stage]), ("seed", a.seed), ("batch_size", a.batch_size), ("dtype", "float32")):
                if cfg[key] != want:
                    sys.exit(f"STOP: {folder} holds a run with another {key} ({cfg[key]}, not {want}); use another --out-dir")
            if a.max_clips and cfg["train_clips"] > a.max_clips:
                sys.exit(f"STOP: {folder} was trained on more clips than --max-clips")
            if state["epoch"] >= a.epochs and (folder / "best.pt").is_file():
                return "skip", f"resume.pt is at epoch {state['epoch']} of {a.epochs} and best.pt exists"
            return "resume", f"resume.pt is at epoch {state['epoch']} of {a.epochs}"
        if stage == 4:
            wanted = [self.results_path("baseline_vs_mirror.txt"), self.results_path("released_float32.txt")]
            if all(p.is_file() for p in wanted):
                return "skip", "both result files exist"
            return "run", "missing: " + ", ".join(p.name for p in wanted if not p.is_file())
        if stage == 5:
            pairs = [self.onnx_paths(v) for v in ("baseline", "mirror")]
            if all(o.is_file() and p.is_file() for o, p in pairs):
                return "skip", "both ONNX files and their parity files exist"
            return "run", "an ONNX file or its parity file is missing"
        if stage == 6:
            path = self.results_path("pipeline_summary.txt")
            if path.is_file() and "complete: yes" in path.read_text(encoding="utf-8"):
                return "skip", "pipeline_summary.txt exists and is complete"
            return "run", "no complete summary yet"

    def check_ready(self, stage):
        """Inputs a stage needs from earlier stages."""
        if stage == 4 or stage == 5:
            for s in (2, 3):
                if not (self.run_folder(s) / "best.pt").is_file():
                    sys.exit(f"STOP: stage {stage} needs {VARIANTS[s]} best.pt, which does not exist yet (run stages 2 and 3)")

    # stages
    def stage_reproduce(self, expected=None, n_clips=None):
        expected = expected or expected_baseline()
        path = self.results_path("reproduce_released_float64.txt")
        if path.is_file():
            self.log("reproduce: result file exists, checking it")                      # the evaluation is not repeated
        else:
            if not RELEASED.is_file():
                sys.exit("STOP: the released weights are missing")
            self.eval_dir.mkdir(parents=True, exist_ok=True)
            self.run_command(self.reproduce_command(path, n_clips))
        clips, tables = parse_results(path.read_text(encoding="utf-8"))
        if clips != expected[0]:
            sys.exit(f"STOP: {path.name} holds {clips} clips but {expected[0]} are expected; it is not a full evaluation (move it away to run again)")
        got = (clips, tables[0]["default1"], tables[0]["default5"])
        self.log(f"reproduce check: got {got[1]}/{got[0]} top-1 and {got[2]}/{got[0]} top-5; expected {expected[1]}/{expected[0]} and "
                 f"{expected[2]}/{expected[0]} (pooled line of {BASELINE_FILE.name})")
        if got != tuple(expected):
            self.log("MISMATCH: the evaluation chain is NOT trusted; the pipeline stops here")
            sys.exit("STOP: the released weights do not reproduce the baseline numbers; the evaluation chain is not trusted (see the log)")
        self.log("reproduce check PASSED")

    def reproduce_command(self, path, n_clips=None):
        command = py("eval_checkpoint.py", "--ckpt", RELEASED, "--dtype", "float64", "--device", self.args.reproduce_device, "--out", path)
        return command + (["--max-clips", str(n_clips)] if n_clips else [])

    def stage_train(self, stage, resume):
        a = self.args
        folder = self.run_folder(stage)
        command = py("train_stgcn.py", "--variant", VARIANTS[stage], "--device", a.device, "--dtype", "float32", "--epochs", a.epochs,
                     "--seed", a.seed, "--batch-size", a.batch_size, "--data-dir", a.data_dir, "--out", folder)
        if a.max_clips:
            command += ["--max-clips", str(a.max_clips)]
        if resume:
            command.append("--resume")
        self.run_command(command)
        state = read_resume(folder)
        if state is None or state["epoch"] < a.epochs:
            sys.exit("STOP: training ended without reaching the requested epochs")
        self.log(f"{VARIANTS[stage]} training finished: {state['epoch']} epochs, best epoch {state['best_epoch']}")

    def stage_evaluate(self):
        a = self.args
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        limit = ["--max-clips", str(a.max_clips)] if a.max_clips else []              # tests only: the first N test-signer clips
        pair = self.results_path("baseline_vs_mirror.txt")
        if not pair.is_file():
            self.run_command(py("eval_checkpoint.py", "--ckpt", self.run_folder(2) / "best.pt", "--ckpt-b", self.run_folder(3) / "best.pt",
                                "--dtype", "float32", "--device", a.device, "--out", pair, *limit))
        reference = self.results_path("released_float32.txt")
        if not reference.is_file():
            self.run_command(py("eval_checkpoint.py", "--ckpt", RELEASED, "--dtype", "float32", "--device", a.device, "--out", reference, *limit))

    def stage_export(self):
        self.log("export rule: each variant's best.pt is the epoch with the highest held-out VALIDATION top-1 from training; "
                 "no checkpoint is chosen on the test set; both variants are exported")
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        for variant, stage in (("baseline", 2), ("mirror", 3)):
            onnx_file, parity = self.onnx_paths(variant)
            if onnx_file.is_file() and parity.is_file():
                self.log(f"{onnx_file.name} skipped: it and its parity file exist")
                continue
            if onnx_file.is_file():
                sys.exit(f"STOP: {onnx_file.name} exists but its parity file does not; nothing is overwritten, check it by hand")
            self.onnx_dir.mkdir(parents=True, exist_ok=True)
            self.run_command(py("export_onnx_candidate.py", "--ckpt", self.run_folder(stage) / "best.pt", "--out", onnx_file, "--parity-out", parity))

    def stage_summary(self, complete_hint=True):
        state = self.state()
        lines = ["PIPELINE SUMMARY (aggregate numbers only: no clip, gloss or participant name)", ""]
        missing = []
        lines.append(f"epochs requested {self.args.epochs}, seed {self.args.seed}, batch size {self.args.batch_size}, training dtype float32")
        for stage in (2, 3):
            resume = read_resume(self.run_folder(stage)) if self.run_folder(stage).is_dir() else None
            name = VARIANTS[stage]
            if resume is None:
                missing.append(f"{name} training")
                lines.append(f"{name}: not trained")
                continue
            history, cfg = resume["history"], resume["config"]
            best = next(h for h in history if h["epoch"] == resume["best_epoch"])
            lines.append(f"{name}: epochs run {len(history)}, best epoch {resume['best_epoch']} (held-out validation top-1 {100 * best['held_out_top1']:.2f}%, "
                         f"information only), last epoch held-out top-1 {100 * history[-1]['held_out_top1']:.2f}%; "
                         f"train clips {cfg['train_clips']}, held-out clips {cfg['held_out_clips']}; training time {hms(sum(h['seconds'] for h in history))}")
        lines += ["", "REPRODUCE CHECK (released weights, float64)"]
        path = self.results_path("reproduce_released_float64.txt")
        if path.is_file():
            clips, tables = parse_results(path.read_text(encoding="utf-8"))
            lines.append(f"pooled default top-1 {tables[0]['default1']}/{clips}, top-5 {tables[0]['default5']}/{clips}")
        else:
            missing.append("reproduce check")
            lines.append("not run")
        lines += ["", "TEST SIGNERS (pooled; counts of clips; float32, device " + self.args.device + ")"]
        pair, reference = self.results_path("baseline_vs_mirror.txt"), self.results_path("released_float32.txt")
        if pair.is_file() and reference.is_file():
            clips, tables = parse_results(pair.read_text(encoding="utf-8"))
            _, ref = parse_results(reference.read_text(encoding="utf-8"))
            for label, row in (("released weights", ref[0]), ("baseline (A)", tables[0]), ("mirror-trained (B)", tables[1])):
                lines.append(f"{label}: default top-1 {row['default1']}/{clips} ({100 * row['default1'] / clips:.2f}%), top-5 {row['default5']}/{clips} "
                             f"({100 * row['default5'] / clips:.2f}%); with test-time mirror V2 top-1 {row['mirror1']}/{clips} "
                             f"({100 * row['mirror1'] / clips:.2f}%), top-5 {row['mirror5']}/{clips} ({100 * row['mirror5'] / clips:.2f}%)")
            text = pair.read_text(encoding="utf-8")
            lines += ["", paired_section(text)]
        else:
            missing.append("evaluation")
            lines.append("not evaluated")
        lines += ["", "ONNX CANDIDATES (parity of the ONNX file with PyTorch float32 of the same checkpoint)"]
        for variant in ("baseline", "mirror"):
            onnx_file, parity = self.onnx_paths(variant)
            if onnx_file.is_file() and parity.is_file():
                found = [l for l in parity.read_text(encoding="utf-8").splitlines() if l.startswith(("max abs", "PASS", "FAIL"))]
                lines.append(f"{onnx_file.name}: " + "; ".join(found))
            else:
                missing.append(f"{variant} export")
                lines.append(f"{variant}: not exported")
        lines += ["", "WALL TIME PER STAGE (all runs of this command added up)"]
        for stage, name in STAGE_NAMES.items():
            if stage < 6:
                lines.append(f"stage {stage} {name}: {hms(state[str(stage)]) if str(stage) in state else 'not run by this driver'}")
        lines += ["", "complete: " + ("yes" if not missing else "no (" + ", ".join(missing) + " missing)"), "END OF SUMMARY"]
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_path("pipeline_summary.txt")
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temporary, path)                         # replaces only an incomplete summary of an earlier run (status() skips a complete one)
        self.log(f"wrote {path.name}, complete: {'yes' if not missing else 'no'}")

    # whole run
    def plan(self, stages):
        lines = ["PLAN"]
        for stage in stages:
            status, reason = self.status(stage)
            verb = {"skip": "SKIP", "run": "RUN", "resume": "RESUME"}[status]
            lines.append(f"  stage {stage} {STAGE_NAMES[stage]}: {verb} ({reason})")
            if stage == 1 and status == "run":
                lines.append("    command: " + " ".join(self.reproduce_command(self.results_path("reproduce_released_float64.txt"))))
                lines.append(f"    then asserts pooled default top-1 and top-5 equal {expected_baseline()[1:]} of {expected_baseline()[0]} clips ({BASELINE_FILE.name})")
        return lines

    def run(self, stages):
        a = self.args
        self.stage = 0
        if a.max_clips and 1 in stages:
            sys.exit("STOP: stage 1 compares with the 1,500-clip baseline numbers; do not combine it with --max-clips (a test option)")
        counts = preflight(a.data_dir)
        self.log(f"preflight: {counts['chunks']} finished chunks, {counts['clips']} clips, {counts['held_clips']} held-out clips, "
                 f"{counts['classes']} classes present")
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        probe = self.out_dir
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free / 1e9
        self.log(f"GPU: {gpu}; free disk space: {free:.1f} GB (minimum {MIN_FREE_GB} GB)")
        if a.device == "cuda" and any(s in stages for s in (2, 3, 4)) and gpu == "none":
            sys.exit("STOP: --device cuda was asked for but this Python sees no CUDA device")
        if free < MIN_FREE_GB:
            sys.exit(f"STOP: only {free:.1f} GB free on the output drive (minimum {MIN_FREE_GB} GB)")
        for line in self.plan(stages):
            self.log(line.strip())
        if a.dry_run:
            print("dry run: nothing was written")
            return
        skipped = []
        for stage in stages:
            self.stage = stage
            status, reason = self.status(stage)
            self.check_ready(stage)
            began = time.time()
            if status == "skip":
                self.log(f"{STAGE_NAMES[stage]} skipped: {reason}")
                skipped.append(stage)
                if stage == 1:
                    self.stage_reproduce()
                continue
            self.log(f"{STAGE_NAMES[stage]}: {status} ({reason})")
            if stage == 1:
                self.stage_reproduce()
            elif stage in VARIANTS:
                self.stage_train(stage, resume=(status == "resume"))
            elif stage == 4:
                self.stage_evaluate()
            elif stage == 5:
                self.stage_export()
            elif stage == 6:
                self.stage_summary()
            self.add_seconds(stage, time.time() - began)
            self.log(f"{STAGE_NAMES[stage]} done in {hms(time.time() - began)}")
        self.stage = 0
        self.log("finished; stages skipped this time: " + (", ".join(f"{s} ({STAGE_NAMES[s]})" for s in skipped) or "none"))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stages", default="1,2,3,4,5,6", help="for example 2,3")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-clips", type=int, help="tests only: passed to the training stages and to the evaluation of stage 4 (first N test-signer clips); not with stage 1")
    parser.add_argument("--out-dir", type=Path, default=WEIGHTS_DIR / "train", help="training folders and the pipeline log")
    parser.add_argument("--data-dir", type=Path, default=DATA / "train_landmarks", help="the finished chunks to train on (the pilot folder for tests)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="training and the float32 evaluation")
    parser.add_argument("--reproduce-device", default="cpu", choices=["cuda", "cpu"],
                        help="stage 1; cpu is how the baseline numbers were made (eval_checkpoint.py runs one CPU thread: hours for 1,500 clips)")
    parser.add_argument("--eval-dir", type=Path, default=DATA / "eval_checkpoint", help="evaluation results and the summary; must be under data/")
    parser.add_argument("--onnx-dir", type=Path, default=WEIGHTS_DIR, help="where stgcn_v2_baseline.onnx and stgcn_v2_mirror.onnx go")
    args = parser.parse_args(argv)
    try:
        stages = sorted({int(s) for s in args.stages.split(",") if s.strip()})
    except ValueError:
        parser.error("--stages must be numbers such as 2,3")
    if not stages or any(s not in STAGE_NAMES for s in stages):
        parser.error("--stages: choose from 1,2,3,4,5,6")
    return args, stages


def main(argv=None):
    args, stages = parse(argv)
    if not Path(args.eval_dir).resolve().is_relative_to(DATA.resolve()):
        sys.exit("STOP: --eval-dir must be under data\\ (eval_checkpoint.py writes only there)")
    pipeline = Pipeline(args)
    if args.dry_run:
        print("DRY RUN: the plan and the preflight counts; nothing is written")
    pipeline.run(stages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
