"""Thin runner of demo/train_stgcn.py for a Kaggle or Google Colab notebook cell. It does not change the training: it imports train_stgcn and calls its run().

    python demo/kaggle_run.py --variant baseline --seed 1 --session-hours H            # H: the session limit shown on the Kaggle page
    python demo/kaggle_run.py --variant baseline --seed 1 --bench-epochs 1              # one epoch, prints seconds per epoch, stops
    python demo/kaggle_run.py --variant baseline --seed 1 --session-hours H --resume    # next session: continue from the earlier outputs

Inputs (read only, found by themselves): the bundle of make_kaggle_bundle.py (rows.npz, landmarks/chunk_*.npz, code/), under /kaggle/input.
Outputs: /kaggle/working/weights/train/<variant>_seed<seed>/ with best.pt, last.pt, resume.pt, log.txt: the same layout as weights\\train\\ on the
laptop, so that copying the folder there makes run_training_pipeline.py see the training as finished (its own test: read_resume + epoch >= --epochs
and best.pt). Float32, batch 32, 100 epochs, as the pipeline runs them locally.

Two replacements are made in memory, nothing in train_stgcn.py is edited:
  1. train_stgcn.load_inputs reads rows.npz (integer signer rank and integer gloss id per train.csv row, nothing else) instead of train.csv and
     vocab.json, which must not be uploaded. The rank keeps the order of the sorted Participant IDs, so the same every-10th signers are held out.
  2. For the mirror variant, `from mirror_tta import mirror` would import cv2, mediapipe, matplotlib, scipy and more. Only the function `mirror` and the
     constant POSE_PAIRS of demo/mirror_tta.py are taken from its source text (ast). If mirror() uses anything besides numpy and POSE_PAIRS: STOP.

Colab (--platform colab --drive-dir <the private Drive folder>): the bundle zip is copied from Drive to the Colab local disk and unzipped by a notebook cell (COLAB_RUN.md),
training runs on the local disk, and after EVERY epoch best.pt, last.pt, resume.pt and log.txt are copied to <drive-dir>/weights/train/<variant>_seed<seed>/ (a disconnect loses at
most one epoch). Resume is automatic when that Drive folder holds a resume.pt of the same variant, seed, epochs, batch size and float32; other settings: STOP. Nothing is
assumed about Colab's limits: --session-hours is optional there (check the Colab page); the Kaggle run still requires it.

Time limit (Kaggle): nothing is assumed. --session-hours is required (read it from the Kaggle page), minus --safety-minutes (default 10) and --used-minutes (time the
session already used before this cell). After each epoch, if the time left is less than 1.25 x the longest epoch seen, the run stops; resume.pt of that
epoch is already written (train_stgcn saves it before it logs the epoch). Aggregate numbers only are printed. Exit code 0 both when finished and when
stopped for time: read the last line.
"""
import argparse
import ast
import builtins
import functools
import math
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

INPUT_ROOT = "/kaggle/input"
WORK_ROOT = "/kaggle/working"
EPOCHS = 100                      # as run_training_pipeline.py and train_stgcn.UPSTREAM
BATCH_SIZE = 32                   # the pipeline's default, used for the local seed 0 run
DTYPE = "float32"                 # the pipeline trains in float32
SAFETY_MINUTES = 10
EPOCH_MARGIN = 1.25
KEEP = ("best.pt", "last.pt", "resume.pt", "log.txt")
COLAB_WORK = "/content/work"
SETTINGS = (("variant", "variant"), ("seed", "seed"), ("epochs", "epochs"), ("batch_size", "batch size"), ("dtype", "dtype"))
EPOCH_LINE = re.compile(r"^epoch (\d+)/(\d+) .* ([0-9.]+) s \(best epoch")


class StopForTime(Exception):
    def __init__(self, text, epoch, total):
        super().__init__(text)
        self.text, self.epoch, self.total = text, epoch, total


# ---- paths

def out_dir(work_root, variant, seed):
    return Path(work_root) / "weights" / "train" / f"{variant}_seed{seed}"


def find_bundle(input_root=INPUT_ROOT, here=HERE):
    """The folder with rows.npz: this file's own bundle (code/demo/kaggle_run.py -> two levels up), else the only one under input_root."""
    own = Path(here).parent.parent
    if (own / "rows.npz").is_file():
        return own
    root = Path(input_root)
    found = sorted({p.parent for pattern in ("*/rows.npz", "*/*/rows.npz") for p in root.glob(pattern)}) if root.is_dir() else []
    if len(found) != 1:
        sys.exit(f"STOP: {len(found)} folders with rows.npz under {root}; expected exactly one (pass --bundle <folder>)")
    return found[0]


def epoch_of(resume_pt):
    import torch
    return int(torch.load(resume_pt, map_location="cpu", weights_only=False)["epoch"])


def find_previous(input_root, variant, seed):
    """The folder <variant>_seed<seed> with a resume.pt under input_root (outputs of an earlier session, added as an input); the furthest epoch wins."""
    root = Path(input_root)
    candidates = sorted(root.glob(f"**/{variant}_seed{seed}/resume.pt")) if root.is_dir() else []
    if not candidates:
        return None
    return max(candidates, key=epoch_of).parent


def copy_previous(folder, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in KEEP:
        if (Path(folder) / name).is_file():
            shutil.copyfile(Path(folder) / name, out / name)


# ---- the command line of train_stgcn.py

def train_argv(variant, seed, epochs, batch_size, device, data_dir, out, resume=False):
    argv = ["--variant", variant, "--data-dir", str(data_dir), "--out", str(out), "--epochs", str(epochs), "--seed", str(seed),
            "--batch-size", str(batch_size), "--device", device, "--dtype", DTYPE]
    return argv + ["--resume"] if resume else argv


# ---- the two replacements

def load_mirror(path):
    """The function mirror() of mirror_tta.py compiled alone, with numpy and POSE_PAIRS only."""
    import numpy as np
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    pairs, function = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "POSE_PAIRS":
            pairs = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "mirror":
            function = node
    if pairs is None or function is None:
        sys.exit("STOP: mirror_tta.py has no POSE_PAIRS constant or no function mirror")
    local = {a.arg for a in function.args.args}
    used = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name):
            (local if isinstance(node.ctx, ast.Store) else used).add(node.id)
    foreign = sorted(used - local - {"np", "POSE_PAIRS"} - set(dir(builtins)))
    if foreign:
        sys.exit(f"STOP: mirror() in mirror_tta.py uses {foreign} besides numpy and POSE_PAIRS; the loaded copy would not be the same function")
    namespace = {"np": np, "POSE_PAIRS": pairs}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["mirror"]


def anonymous_loader(rows_file, t):
    """A replacement of train_stgcn.load_inputs (t: the train_stgcn module). Same result: (vocab sha, rows as (signer, gloss id), clips sorted by clip_id)."""
    import numpy as np

    def load_inputs(vocab_path, data_dir):
        with np.load(rows_file, allow_pickle=False) as z:
            rank, gloss = z["signer_rank"].tolist(), z["gloss_id"].tolist()
            digest, n_glosses = str(z["vocab_sha256"]), int(z["n_glosses"])
        if digest != t.VOCAB_SHA256:
            sys.exit("STOP: rows.npz was made with another vocab.json than the required file")
        if n_glosses != t.N_CLASSES:
            sys.exit(f"STOP: rows.npz has {n_glosses} glosses, the model has {t.N_CLASSES} classes")
        rows = list(zip(rank, gloss))
        clips = []
        for path in t.finished_chunks(data_dir).values():
            clips.extend(t.read_chunk(path))
        clips.sort(key=lambda c: c["clip_id"])
        for c in clips:
            if not (0 <= c["gloss_id"] < t.N_CLASSES) or c["clip_id"] >= len(rows) or rows[c["clip_id"]][1] != c["gloss_id"]:
                sys.exit("STOP: a chunk's gloss_id does not match rows.npz at its clip_id (0-based data row)")
        return digest, rows, clips
    return load_inputs


def install(t, rows_file, variant, mirror_source):
    t.load_inputs = anonymous_loader(rows_file, t)
    if variant == "mirror":
        module = types.ModuleType("mirror_tta")
        module.mirror = load_mirror(mirror_source)
        sys.modules["mirror_tta"] = module


def real_train(argv, log, rows_file, variant):
    import train_stgcn as t
    install(t, rows_file, variant, HERE / "mirror_tta.py")
    return t.run(t.parse(argv), log=log)


# ---- Colab: Drive folder

def drive_folder(drive_dir, variant, seed):
    return Path(drive_dir) / "weights" / "train" / f"{variant}_seed{seed}"


def make_sync(local, drive):
    """Copy the checkpoint files of the finished epoch to Drive (temporary name, then replace). `text`: the epoch line the trainer has not written to log.txt yet."""
    local, drive = Path(local), Path(drive)
    seen = {}

    def put(path, data=None):
        temporary = path.with_name(path.name + ".tmp")
        if data is None:
            shutil.copyfile(local / path.name, temporary)
        else:
            temporary.write_text(data, encoding="utf-8", newline="\n")
        os.replace(temporary, path)

    def sync(text=None):
        drive.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "last.pt", "resume.pt"):                     # resume.pt last: it says which epoch the folder holds
            source = local / name
            if source.is_file() and (name != "best.pt" or seen.get(name) != source.stat().st_mtime_ns):
                put(drive / name)
                seen[name] = source.stat().st_mtime_ns
        log = (local / "log.txt").read_text(encoding="utf-8") if (local / "log.txt").is_file() else ""
        put(drive / "log.txt", log + (text + "\n" if text else ""))
    return sync


def check_same_settings(state, variant, seed, epochs, batch_size):
    """STOP when a resume.pt was made with other settings than this command (variant, seed, epochs, batch size, float32)."""
    cfg = state["config"]
    wanted = {"variant": variant, "seed": seed, "epochs": epochs, "batch_size": batch_size, "dtype": DTYPE}
    different = [label for key, label in SETTINGS if cfg.get(key) != wanted[key]]
    if different:
        sys.exit(f"STOP: the resume.pt in the Drive folder was made with another {', '.join(different)} than this command; "
                 f"use the same settings, or another Drive folder, and never overwrite it")


# ---- time

class Deadline:
    def __init__(self, start, session_hours, safety_minutes, used_minutes, clock=time.time):
        self.clock = clock
        self.end = math.inf if session_hours is None else start + session_hours * 3600 - (safety_minutes + used_minutes) * 60
        self.longest = 0.0

    def log_hook(self, screen, sync=None):
        def log(text):
            screen(text)
            m = EPOCH_LINE.match(text)
            if m:
                self.longest = max(self.longest, float(m.group(3)))
                epoch, total = int(m.group(1)), int(m.group(2))
                if sync:
                    sync(text)                                               # resume.pt of this epoch is already written: copy it before any stop
                if epoch < total and self.clock() + EPOCH_MARGIN * self.longest > self.end:
                    raise StopForTime(text, epoch, total)
        return log


# ---- the run

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant", choices=["baseline", "mirror"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bench-epochs", type=int, help="train this many epochs into a separate folder, print seconds per epoch, stop")
    p.add_argument("--platform", choices=["kaggle", "colab"], default="kaggle")
    p.add_argument("--drive-dir", type=Path, help="colab: the private Drive folder; checkpoints go to <drive-dir>/weights/train/<variant>_seed<seed>/ after every epoch")
    p.add_argument("--session-hours", type=float, help="the session limit in hours, read from the Kaggle page (required on Kaggle except with --bench-epochs; optional on Colab)")
    p.add_argument("--safety-minutes", type=float, default=SAFETY_MINUTES)
    p.add_argument("--used-minutes", type=float, default=0.0, help="minutes of this session used before this cell")
    p.add_argument("--resume", action="store_true", help="continue an earlier session's resume.pt (found under --input-root, or already in the output folder)")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--input-root", default=INPUT_ROOT)
    p.add_argument("--work-root", default=None, help=f"default {WORK_ROOT} on Kaggle, {COLAB_WORK} on Colab")
    a = p.parse_args(argv)
    a.work_root = a.work_root or (COLAB_WORK if a.platform == "colab" else WORK_ROOT)
    if a.platform == "colab" and a.bench_epochs is None and a.drive_dir is None:
        p.error("--platform colab needs --drive-dir (the private Drive folder, mounted)")
    if a.platform == "kaggle" and a.drive_dir is not None:
        p.error("--drive-dir is for --platform colab")
    if a.platform == "kaggle" and a.bench_epochs is None and a.session_hours is None:
        p.error("--session-hours is required: read the session limit on the Kaggle page (nothing is assumed)")
    if a.bench_epochs is not None and (a.bench_epochs < 1 or a.resume):
        p.error("--bench-epochs needs a number >= 1 and cannot be combined with --resume")
    return a


def main(argv=None, train=None, clock=time.time):
    a = parse(argv)
    started = clock()
    bundle = a.bundle or find_bundle(a.input_root)
    data_dir = bundle / "landmarks"
    if not (bundle / "rows.npz").is_file() or not data_dir.is_dir():
        sys.exit(f"STOP: {bundle} is not a bundle (rows.npz and landmarks/ expected)")
    train = train or functools.partial(real_train, rows_file=bundle / "rows.npz", variant=a.variant)

    if a.bench_epochs is not None:
        out = Path(a.work_root) / "bench" / f"{a.variant}_seed{a.seed}"
        if out.exists():
            sys.exit(f"STOP: {out} exists from an earlier benchmark; restart the session or remove it")
        begin = time.perf_counter()
        result = train(train_argv(a.variant, a.seed, a.bench_epochs, a.batch_size, a.device, data_dir, out), print)
        wall = time.perf_counter() - begin
        seconds = [h["seconds"] for h in result["history"]]
        mean = sum(seconds) / len(seconds)
        print(f"BENCH {a.variant} seed {a.seed}: {len(seconds)} epoch(s), {mean:.1f} s per epoch (training plus held-out evaluation, trainer's own timer; "
              f"epochs {', '.join(f'{s:.1f}' for s in seconds)}); whole call {wall:.0f} s including loading; "
              f"x {a.epochs} epochs is about {mean * a.epochs / 3600:.1f} h (rough: the first epoch is slower than later ones). Stopped as asked: no training run was started.")
        return 0

    out = out_dir(a.work_root, a.variant, a.seed)
    sync, drive = None, None
    if a.platform == "colab":
        if not a.drive_dir.is_dir():
            sys.exit(f"STOP: {a.drive_dir} is not a folder: mount Drive first (COLAB_RUN.md, cell 1)")
        drive = drive_folder(a.drive_dir, a.variant, a.seed)
        resume = (drive / "resume.pt").is_file()
        if resume:                                                          # automatic, but only for the same settings
            import torch
            state = torch.load(drive / "resume.pt", map_location="cpu", weights_only=False)
            check_same_settings(state, a.variant, a.seed, a.epochs, a.batch_size)
            if state["epoch"] >= a.epochs and (drive / "best.pt").is_file():
                print(f"ALREADY FINISHED {a.variant} seed {a.seed}: {drive} holds resume.pt at epoch {state['epoch']} of {a.epochs}; nothing to do.")
                return 0
            copy_previous(drive, out)                                       # Drive wins: a cell re-run in the same runtime restarts from what Drive holds
            print(f"resuming from the Drive folder: resume.pt is at epoch {state['epoch']} of {a.epochs}")
        elif (out / "resume.pt").is_file():
            sys.exit(f"STOP: {out} already holds a resume.pt but the Drive folder does not; use a fresh runtime or remove it")
        sync = make_sync(out, drive)
    else:
        existing = (out / "resume.pt").is_file()
        previous = None if existing else find_previous(a.input_root, a.variant, a.seed)
        if a.resume:
            if previous is not None:
                copy_previous(previous, out)
            elif not existing:
                sys.exit("STOP: --resume given but no resume.pt in the output folder or under the input root (add the earlier session's output as an input)")
        elif existing or previous is not None:
            sys.exit("STOP: a resume.pt of an earlier run exists; add --resume to continue it (a fresh start would overwrite it)")
        resume = a.resume

    deadline = Deadline(started, a.session_hours, a.safety_minutes, a.used_minutes, clock)
    if deadline.end <= started:
        sys.exit("STOP: the session limit minus the safety margin leaves no time")
    if a.session_hours is None:
        print("no session limit given: every epoch is copied to the Drive folder, a disconnect loses at most one epoch (limits: check the Colab page)")
    else:
        print(f"assumed session limit {a.session_hours} h (your --session-hours; read it on the {a.platform.capitalize()} page), safety margin {a.safety_minutes} min, "
              f"already used {a.used_minutes} min; stops after an epoch when less than {EPOCH_MARGIN} x the longest epoch is left")
    try:
        train(train_argv(a.variant, a.seed, a.epochs, a.batch_size, a.device, data_dir, out, resume), deadline.log_hook(print, sync))
    except StopForTime as stop:
        with open(out / "log.txt", "a", encoding="utf-8") as f:                 # the trainer's own log write was cut by the stop
            f.write(stop.text + "\n")
        where = drive if drive else out
        print(f"STOPPED FOR TIME after epoch {stop.epoch} of {stop.total}: resume.pt is saved in {where}. Next session: " +
              ("run the same command again (the resume is automatic)." if drive else "add the output of this notebook as an input and run the same command with --resume."))
        return 0
    where = drive if drive else out
    print(f"FINISHED {a.variant} seed {a.seed}: {where} holds {', '.join(n for n in KEEP if (where / n).is_file())}. "
          + ("Download it from Drive and copy the folder to weights\\train\\." if drive else "Download it and copy the folder to weights\\train\\."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
