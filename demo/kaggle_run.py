"""Thin runner of demo/train_stgcn.py for a Kaggle notebook cell. It does not change the training: it imports train_stgcn and calls its run().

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

Time limit: nothing is assumed. --session-hours is required (read it from the Kaggle page), minus --safety-minutes (default 10) and --used-minutes (time the
session already used before this cell). After each epoch, if the time left is less than 1.25 x the longest epoch seen, the run stops; resume.pt of that
epoch is already written (train_stgcn saves it before it logs the epoch). Aggregate numbers only are printed. Exit code 0 both when finished and when
stopped for time: read the last line.
"""
import argparse
import ast
import builtins
import functools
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


# ---- time

class Deadline:
    def __init__(self, start, session_hours, safety_minutes, used_minutes, clock=time.time):
        self.clock = clock
        self.end = start + session_hours * 3600 - (safety_minutes + used_minutes) * 60
        self.longest = 0.0

    def log_hook(self, screen):
        def log(text):
            screen(text)
            m = EPOCH_LINE.match(text)
            if m:
                self.longest = max(self.longest, float(m.group(3)))
                epoch, total = int(m.group(1)), int(m.group(2))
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
    p.add_argument("--session-hours", type=float, help="the session limit in hours, read from the Kaggle page (required except with --bench-epochs)")
    p.add_argument("--safety-minutes", type=float, default=SAFETY_MINUTES)
    p.add_argument("--used-minutes", type=float, default=0.0, help="minutes of this session used before this cell")
    p.add_argument("--resume", action="store_true", help="continue an earlier session's resume.pt (found under --input-root, or already in the output folder)")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--input-root", default=INPUT_ROOT)
    p.add_argument("--work-root", default=WORK_ROOT)
    a = p.parse_args(argv)
    if a.bench_epochs is None and a.session_hours is None:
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
    print(f"assumed session limit {a.session_hours} h (your --session-hours; read it on the Kaggle page), safety margin {a.safety_minutes} min, "
          f"already used {a.used_minutes} min; stops after an epoch when less than {EPOCH_MARGIN} x the longest epoch is left")
    try:
        train(train_argv(a.variant, a.seed, a.epochs, a.batch_size, a.device, data_dir, out, resume), deadline.log_hook(print))
    except StopForTime as stop:
        with open(out / "log.txt", "a", encoding="utf-8") as f:                 # the trainer's own log write was cut by the stop
            f.write(stop.text + "\n")
        print(f"STOPPED FOR TIME after epoch {stop.epoch} of {stop.total}: resume.pt is saved in {out}. Next session: add the output of this notebook as an "
              f"input and run the same command with --resume.")
        return 0
    print(f"FINISHED {a.variant} seed {a.seed}: {out} holds {', '.join(n for n in KEEP if (out / n).is_file())}. Download it and copy the folder to weights\\train\\.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
