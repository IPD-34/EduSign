"""Where does the time of one training epoch go? MEASURE ONLY: runs the real training step of train_stgcn.py on the pilot clips.

    .venv_train\\Scripts\\python.exe demo\\profile_train.py

train_stgcn.py is imported and not changed: its batch_of (and so model_input, preprocess, the mirror and the shear and rotation
transforms), build_network, evaluate and atomic_save are the ones timed. The mirror, preprocess and the two transforms are timed by
wrappers around them; the rest of batch_of (dtype casts, stacking, labels) is the difference. The GPU part is the loop body of
train_stgcn.run with torch.cuda.synchronize() before and after each timed section. Per variant: 1 warm-up epoch (reported separately),
then 3 measured epochs, float32, cuda, batch size 32, seed 0. Aggregate numbers only: no clip, gloss or participant name is printed.
Data: data/train_landmarks_pilot (read only). At most 2 CPU threads.
"""
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import train_stgcn as t

PILOT = t.DATA / "train_landmarks_pilot"
BATCH, WARMUP, EPOCHS, FULL_EPOCH_CLIPS = 32, 1, 3, 36000


class Clock:
    """Adds up the wall time of the calls of a wrapped function."""
    def __init__(self):
        self.seconds = 0.0
        self.calls = 0

    def wrap(self, function):
        def timed(*args, **kwargs):
            began = time.perf_counter()
            result = function(*args, **kwargs)
            self.seconds += time.perf_counter() - began
            self.calls += 1
            return result
        return timed


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def profile(variant, device, train, val_like):
    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import random
    random.seed(seed)

    model = t.build_network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t.UPSTREAM["lr"])
    generator = torch.Generator()
    generator.manual_seed(seed)
    coin = np.random.default_rng(seed + 1)
    ce = torch.nn.CrossEntropyLoss()

    clocks = {name: Clock() for name in ("mirror", "preprocess", "shear", "rotation")}
    shear = t.pose_transforms.ShearTransform(t.UPSTREAM["shear_std"])
    rotation = t.pose_transforms.RotatationTransform(t.UPSTREAM["rotation_std"])
    transforms = t.pose_transforms.Compose([_Wrapped(shear, clocks["shear"]), _Wrapped(rotation, clocks["rotation"])])
    mirror = clocks["mirror"].wrap(t.get_mirror()) if variant == "mirror" else None
    original_preprocess = t.preprocess
    t.preprocess = clocks["preprocess"].wrap(original_preprocess)           # model_input looks it up in the module of train_stgcn

    rows = []
    try:
        for epoch in range(WARMUP + EPOCHS):
            for clock in clocks.values():
                clock.seconds, clock.calls = 0.0, 0
            order = torch.randperm(len(train), generator=generator).tolist()
            model.train(True)
            optimizer.zero_grad()
            parts = {"batch": 0.0, "h2d": 0.0, "forward": 0.0, "backward": 0.0, "step": 0.0}
            began_epoch = time.perf_counter()
            for start in range(0, len(order), BATCH):
                clips = [train[i] for i in order[start:start + BATCH]]
                a = time.perf_counter()
                x, y = t.batch_of(clips, mirror, coin, transforms)           # CPU: mirror, preprocess, shear, rotation, stack
                parts["batch"] += time.perf_counter() - a

                sync(device)
                a = time.perf_counter()
                x, y = x.to(device), y.to(device)
                sync(device)
                parts["h2d"] += time.perf_counter() - a

                a = time.perf_counter()
                loss = ce(model(x), y)
                sync(device)
                b = time.perf_counter()
                parts["forward"] += b - a
                loss.backward()
                sync(device)
                c = time.perf_counter()
                parts["backward"] += c - b
                optimizer.step()
                optimizer.zero_grad()
                loss.item()
                sync(device)
                parts["step"] += time.perf_counter() - c
            sync(device)
            total = time.perf_counter() - began_epoch
            mirror_s, pre_s = clocks["mirror"].seconds, clocks["preprocess"].seconds
            aug_s = clocks["shear"].seconds + clocks["rotation"].seconds
            rows.append({"clips": len(order), "total": total, "mirror": mirror_s, "preprocess": pre_s, "augment": aug_s,
                         "other_cpu": parts["batch"] - mirror_s - pre_s - aug_s, "h2d": parts["h2d"],
                         "gpu": parts["forward"] + parts["backward"] + parts["step"], "forward": parts["forward"],
                         "backward": parts["backward"], "step": parts["step"], "batch": parts["batch"]})
    finally:
        t.preprocess = original_preprocess

    # what else one real epoch does: the held-out evaluation (timed on train clips, per clip) and the checkpoint writes
    sync(device)
    a = time.perf_counter()
    t.evaluate(model, val_like, device, t.UPSTREAM["val_batch_size"])
    sync(device)
    evaluate_s = time.perf_counter() - a
    with tempfile.TemporaryDirectory() as folder:
        a = time.perf_counter()
        t.atomic_save(model.state_dict(), Path(folder) / "best.pt")
        t.atomic_save(model.state_dict(), Path(folder) / "last.pt")
        t.atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, Path(folder) / "resume.pt")
        save_s = time.perf_counter() - a
    return rows, evaluate_s / len(val_like), save_s


class _Wrapped:
    def __init__(self, transform, clock):
        self.call = clock.wrap(transform)

    def __call__(self, x):
        return self.call(x)


def report(variant, rows, eval_per_clip, save_s):
    warm, measured = rows[:WARMUP], rows[WARMUP:]
    mean = lambda key: sum(r[key] for r in measured) / len(measured)
    clips = measured[0]["clips"]
    print(f"\n==== variant {variant}: {clips} train clips per epoch, batch {BATCH}, {len(measured)} measured epochs after {WARMUP} warm-up")
    print(f"warm-up epoch (first epoch, includes CUDA start and kernel selection): total {warm[0]['total']:.2f} s, GPU part {warm[0]['gpu']:.2f} s, "
          f"CPU batch part {warm[0]['batch']:.2f} s, host-to-device {warm[0]['h2d']:.2f} s")
    print("measured epochs, total seconds:", ", ".join(f"{r['total']:.2f}" for r in measured), f"(mean {mean('total'):.2f} s)")
    labels = [("a  mirror (mirror variant only)", "mirror"), ("a  preprocess", "preprocess"), ("a  shear + rotation", "augment"),
              ("a  other CPU (dtype cast, stack, labels)", "other_cpu"), ("b  host-to-device copy", "h2d"),
              ("c  GPU: forward + loss", "forward"), ("c  GPU: backward", "backward"), ("c  GPU: optimizer step + loss.item", "step")]
    total = mean("total")
    print(f"{'part':44s} {'s per epoch':>12s} {'ms per clip':>12s} {'share':>8s}")
    for label, key in labels:
        v = mean(key)
        print(f"{label:44s} {v:12.3f} {v / clips * 1000:12.2f} {v / total * 100:7.1f}%")
    a, b, c = mean("batch"), mean("h2d"), mean("gpu")
    print(f"{'total a (CPU batch building)':44s} {a:12.3f} {a / clips * 1000:12.2f} {a / total * 100:7.1f}%")
    print(f"{'total b (host-to-device)':44s} {b:12.3f} {b / clips * 1000:12.2f} {b / total * 100:7.1f}%")
    print(f"{'total c (GPU compute)':44s} {c:12.3f} {c / clips * 1000:12.2f} {c / total * 100:7.1f}%")
    print(f"{'a+b+c / epoch total (rest is loop overhead)':44s} {a + b + c:12.3f} {'':12s} {(a + b + c) / total * 100:7.1f}%")
    print(f"also per real epoch: held-out evaluation {eval_per_clip * 1000:.2f} ms per clip (timed on train clips, no augmentation, batch 64), "
          f"3 checkpoint writes {save_s:.2f} s in all")
    print(f"ESTIMATE for {FULL_EPOCH_CLIPS} train clips (per-clip time x {FULL_EPOCH_CLIPS}; CPU parts are an UPPER BOUND, measured while the "
          f"extraction used the CPU):")
    print(f"   CPU batch building {a / clips * FULL_EPOCH_CLIPS:.0f} s, host-to-device {b / clips * FULL_EPOCH_CLIPS:.0f} s, "
          f"GPU compute {c / clips * FULL_EPOCH_CLIPS:.0f} s; all three if run one after the other {(a + b + c) / clips * FULL_EPOCH_CLIPS / 60:.1f} min")
    return {"a": a / clips, "b": b / clips, "c": c / clips}


def main():
    if not torch.cuda.is_available():
        sys.exit("STOP: no cuda device; run this with .venv_train")
    device = torch.device("cuda")
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(device)}, CPU threads {torch.get_num_threads()}, "
          f"default dtype float32, cudnn deterministic")
    digest, rows_csv, clips = t.load_inputs(t.VOCAB, PILOT)
    train, _, _ = t.split_clips(rows_csv, clips)
    print(f"pilot clips {len(clips)}, train clips {len(train)} (mean {sum(c['T'] for c in train) / len(train):.1f} frames)")
    for variant in ("baseline", "mirror"):
        rows, eval_per_clip, save_s = profile(variant, device, train, train)
        report(variant, rows, eval_per_clip, save_s)


if __name__ == "__main__":
    main()
