"""Train the ST-GCN of ST-GCN/stgcn_training.py on the extracted TRAIN landmarks (data/train_landmarks), baseline or mirror variant.

    python demo/train_stgcn.py --variant baseline --device cuda
    python demo/train_stgcn.py --variant mirror   --device cuda
    python demo/train_stgcn.py --variant baseline --resume                    # continue from <out>/resume.pt

BASELINE = the upstream recipe, with the values quoted from ST-GCN/stgcn_training.py (UPSTREAM below): the same model classes
(STGCN + FC + Network, 27 nodes), Adam lr 1e-3, CrossEntropy, batch 32 shuffled, 100 epochs, CosineAnnealingLR(T_max=10) stepped
with the mean validation loss as upstream does (line 197), shear 0.1 and rotation 0.1 after preprocessing (pose_transforms.py), float64,
seed 0. Preprocessing is demo/dataset_local.preprocess (imported). MIRROR = the baseline plus, with probability 0.5 per clip, the
existing mirror of demo/mirror_tta.py (imported) on the RAW (T, 75, 2) points before preprocess; nothing else differs. The coin of
the mirror has its own random generator, so the shear and rotation draws and the shuffling are the same in both variants.

Validation is signer-held-out from the TRAIN set: the sorted list of Participant IDs of train.csv, every 10th signer (the 10th, 20th,
30th) is held out, whatever has been extracted so far. The best epoch is chosen by held-out top-1. The test set is never read.
Logs hold aggregate numbers only (no clip, gloss or participant name). CPU threads: 2 at most.
"""
import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
import argparse
import hashlib
import json
import platform
import random
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "ST-GCN"))

import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

import pose_transforms
from architecture.fc import FC
from architecture.network import Network
from architecture.st_gcn import STGCN
from dataset_local import preprocess
from extract_train_landmarks import VOCAB, VOCAB_SHA256, finished_chunks, read_chunk

DATA = ROOT / "data"
N_CLASSES = 2731

# every value below is quoted from ST-GCN/stgcn_training.py (line numbers) or ST-GCN/pose_transforms.py
UPSTREAM = {
    "seed": 0,                                  # :23-25
    "dtype": "float64",                         # :28 torch.set_default_dtype(torch.float64)
    "batch_size": 32,                           # :63
    "val_batch_size": 64,                       # :64
    "n_features": 256,                          # :68
    "dropout": 0.05,                            # :76
    "lr": 1e-3,                                 # :80 Adam, :81
    "epochs": 100,                              # :82
    "cosine_t_max": 10,                         # :88 CosineAnnealingLR(optimizer, last_epoch=-1, T_max=10)
    "shear_std": 0.1,                           # :55 ShearTransform(0.1)
    "rotation_std": 0.1,                        # :56 RotatationTransform(0.1)
}
GRAPH_ARGS = {'num_nodes': 27, 'center': 0,      # :69-74
              'inward_edges': [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5],
                               [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                               [9, 10], [7, 11], [11, 12], [7, 13], [13, 14],
                               [7, 15], [15, 16], [17, 18], [17, 19], [19, 20],
                               [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}
MIRROR_P = 0.5
HELD_OUT_EVERY = 10


# ---- pieces that tests use directly

def get_mirror():
    """The existing mirror on raw landmarks (demo/mirror_tta.py); imported only for the mirror variant (about 15 s)."""
    from mirror_tta import mirror
    return mirror


def signer_split(participants, every=HELD_OUT_EVERY):
    """participants: the Participant ID of every row of train.csv. Held out: the sorted distinct IDs at positions every, 2*every, ..."""
    signers = sorted(set(participants))
    return set(signers[every - 1::every])


def load_inputs(vocab_path, data_dir):
    """(vocab sha, rows of train.csv as (participant, gloss id), clips of the finished chunks as dicts)."""
    import csv
    raw = Path(vocab_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != VOCAB_SHA256:
        sys.exit(f"STOP: vocab.json SHA256 {digest} is not the required file")
    vocab = json.loads(raw.decode("utf-8"))
    if len(vocab) != N_CLASSES:
        sys.exit(f"STOP: vocab.json has {len(vocab)} glosses, the model has {N_CLASSES} classes")
    position = {g: i for i, g in enumerate(vocab)}
    with open(DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
        rows = [(r["Participant ID"], position[r["Gloss"].strip()]) for r in csv.DictReader(f)]
    clips = []
    for path in finished_chunks(data_dir).values():
        clips.extend(read_chunk(path))
    clips.sort(key=lambda c: c["clip_id"])
    for c in clips:
        if not (0 <= c["gloss_id"] < N_CLASSES) or rows[c["clip_id"]][1] != c["gloss_id"]:
            sys.exit("STOP: a chunk's gloss_id does not match train.csv at its clip_id (0-based data row)")
    return digest, rows, clips


def split_clips(rows, clips, max_clips=None):
    held = signer_split([p for p, _ in rows])
    train = [c for c in clips if rows[c["clip_id"]][0] not in held]
    val = [c for c in clips if rows[c["clip_id"]][0] in held]
    if max_clips:
        train, val = train[:max_clips], val[:max_clips]
    return train, val, len(held)


def model_input(raw, mirror=None, coin=None, transforms=None):
    """raw (T, 75, 2) float32 -> (2, 128, 27) in the default dtype. mirror and coin: the mirror function and a numpy Generator."""
    if mirror is not None and coin.random() < MIRROR_P:
        raw = mirror(raw)
    x = preprocess(np.asarray(raw, dtype=np.float64))              # dataset_local.preprocess, unchanged
    if transforms is not None:
        x = transforms(x)
    return x.to(torch.get_default_dtype())


def batch_of(clips, mirror=None, coin=None, transforms=None):
    x = torch.stack([model_input(c["landmarks"], mirror, coin, transforms) for c in clips])
    y = torch.tensor([c["gloss_id"] for c in clips], dtype=torch.long)
    return x, y


def build_network():
    stgcn = STGCN(in_channels=2, graph_args=GRAPH_ARGS, edge_importance_weighting=True)
    fc = FC(n_features=UPSTREAM["n_features"], num_class=N_CLASSES, dropout_ratio=UPSTREAM["dropout"])
    return Network(encoder=stgcn, decoder=fc)


def atomic_save(obj, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def rng_state(generator, coin):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "shuffle": generator.get_state(), "coin": coin.bit_generator.state}


def set_rng_state(state, generator, coin):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["shuffle"])
    coin.bit_generator.state = state["coin"]


# ---- the run

def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "mirror"], required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA / "train_landmarks")
    parser.add_argument("--out", type=Path, help=r"default: weights\train\<variant>_seed<seed>")
    parser.add_argument("--epochs", type=int, default=UPSTREAM["epochs"])
    parser.add_argument("--seed", type=int, default=UPSTREAM["seed"])
    parser.add_argument("--batch-size", type=int, default=UPSTREAM["batch_size"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default=UPSTREAM["dtype"],
                        help="float64 is upstream; float32 is much faster on most GPUs but is NOT the upstream recipe")
    parser.add_argument("--max-clips", type=int, help="at most this many train clips and this many held-out clips (tests)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vocab", type=Path, default=VOCAB)
    args = parser.parse_args(argv)
    args.out = args.out or ROOT / "weights" / "train" / f"{args.variant}_seed{args.seed}"
    return args


def evaluate(model, clips, device, batch_size):
    """(mean of the batch losses as upstream, top-1) on clips, no augmentation, eval mode."""
    model.eval()
    ce = torch.nn.CrossEntropyLoss()
    losses, correct = [], 0
    with torch.no_grad():
        for start in range(0, len(clips), batch_size):
            x, y = batch_of(clips[start:start + batch_size])
            out = model(x.to(device))
            losses.append(ce(out, y.to(device)).item())
            correct += int((out.argmax(1).cpu() == y).sum())
    return sum(losses) / len(losses), correct / len(clips)


def run(args, log=print):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    screen = log

    def log(text):                                                   # the screen and <out>/log.txt, aggregate numbers only
        screen(text)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(text + "\n")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float64 if args.dtype == "float64" else torch.float32)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True                    # as upstream :26-27
        torch.backends.cudnn.benchmark = False

    digest, rows, clips = load_inputs(args.vocab, args.data_dir)
    train, val, held_signers = split_clips(rows, clips, args.max_clips)
    if not train or not val:
        sys.exit(f"STOP: {len(train)} train clips and {len(val)} held-out clips; both are needed")
    config = {"variant": args.variant, "seed": args.seed, "dtype": args.dtype, "epochs": args.epochs, "batch_size": args.batch_size,
              "upstream": UPSTREAM, "mirror_p": MIRROR_P if args.variant == "mirror" else 0, "held_out_every": HELD_OUT_EVERY,
              "torch": torch.__version__, "python": platform.python_version(),
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "vocab_sha256": digest,
              "extracted_clips": len(clips), "train_clips": len(train), "held_out_signers": held_signers, "held_out_clips": len(val)}
    log("config " + json.dumps(config, sort_keys=True))

    model = build_network()
    if model.decoder.classifier.out_features != N_CLASSES:
        sys.exit("STOP: the model head does not have 2731 classes")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=UPSTREAM["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, last_epoch=-1, T_max=UPSTREAM["cosine_t_max"])
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    coin = np.random.default_rng(args.seed + 1)
    transforms = pose_transforms.Compose([pose_transforms.ShearTransform(UPSTREAM["shear_std"]),
                                          pose_transforms.RotatationTransform(UPSTREAM["rotation_std"])])
    mirror = get_mirror() if args.variant == "mirror" else None

    epoch, best_acc, best_epoch, history = 0, -1.0, 0, []
    if args.resume:
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)      # our own file
        for key in ("variant", "seed", "dtype", "batch_size", "train_clips", "held_out_clips"):
            if state["config"][key] != config[key]:
                sys.exit(f"STOP: resume.pt was made with another {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"], generator, coin)
        epoch, best_acc, best_epoch, history = state["epoch"], state["best_acc"], state["best_epoch"], state["history"]
        log(f"resumed after epoch {epoch}")

    ce = torch.nn.CrossEntropyLoss()
    while epoch < args.epochs:
        epoch += 1
        began = time.time()
        model.train(True)
        optimizer.zero_grad()
        order = torch.randperm(len(train), generator=generator).tolist()
        losses = []
        for start in range(0, len(order), args.batch_size):
            x, y = batch_of([train[i] for i in order[start:start + args.batch_size]], mirror, coin, transforms)
            loss = ce(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        val_loss, val_acc = evaluate(model, val, device, UPSTREAM["val_batch_size"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                          # step(epoch) is deprecated, and what upstream does (:197)
            scheduler.step(val_loss)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            atomic_save(model.state_dict(), out / "best.pt")
        atomic_save(model.state_dict(), out / "last.pt")
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "held_out_loss": val_loss, "held_out_top1": val_acc,
                        "lr_next": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - began, 1)})
        atomic_save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "rng": rng_state(generator, coin), "best_acc": best_acc, "best_epoch": best_epoch, "history": history,
                     "config": config}, out / "resume.pt")
        h = history[-1]
        log(f"epoch {epoch}/{args.epochs} train loss {h['train_loss']:.4f} held-out loss {h['held_out_loss']:.4f} "
            f"held-out top-1 {h['held_out_top1']:.4f} lr next {h['lr_next']:.2e} {h['seconds']} s (best epoch {best_epoch}, {best_acc:.4f})")
    return {"history": history, "best_epoch": best_epoch, "best_top1": best_acc, "config": config}


def main(argv=None):
    run(parse(argv))


if __name__ == "__main__":
    main()
