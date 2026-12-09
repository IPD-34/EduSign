"""Single-config LoRA training entry point. Real runs are for Kaggle only."""
import argparse
import json
from importlib import metadata
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from core import adapters, runtime, splits
from core.augmentation import augment_raw, validate_augmentation
from core.session import SessionStop, atomic_state, atomic_json
from eval import metrics
from eval.run_eval import make_pose_loader, read_references


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        if patience < 1 or min_delta < 0:
            raise ValueError("invalid early stopping configuration")
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad_epochs = None, 0

    def update(self, score):
        if not math.isfinite(score):
            raise ValueError("nonfinite validation chrF")
        improved = self.best is None or score > self.best + self.min_delta
        if improved:
            self.best, self.bad_epochs = score, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


def validate_config(cfg):
    validate_preparation_config(cfg)
    if cfg.get("references") is None:
        raise ValueError("missing config fields: ['references']")
    return cfg


def validate_preparation_config(cfg):
    """Validate reference-independent inputs before selecting manifest clip IDs."""
    needed = ("stage", "train_manifest", "train_guard_manifest", "validation_manifest", "eval_manifest",
              "pose_dir", "unisign_dir", "checkpoint", "out_dir", "lr_lora", "lr_projection",
              "epochs", "batch_size", "gradient_accumulation", "label_smoothing", "seed",
              "validation_subset_size", "patience")
    missing = [k for k in needed if k not in cfg or cfg[k] is None]
    if missing:
        raise ValueError(f"missing config fields: {missing}")
    if isinstance(cfg["stage"], bool) or cfg["stage"] not in (1, 2) or cfg["label_smoothing"] != 0.1:
        raise ValueError("stage must be 1/2 and label_smoothing must be 0.1")
    for key in ("epochs", "batch_size", "gradient_accumulation", "validation_subset_size", "patience"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ValueError("seed must be integer")
    if not 1e-4 <= cfg["lr_lora"] < cfg["lr_projection"] <= 3e-4:
        raise ValueError("require 1e-4 <= lr_lora < lr_projection <= 3e-4")
    if cfg["stage"] == 2 and not 1e-4 <= cfg.get("lr_stgcn", 0) <= 3e-4:
        raise ValueError("stage 2 requires lr_stgcn in [1e-4,3e-4]")
    for key, value in (("max_frames", 256), ("num_beams", 4), ("max_new_tokens", 100), ("dtype", "fp32")):
        if cfg.get(key, value) != value:
            raise ValueError(f"{key} is fixed at {value}")
    validate_augmentation(cfg.get("augment"))
    return cfg


def manifest_sets(cfg):
    train = splits.read_rows(cfg["train_manifest"])
    full_train = splits.read_rows(cfg["train_guard_manifest"])
    val = splits.read_rows(cfg["validation_manifest"])
    evaluation = splits.read_rows(cfg["eval_manifest"])
    if any(r.get("split") != "train" for r in train + full_train):
        raise ValueError("training manifests must be labelled train")
    if any(r.get("split") != "val" for r in val):
        raise ValueError("validation manifest must be labelled val")
    if len(evaluation) != 300 or any(r.get("split") != "test" for r in evaluation):
        raise ValueError("main evaluation must contain the 300 held-out test clips")
    parent = {r["clip_id"]: r for r in full_train}
    if any(r["clip_id"] not in parent or r["article_id"] != parent[r["clip_id"]]["article_id"] for r in train):
        raise ValueError("training subset is not contained in full train manifest")
    splits.assert_disjoint(val, full_train, "validation/full-train")
    splits.assert_disjoint(val, evaluation, "validation/eval300")
    splits.assert_disjoint(full_train, evaluation, "full-train/eval300")
    if cfg.get("train_limit") is not None:
        n = cfg["train_limit"]
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(train):
            raise ValueError("invalid train_limit")
        train = sorted(train, key=lambda r: r["clip_id"])[:n]
    if cfg["validation_subset_size"] > len(val):
        raise ValueError("validation_subset_size exceeds validation manifest")
    order = sorted(val, key=lambda r: r["clip_id"])
    random.Random(cfg["seed"]).shuffle(order)  # no random.sample, fixed across epochs
    return train, order[:cfg["validation_subset_size"]]


class PoseDataset(Dataset):
    """CSV IDs/text + configured pickle folder -> actual S2T_Dataset_online loader."""
    def __init__(self, rows, references, pose_dir, loader, *, train=False, augment=None, seed=0):
        self.rows, self.references, self.loader = rows, references, loader
        self.load_pose = make_pose_loader(pose_dir)
        self.augment = validate_augmentation(augment) if train else {}
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cid = self.rows[i]["clip_id"]
        pose = self.load_pose(cid)
        if self.augment.get("enabled", False):
            pose = augment_raw(pose, self.augment, self.seed, cid)
        return runtime.pose_sample(self.loader, pose, self.references[cid], cid)


def train_epoch(model, batches, optimizer, accumulation, device, session=None, progress=None):
    adapters.training_mode(model)
    optimizer.zero_grad(set_to_none=True)
    progress = progress if progress is not None else {"next_batch": 0, "total_loss": 0.0}
    total = progress["total_loss"]
    for i, (src, tgt) in enumerate(batches):
        if i < progress["next_batch"]:
            continue
        if session is not None and i % accumulation == 0:
            session.check()  # no outstanding accumulated gradients at this boundary
        loss = model(runtime.to_device(src, device), tgt)["loss"]
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        window = min(accumulation, len(batches) - (i // accumulation) * accumulation)
        (loss / window).backward()
        total += loss.detach().item()
        if (i + 1) % accumulation == 0 or i + 1 == len(batches):
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("nonfinite gradient")
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            progress.update(next_batch=i + 1, total_loss=total)
    return total / len(batches)


@torch.no_grad()
def validate(model, batches, device, session=None):
    model.eval()
    hyps, refs = [], []
    for src, tgt in batches:
        if session is not None:
            session.check()
        sequences, _ = runtime.generate(model, runtime.to_device(src, device), tgt)
        hyps.extend(model.mt5_tokenizer.batch_decode(sequences, skip_special_tokens=True))
        refs.extend(tgt["gt_sentence"])
    return metrics.chrf(hyps, refs)


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def git_hash():
    from core.provenance import git_hash as read_hash
    return read_hash()


def initialize_adapter(model, cfg):
    """Warm start weights only, before fresh AdamW; resume takes precedence.

    The current trainer has constant configured learning rates (no scheduler
    state). Initialization restores neither optimizer, epoch nor early stopping.
    """
    if cfg.get("init_adapter") and not cfg.get("resume"):
        adapters.load_adapter_state(model, torch.load(cfg["init_adapter"], map_location="cpu", weights_only=False), cfg["stage"])


def restore_training_state(model, optimizer, stopper, state, cfg):
    # Initialization is superseded by the resumed adapter; stage/base/data/LRs
    # must still match. Extending the epoch budget is permitted.
    ignored = {"resume", "epochs", "init_adapter"}
    if {k:v for k,v in cfg.items() if k not in ignored} != {k:v for k,v in state["config"].items() if k not in ignored}:
        raise ValueError("resume configuration differs (only resume/epochs/init_adapter may change)")
    adapters.load_adapter_state(model, state["adapter"], cfg["stage"])
    optimizer.load_state_dict(state["optimizer"])
    stopper.__dict__.update(state["early_stopping"])
    restore_rng(state["rng"])
    return state["epoch"] + int(state.get("epoch_complete", True)), state["history"], state["best_adapter"]


def main(config_path, session=None):
    cfg = validate_config(dict(config_path) if isinstance(config_path, dict) else runtime.read_config(config_path))
    train_rows, val_rows = manifest_sets(cfg)  # guard entire manifests before any model load
    refs = read_references(cfg["references"])
    ids = {r["clip_id"] for r in train_rows + val_rows}
    if ids - set(refs):
        raise ValueError("training/validation clips missing references")
    pose_dir = Path(cfg["pose_dir"])
    missing = [cid for cid in sorted(ids) if not (pose_dir / (cid + ".pkl")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} configured pose files missing, first ID: {missing[0]}")
    device = cfg.get("device", "cuda")
    runtime.seed_all(cfg["seed"])
    model, loader = runtime.load_base(cfg, device)
    adapters.configure_adapters(model, cfg["stage"])
    initialize_adapter(model, cfg)
    optimizer = torch.optim.AdamW(adapters.parameter_groups(model, cfg["lr_lora"], cfg["lr_projection"], cfg.get("lr_stgcn")))
    stopper = EarlyStopping(cfg["patience"], cfg.get("min_delta", 0.0))
    history, start_epoch, best_state = [], 0, None
    resumed = None
    if cfg.get("resume"):
        state = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        start_epoch, history, best_state = restore_training_state(model, optimizer, stopper, state, cfg)
        resumed = state if not state.get("epoch_complete", True) else None
    output = Path(cfg["out_dir"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = Path(cfg.get("checkpoint_dir", output))
    checkpoints.mkdir(parents=True, exist_ok=True)
    record = {"git_hash": git_hash(), "config": cfg, "seed": cfg["seed"], "history": history,
              "validation_ids": [r["clip_id"] for r in val_rows],
              "trainable_parameters": adapters.trainable_names(model),
              "versions": {n: metadata.version(n)
                           for n in ("torch", "peft", "transformers")}}
    if stopper.best is not None:
        record["best_validation_chrf"] = stopper.best
    atomic_json(output / "metrics.json", record)
    if best_state is not None:
        atomic_state(output / "best_adapter.pt", best_state)
    for epoch in range(start_epoch, cfg["epochs"]):
        if stopper.bad_epochs >= stopper.patience:
            break
        ordered = train_rows[:]
        random.Random(cfg["seed"] + epoch).shuffle(ordered)
        train_data = PoseDataset(ordered, refs, cfg["pose_dir"], loader, train=True,
                                 augment=cfg.get("augment"), seed=cfg["seed"] + epoch)
        val_data = PoseDataset(val_rows, refs, cfg["pose_dir"], loader)
        # Dedicated iterator RNG prevents mid-epoch resume from consuming the
        # model/dropout RNG again while replaying skipped deterministic batches.
        train_batches = DataLoader(train_data, batch_size=cfg["batch_size"], collate_fn=loader.collate_fn, num_workers=0,
                                   generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        val_batches = DataLoader(val_data, batch_size=cfg["batch_size"], collate_fn=loader.collate_fn, num_workers=0,
                                 generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        progress = resumed.get("progress") if resumed else None
        progress = progress or {"next_batch": 0, "total_loss": 0.0}
        epoch_start = session.clock() if session else None
        phase = resumed.get("phase", "train") if resumed else "train"
        try:
            if phase == "train":
                loss = train_epoch(model, train_batches, optimizer, cfg["gradient_accumulation"], device, session, progress)
            else:
                loss = resumed["train_loss"]
            phase = "validation"
            chrf = validate(model, val_batches, device, session)
        except SessionStop:
            state = {"epoch": epoch, "epoch_complete": False, "phase": phase, "progress": progress,
                     "config": cfg, "adapter": adapters.adapter_state(model), "best_adapter": best_state,
                     "optimizer": optimizer.state_dict(), "rng": rng_state(), "history": history,
                     "early_stopping": dict(stopper.__dict__)}
            if phase == "validation":
                state["train_loss"] = loss
            atomic_state(checkpoints / "interrupted.pt", state)
            if session:
                session.event("epoch", epoch_start, epoch=epoch, complete=False)
            raise
        resumed = None
        improved, stop = stopper.update(chrf)
        if improved:
            best_state = adapters.adapter_state(model)
            atomic_state(output / "best_adapter.pt", best_state)
        history.append({"epoch": epoch, "train_loss": loss, "validation_chrf": chrf})
        state = {"epoch": epoch, "config": cfg, "adapter": adapters.adapter_state(model),
                 "best_adapter": best_state, "optimizer": optimizer.state_dict(), "rng": rng_state(),
                 "history": history, "early_stopping": dict(stopper.__dict__)}
        atomic_state(checkpoints / f"epoch_{epoch}.pt", state)
        if session:
            session.event("epoch", epoch_start, epoch=epoch, complete=True)
        record["best_validation_chrf"] = stopper.best
        atomic_json(output / "metrics.json", record)
        print(f"epoch={epoch} loss={loss} val_chrf={chrf}", flush=True)
        if stop:
            break
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    from core.training_imports import training_process
    with training_process():
        main(parser.parse_args().config)
