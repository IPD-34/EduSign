"""Offline Uni-Sign construction and its actual online pose loader.

Only explicit Kaggle entry points call load_base; CPU tests never call it.
Uni_Sign forward computes the upstream smoothed loss and returns encoder embeds.
"""
import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

from eval.subsample import subsample_pose


def read_config(path):
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")
    for key, value in cfg.items():
        if isinstance(value, str):
            cfg[key] = os.path.expandvars(value)
            if "${" in cfg[key]:
                raise ValueError(f"unresolved environment variable: {key}")
    return cfg


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_base(cfg, device):
    """Strict OpenASL base load, using models.Uni_Sign via the inspected script."""
    source, checkpoint = Path(cfg["unisign_dir"]).resolve(), Path(cfg["checkpoint"]).resolve()
    if not (source / "run_batch_unisign.py").is_file() or not checkpoint.is_file():
        raise FileNotFoundError("missing configured Uni-Sign checkout or base checkpoint")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    previous = Path.cwd()
    sys.path.insert(0, str(source))
    try:
        os.chdir(source)  # upstream config.mt5_path is relative to its checkout
        import run_batch_unisign as rb
        parser = argparse.ArgumentParser(parents=[rb.utils.get_args_parser()])
        args = parser.parse_args(["--dataset", "OpenASL", "--max_length", "256",
                                  "--seed", str(cfg["seed"]), "--label_smoothing", "0.1"])
        args.dtype = "fp32"
        seed_all(cfg["seed"])
        model = rb.Uni_Sign(args).float()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        model.to(device)
        loader = rb.S2T_Dataset_online(args)
        loader.rgb_data = None
        return model, loader
    finally:
        os.chdir(previous)


def pose_sample(loader, pose, text="", name="online"):
    # Reuse deterministic cap BEFORE upstream load_pose, avoiding its random.sample.
    loader.pose_data = subsample_pose(pose, 256)
    parts, support = loader.load_pose()
    return name, parts, text, "", support


def to_device(src, device):
    return {k: (v.to(device=device, dtype=torch.float32) if v.is_floating_point() else v.to(device))
            if isinstance(v, torch.Tensor) else v for k, v in src.items()}


def generate(model, src, tgt):
    """Fixed generation, returning sequence and normalized selected-token scores."""
    pre = model(src, tgt)
    out = model.mt5_model.generate(inputs_embeds=pre["inputs_embeds"], attention_mask=pre["attention_mask"],
                                    num_beams=4, max_new_tokens=100, do_sample=False,
                                    return_dict_in_generate=True, output_scores=True)
    scores = model.mt5_model.compute_transition_scores(out.sequences, out.scores,
                                                       out.beam_indices, normalize_logits=True)
    return out.sequences, scores
