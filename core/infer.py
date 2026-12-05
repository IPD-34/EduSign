"""P3 interface; real model loading/inference is for Kaggle only."""
import os

import numpy as np
import torch

from core import adapters, runtime
from eval.subsample import subsample_indices

_default = None
# Same point selection and order as datasets.load_part_kp, inspected in Uni-Sign.
KEPT = [0, *range(3, 11), *range(91, 112), *range(112, 133),
        *list(range(23, 40))[::2], *range(83, 91), 53]


def retained_to_raw(pose_array):
    pose = np.asarray(pose_array, dtype=np.float32)
    if pose.ndim != 3 or pose.shape[1:] != (69, 3) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError("expected finite nonempty pose (frames,69,3)")
    pose = pose[subsample_indices(len(pose), 256)]
    # Restore dropped points as zeros, then use the REAL loader's normalization.
    raw = np.zeros((len(pose), 1, 133, 3), dtype=np.float32)
    raw[:, 0, KEPT] = pose
    return {"keypoints": raw[..., :2], "scores": raw[..., 2]}


class Translator:
    def __init__(self, model, loader, device):
        self.model, self.loader, self.device = model.eval(), loader, device

    @torch.no_grad()
    def translate(self, pose_array, beam=4):
        if beam != 4:
            raise ValueError("generation is fixed at beam=4, max_new_tokens=100")
        sample = runtime.pose_sample(self.loader, retained_to_raw(pose_array))
        src, tgt = self.loader.collate_fn([sample])
        sequences, scores = runtime.generate(self.model, runtime.to_device(src, self.device), tgt)
        tokens = sequences[0, 1:1 + scores.shape[1]].tolist()
        length = len(tokens)
        eos = self.model.mt5_tokenizer.eos_token_id
        if eos in tokens:
            length = tokens.index(eos) + 1
        return (self.model.mt5_tokenizer.batch_decode(sequences, skip_special_tokens=True)[0],
                scores[0, :length].cpu().tolist())


def load_model(adapter_path=None, *, config_path=None):
    """Return Translator and set module default. Config argument or EDUSIGN_INFER_CONFIG."""
    global _default
    path = config_path or os.environ.get("EDUSIGN_INFER_CONFIG")
    if not path:
        raise ValueError("supply config_path or EDUSIGN_INFER_CONFIG")
    cfg = runtime.read_config(path)
    device = cfg.get("device", "cuda")
    model, loader = runtime.load_base(cfg, device)
    if adapter_path is not None:
        state = torch.load(adapter_path, map_location="cpu", weights_only=False)
        adapters.load_adapter_state(model, state)
    model.requires_grad_(False)
    _default = Translator(model, loader, device)
    return _default


def translate(pose_array, beam=4):
    if _default is None:
        raise RuntimeError("call load_model first")
    return _default.translate(pose_array, beam)
