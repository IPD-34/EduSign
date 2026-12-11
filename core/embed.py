"""Pose-only embedding from models.Uni_Sign (models.py:267), before the text prefix."""
import numpy as np
import torch

from core import infer


def _fused_pose_tokens(model, src):
    """The inspected pose branch, models.py:220-267; no mT5/tokenizer call."""
    features, body = [], None
    for part in model.modes:
        projected = model.proj_linear[part](src[part]).permute(0, 3, 1, 2)
        feature = model.gcn_modules[part](projected)
        if part == 'body':
            body = feature
        else:
            joint = {'left': -2, 'right': -1, 'face_all': 0}[part]
            feature = feature + body[..., joint][..., None].detach()
        feature = model.fusion_gcn_modules[part](feature)
        features.append(feature.mean(-1).transpose(1, 2))
    return model.pose_proj(torch.cat(features, dim=-1) + model.part_para)


@torch.no_grad()
def embed(pose_array):
    """Use core.infer.load_model's default; return unit-norm float32 (D,)."""
    return embed_raw(infer.retained_to_raw(pose_array))


@torch.no_grad()
def embed_raw(raw):
    """Embed a raw pose dictionary through the existing online loader."""
    translator = infer._default
    if translator is None:
        raise RuntimeError("call load_model first")
    if len(raw['scores']) > 256:
        raise ValueError("pose exceeds the 256-frame cap after subsampling")
    sample = infer.runtime.pose_sample(translator.loader, raw)
    src, _ = translator.loader.collate_fn([sample])
    src = infer.runtime.to_device(src, translator.device)
    valid = src['attention_mask'][0].bool()
    if not valid.any():
        raise ValueError("pose has no valid frames")
    # The online API has B=1. Remove collator padding before temporal convolutions
    # as well as pooling, so padded frames cannot alter valid boundary features.
    src = {part: src[part][:, valid] for part in translator.model.modes}
    translator.model.eval()
    tokens = _fused_pose_tokens(translator.model, src)
    pooled = tokens[0].mean(0)
    norm = torch.linalg.vector_norm(pooled)
    if not torch.isfinite(norm) or norm < 1e-8:
        raise ValueError("pooled pose vector must have finite norm at least 1e-8")
    return (pooled / norm).cpu().numpy().astype(np.float32, copy=False)
