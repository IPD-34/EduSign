"""Training-only augmentation of normalized RTMW coordinates, before Uni-Sign.

69 order is core.infer.KEPT (datasets.load_part_kp): body 9, left/right
hands 21 each, face 18. Symmetry follows rtmlib coco133.keypoint_info.swap.
Raw extraction x is x/frame_width, so mirroring uses 1-x. Missing joints stay zero.
temporal_jitter is a maximum integer frame-index displacement, sorted afterwards.
"""
import hashlib
import math
import numpy as np

from core.infer import KEPT
from eval.subsample import subsample_pose

MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, *range(30, 51), *range(9, 30),
          *range(59, 50, -1), 64, 63, 62, 61, 60, 67, 66, 65, 68]


def validate_augmentation(config):
    cfg = dict(config or {})
    if set(cfg) - {"enabled", "temporal_jitter", "xy_jitter_std", "hand_dropout_p", "mirror_p"}:
        raise ValueError("unknown augmentation setting")
    if not isinstance(cfg.get("enabled", False), bool):
        raise ValueError("augment.enabled must be boolean")
    jitter = cfg.get("temporal_jitter", 0)
    if isinstance(jitter, bool) or not isinstance(jitter, int) or jitter < 0:
        raise ValueError("temporal_jitter must be a nonnegative integer")
    for key in ("xy_jitter_std", "hand_dropout_p", "mirror_p"):
        value = cfg.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
        if key.endswith('_p') and value > 1:
            raise ValueError(f"{key} must be <=1")
    return cfg


def mirror_pose(pose):
    result = np.asarray(pose, dtype=np.float32)[:, MIRROR].copy()
    result[..., 0] = 1 - result[..., 0]
    result[result[..., 2] <= 0] = 0
    return result


def augment_pose(pose, config, seed):
    cfg = validate_augmentation(config)
    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim != 3 or pose.shape[1:] != (69, 3) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError("expected finite nonempty (frames,69,3)")
    if not cfg.get("enabled", False):
        return pose
    rng = np.random.default_rng(seed)
    result = pose.copy()
    jitter = cfg.get("temporal_jitter", 0)
    if jitter:
        indices = np.sort(np.clip(np.arange(len(pose)) + rng.integers(-jitter, jitter + 1, len(pose)), 0, len(pose) - 1))
        result = result[indices].copy()
    if rng.random() < cfg.get("mirror_p", 0):
        result = mirror_pose(result)
    std = cfg.get("xy_jitter_std", 0)
    if std:
        result[..., :2] = np.clip(result[..., :2] + rng.normal(0, std, result[..., :2].shape), 0, 1)
    for hand in (slice(9, 30), slice(30, 51)):
        if rng.random() < cfg.get("hand_dropout_p", 0):
            result[:, hand] = 0
    result[result[..., 2] <= 0] = 0
    return result


def augment_raw(pose, config, seed, clip_id):
    """No writes; stable per-clip/epoch seed makes mid-epoch replay reproducible."""
    pose = subsample_pose(pose, 256)
    points = np.asarray(pose["keypoints"], dtype=np.float32).copy()
    scores = np.asarray(pose["scores"], dtype=np.float32).copy()
    retained = np.concatenate((points[:, 0, KEPT], scores[:, 0, KEPT, None]), axis=-1)
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode()).digest()
    retained = augment_pose(retained, config, int.from_bytes(digest[:8], 'little'))
    points[:, 0, KEPT], scores[:, 0, KEPT] = retained[..., :2], retained[..., 2]
    return {"keypoints": points, "scores": scores}
