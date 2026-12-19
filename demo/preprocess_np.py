"""Numpy-only reference for the preprocessing in front of the ST-GCN (see PREPROCESS_SPEC.md).

Raw landmarks (T, 75, 2): pose 0:33, right hand 33:54, left hand 54:75, (x, y), undetected points are zeros.
A longer second axis, such as the (T, 543, 2) of extract_poses.py, is accepted; rows 75 onwards (face) are ignored.
preprocess(raw) and preprocess_mirrored(raw) return the model input (2, 128, 27), float32. Arithmetic is float64.
"""
import numpy as np

MAX_FRAMES = 128
POINTS_USED = 75
RIGHT_HAND = list(range(33, 54))          # raw indices
LEFT_HAND = list(range(54, 75))           # raw indices
SHOULDER_A, SHOULDER_B = 11, 12           # raw (= pose) indices used for centre and scale
HAND_JOINTS = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]          # within one hand
KEPT_POSE = [0, 2, 5, 11, 12, 13, 14]                      # raw indices
KEPT_LEFT_HAND = [54 + j for j in HAND_JOINTS]             # raw indices
KEPT_RIGHT_HAND = [33 + j for j in HAND_JOINTS]            # raw indices
KEPT = KEPT_POSE + KEPT_LEFT_HAND + KEPT_RIGHT_HAND        # the 27 model keypoints: pose, LEFT hand, RIGHT hand
MIRROR_POSE_PAIRS = [(2, 5), (11, 12), (13, 14)]


def _raw(raw):
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim != 3 or a.shape[1] < POINTS_USED or a.shape[2] != 2:
        raise ValueError(f"expected (T, {POINTS_USED}, 2) landmarks, got {a.shape}")
    return a[:, :POINTS_USED]


def mirror(raw):
    """(T, 75, 2) raw landmarks mirrored: x -> 1 - x on detected points, left and right swapped."""
    a = _raw(raw)
    detected = (a != 0).any(axis=2)                   # a point is undetected only if x and y are both 0
    m = a.copy()
    m[:, :, 0] = np.where(detected, 1.0 - a[:, :, 0], 0.0)
    for i, j in MIRROR_POSE_PAIRS:
        m[:, [i, j]] = m[:, [j, i]]
    right, left = m[:, RIGHT_HAND], m[:, LEFT_HAND]   # advanced indexing: both are copies
    m[:, RIGHT_HAND], m[:, LEFT_HAND] = left, right
    return m


def frames_kept(length):
    """Indices of the frames kept from a clip longer than MAX_FRAMES."""
    increment = min(MAX_FRAMES / length, 1.0)
    total, kept = 0, []
    for i in range(length):
        total += increment
        if total > len(kept):
            kept.append(i)
    return kept[:MAX_FRAMES]


def preprocess64(raw):
    """The model input before the cast to float32."""
    a = _raw(raw)
    length = len(a)
    if length > MAX_FRAMES:
        a = a[frames_kept(length)]
    if length < MAX_FRAMES:                           # zero frames at the end, BEFORE normalisation
        a = np.pad(a, ((0, MAX_FRAMES - length), (0, 0), (0, 0)))
    first, second = a[:, SHOULDER_A], a[:, SHOULDER_B]
    center = np.cumsum((second + first) / 2, axis=0)[-1] / len(a)       # summed frame by frame
    mean_dist = np.mean(np.sqrt(((first - second) ** 2).sum(-1)))
    if mean_dist != 0:                                # otherwise neither centred nor scaled
        a = (a - center) * (1.0 / mean_dist)
    return np.transpose(a[:, KEPT], (2, 0, 1))


def preprocess(raw):
    return preprocess64(raw).astype(np.float32)


def preprocess_mirrored(raw):
    return preprocess(mirror(raw))
