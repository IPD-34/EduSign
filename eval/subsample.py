r"""Deterministic replacement for Uni-Sign's random frame subsampling.

Original branch (Uni-Sign/datasets.py, S2T_Dataset_online.load_pose):

    637  duration = len(pose['scores'])
    640  if duration > self.max_length:
    641      tmp = sorted(random.sample(range(duration), k=self.max_length))
    642  else:
    643      tmp = list(range(duration))
    ...
    647  skeletons = pose['keypoints']
    648  confs = pose['scores']
    651  for index in tmp: skeletons_tmp.append(skeletons[index]); confs_tmp.append(confs[index])

The same branch exists at datasets.py:473 (S2T_Dataset) and :573 (S2T_Dataset_news).
The cap comes from `self.max_length = args.max_length` (datasets.py:611) whose
default is 256 (utils.py:523, `--max_length`). Output of the random branch: exactly
max_length indices, sorted (temporal order), distinct, drawn without replacement.
Keys indexed: pose['keypoints'] and pose['scores'] (per-frame sequences).
"""

import numpy as np

DEFAULT_MAX_FRAMES = 256  # utils.py:523 (--max_length default)


def validate_max_frames(max_frames):
    if isinstance(max_frames, bool) or not isinstance(max_frames, (int, np.integer)) or not 1 <= max_frames <= DEFAULT_MAX_FRAMES:
        raise ValueError("max_frames must be an integer from 1 to 256")


def subsample_indices(n_frames, max_frames=DEFAULT_MAX_FRAMES):
    """Frame indices to keep, deterministic, in temporal order.

    Keep short clips unchanged; otherwise use numpy linspace with integer
    indices, including both endpoints (only the first for max_frames == 1).
    No caller may raise the hard limit above 256.
    """
    if n_frames < 0:
        raise ValueError("n_frames must be >= 0")
    validate_max_frames(max_frames)
    if n_frames <= max_frames:
        return list(range(n_frames))
    return np.linspace(0, n_frames - 1, num=max_frames, dtype=np.int64).tolist()


def subsample_pose(pose, max_frames=DEFAULT_MAX_FRAMES):
    """Apply subsample_indices to the per-frame entries the original branch indexes.

    Mirrors datasets.py:637-656: duration is len(pose['scores']); 'keypoints' and
    'scores' are indexed with the same indices and returned as lists. Returns a NEW
    dict with only those two keys (as the original discards everything else) and
    does not modify `pose`. Frames themselves are not copied.
    """
    idx = subsample_indices(len(pose["scores"]), max_frames)
    return {
        "keypoints": [pose["keypoints"][i] for i in idx],
        "scores": [pose["scores"][i] for i in idx],
    }
