"""Offline, stdout-only OpenASL smoke test; never writes predictions or data.

Pass --unisign-dir, --checkpoint and --pose-dir. Optional --clip-ids selects
exactly three stems; otherwise the first three sorted local pickles are read.
Only load trusted local pickle/checkpoint files. No files are downloaded.
"""
import argparse
from importlib import metadata
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def installed_versions():
    versions = {}
    for name in ("torch", "transformers", "peft", "sacrebleu", "rouge-score", "numpy", "pyyaml", "pytest"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "UNKNOWN (not installed)"
    return versions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unisign-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pose-dir", type=Path, required=True)
    parser.add_argument("--clip-ids", nargs=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def input_files(args):
    missing = []
    for path in (args.unisign_dir / "run_batch_unisign.py",
                 args.unisign_dir / "config.py", args.checkpoint):
        if not path.is_file():
            missing.append(str(path))
    if not args.pose_dir.is_dir():
        missing.append(str(args.pose_dir))
    if args.clip_ids:
        if len(set(args.clip_ids)) != 3 or any(Path(c).name != c or c.endswith(".pkl") for c in args.clip_ids):
            raise ValueError("--clip-ids must be three distinct filename stems")
        files = [args.pose_dir / (c + ".pkl") for c in args.clip_ids]
        missing.extend(str(p) for p in files if not p.is_file())
    else:
        files = sorted(args.pose_dir.glob("*.pkl"))[:3]
        if len(files) != 3:
            missing.append(f"three local pose clips in {args.pose_dir} (found {len(files)})")
    if missing:
        raise FileNotFoundError("Missing: " + "; ".join(missing))
    return files


def validate_pose(pose):
    """The real loader consumes RTMW arrays and selects/normalizes 69 points."""
    kp, scores = np.asarray(pose["keypoints"]), np.asarray(pose["scores"])
    if kp.ndim != 4 or kp.shape[1:] != (1, 133, 2) or scores.shape != kp.shape[:-1]:
        raise ValueError("Expected keypoints (frames,1,133,2), scores (frames,1,133)")
    if len(kp) == 0 or not np.isfinite(kp).all() or not np.isfinite(scores).all():
        raise ValueError("Pose must contain finite, nonempty frames")


def main(argv=None):
    args = parse_args(argv)
    try:
        files = input_files(args)
        print(f"installed: {installed_versions()}", flush=True)
        # Set before importing torch/transformers; the smoke test is offline.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from eval import run_eval, subsample
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; a torch CUDA build and GPU are required")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        cfg = {"unisign_dir": str(args.unisign_dir.resolve()),
               "checkpoint": str(args.checkpoint.resolve()), "dtype": "fp32",
               "max_frames": 256, "seed": args.seed}
        poses = []
        load = run_eval.make_pose_loader(str(args.pose_dir.resolve()))
        for path in files:
            pose = load(path.stem)
            validate_pose(pose)
            poses.append(subsample.subsample_pose(pose, 256))
        translate, device, versions = run_eval.build_translate(cfg)
        print(f"device: {device}; versions: {versions}", flush=True)
        print("seed: %s; fp32; frames <=256; beam 4; max_new_tokens 100" % args.seed, flush=True)
        for path, pose in zip(files, poses):
            text = translate(pose)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"Empty translation for {path.name}")
            print(f"{path.stem}: {text}", flush=True)
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
