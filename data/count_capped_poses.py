"""Count how many poses hit the 256-frame cap, per pose set. Read-only: nothing is written except the printed table.

A pose set is a manifest (optionally one value of its 'group' column) plus the pose folders to look in. For every manifest clip
that has a <clip_id>.pkl in one of the --poses folders (first folder wins), the pose is loaded and counted as capped when
it holds exactly 256 frames (the extraction cap; clips with fewer frames keep every frame). Clips without a pose are
reported as not found; a set with no poses on this machine is reported as such and skipped. Prints counts only.

    python data/count_capped_poses.py
Defaults: sets eval300, train_3k, week6_strict, week6_edge and stress from manifests/, pose folders local/poses,
local/poses_week6, local/stress_poses and local/poses_test. Override with --poses <dir> (repeatable) and
--set "name|manifest[|group]" (repeatable). Note: .pkl files are unpickled, so only point this at folders you created.
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAP = 256
DEFAULT_SETS = [
    "eval300|manifests/eval300.csv",
    "train_3k|manifests/train_3k.csv",
    "week6_strict|manifests/week6_pose_clips.csv|strict",
    "week6_edge|manifests/week6_pose_clips.csv|edge",
    "stress|manifests/stress_eval.csv",
]
DEFAULT_POSES = ["local/poses", "local/poses_week6", "local/stress_poses", "local/poses_test"]


def parse_set(spec):
    parts = spec.split("|")
    if len(parts) not in (2, 3):
        sys.exit(f"bad --set {spec!r}: use name|manifest or name|manifest|group")
    return parts[0], Path(parts[1]), (parts[2] if len(parts) == 3 else None)


def manifest_ids(path, group=None):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "clip_id" not in (rd.fieldnames or []):
            sys.exit(f"{path}: no clip_id column")
        if group is not None and "group" not in rd.fieldnames:
            sys.exit(f"{path}: no group column")
        return [r["clip_id"] for r in rd if group is None or r["group"] == group]


def find_pose(clip_id, pose_dirs):
    for d in pose_dirs:
        p = Path(d) / f"{clip_id}.pkl"
        if p.exists():
            return p
    return None


def frame_counts(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    n = d.get("n_frames")   # older pose files may lack it
    return len(d["keypoints"]), (int(n) if n is not None else None)


def count_set(ids, pose_dirs):
    """(manifest clips, poses found, capped, capped but original length <= 256)."""
    found = capped = odd = 0
    for cid in ids:
        p = find_pose(cid, pose_dirs)
        if p is None:
            continue
        found += 1
        n_kept, n_orig = frame_counts(p)
        if n_kept == CAP:
            capped += 1
            if n_orig is not None and n_orig <= CAP:
                odd += 1
    return len(ids), found, capped, odd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", action="append", type=Path, help="pose folder (repeatable)")
    ap.add_argument("--set", action="append", dest="sets", help='"name|manifest[|group]" (repeatable)')
    args = ap.parse_args(argv)
    pose_dirs = args.poses or [ROOT / d for d in DEFAULT_POSES]
    pose_dirs = [d for d in pose_dirs if Path(d).is_dir()]
    specs = args.sets or [f"{n}|{ROOT / p}|{g}" if g else f"{n}|{ROOT / p}"
                          for n, p, g in (parse_set(s) for s in DEFAULT_SETS)]
    print(f"{'set':14s} {'manifest':>9s} {'poses':>6s} {'capped':>7s} {'capped %':>9s}")
    notes = []
    for spec in specs:
        name, man, group = parse_set(spec)
        ids = manifest_ids(man, group)
        if ids is None:
            print(f"{name:14s} manifest not found - skipped")
            continue
        total, found, capped, odd = count_set(ids, pose_dirs)
        if found == 0:
            print(f"{name:14s} {total:9d} {'-':>6s} {'-':>7s} {'-':>9s}   no poses on this machine - skipped")
            continue
        print(f"{name:14s} {total:9d} {found:6d} {capped:7d} {100 * capped / found:8.1f}%")
        if found < total:
            notes.append(f"{name}: only {found} of {total} manifest poses are on this machine")
        if odd:
            notes.append(f"{name}: {odd} pose(s) have 256 frames but an original length of 256 or less")
    for n in notes:
        print("note:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
