"""Check that the poses and references a hand-off needs are all present. Counts only: no sentence text is printed and no file is
written.

For each set in --sets (default: train_3k eval300 strict week6_pose_clips c1_terms_test c1_terms_dev stress_eval) the ids are
read from <manifests>/<set>.csv (clip_id column; for stress_eval the references are looked up through source_clip_id). A pose
counts as found when <clip_id>.pkl exists in any --poses folder: each expected file is tested with an existence check, the
folders are never listed or scanned, and no pose is opened or unpickled. A reference counts as found only when it is
non-empty. --references is read for its id and reference columns only.

One line per set: set, ids, poses found, poses missing, references found, references missing. Exit 1 if anything is missing in
the selected sets.

    python data/check_handoff.py --poses local/poses local/poses_week6 --references local/references.csv
Options: --manifests <dir> (default manifests/), --sets <names...>, --count-extra (also lists the pose folders, once, and
prints how many .pkl names are not an id of any selected set, using the poses' own clip_ids; off by default).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETS = ["train_3k", "eval300", "strict", "week6_pose_clips", "c1_terms_test", "c1_terms_dev", "stress_eval"]


# The id and column handling below is reimplemented from eval/run_eval.py (clip_stem, read_manifest, read_references) on
# purpose: importing that module needs sacrebleu, which this check must not require.
def clip_stem(clip_id):
    return os.path.splitext(os.path.basename(clip_id.strip()))[0]


def read_ids(path, column="clip_id"):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        if column not in (rd.fieldnames or []):
            sys.exit(f"{path}: needs a {column} column")
        return [clip_stem(r[column]) for r in rd]


def read_references(path):
    """{clip_id: reference}: accepts (clip_id, reference) or ('video filename', 'sentence text'). Only those two columns."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        kid = "clip_id" if "clip_id" in cols else "video filename"
        kref = "reference" if "reference" in cols else "sentence text"
        if kid not in cols or kref not in cols:
            sys.exit(f"{path}: need clip_id,reference or 'video filename','sentence text'")
        return {clip_stem(r[kid]): (r[kref] or "").strip() for r in rd}


def has_pose(pose_dirs, clip_id):
    return any((d / f"{clip_id}.pkl").is_file() for d in pose_dirs)


def check_set(name, manifests, pose_dirs, refs):
    """(ids, poses found, references found); ids are clip ids, references come from source_clip_id when the set has one."""
    path = Path(manifests) / f"{name}.csv"
    ids = read_ids(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        has_source = "source_clip_id" in (csv.DictReader(fh).fieldnames or [])
    ref_ids = read_ids(path, "source_clip_id") if has_source else ids
    poses = sum(has_pose(pose_dirs, c) for c in ids)
    found = sum(bool(refs.get(c)) for c in ref_ids)
    return len(ids), poses, found


def count_extra(pose_dirs, expected):
    """Number of distinct .pkl names in the pose folders that are not in `expected` (this lists the folders)."""
    names = set()
    for d in pose_dirs:
        names.update(Path(p).stem for p in os.listdir(d) if p.endswith(".pkl"))
    return len(names - expected)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", type=Path, nargs="+", required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--manifests", type=Path, default=ROOT / "manifests")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--count-extra", action="store_true")
    args = ap.parse_args(argv)

    refs = read_references(args.references)
    print(f"{'set':18s} {'ids':>6s} {'poses_found':>11s} {'poses_missing':>13s} {'refs_found':>10s} {'refs_missing':>12s}")
    missing_any = False
    expected = set()
    for name in args.sets:
        n, poses, found = check_set(name, args.manifests, args.poses, refs)
        print(f"{name:18s} {n:6d} {poses:11d} {n - poses:13d} {found:10d} {n - found:12d}")
        missing_any |= poses < n or found < n
        if args.count_extra:
            expected.update(read_ids(Path(args.manifests) / f"{name}.csv"))
    if args.count_extra:
        bad = [d for d in args.poses if not d.is_dir()]
        if bad:
            sys.exit(f"--count-extra: not a folder: {len(bad)} of the --poses paths")
        print(f"pose files not in any listed set: {count_extra(args.poses, expected)}")
    print("MISSING" if missing_any else "all found")
    return 1 if missing_any else 0


if __name__ == "__main__":
    sys.exit(main())
