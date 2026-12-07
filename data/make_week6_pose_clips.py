"""Write manifests/week6_pose_clips.csv: the clips to extract poses for in Week 6. IDs only, no text.

Contains every clip of manifests/strict.csv (group "strict") and every unique clip of manifests/edge_candidates_test.csv
(group "edge"); a clip in both gets "strict". Columns: clip_id, group. Rows are sorted by clip_id.

    python data/make_week6_pose_clips.py
Options: --manifests <dir> (default manifests/; strict.csv and edge_candidates_test.csv are read from it),
         --out <csv> (default <manifests>/week6_pose_clips.csv).
Prints counts only.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["clip_id", "group"]


def read_ids(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} missing - run python data/make_manifests.py and data/make_edge_flags.py")
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "clip_id" not in (rd.fieldnames or []):
            sys.exit(f"{path}: no clip_id column")
        return [r["clip_id"] for r in rd]


def build_rows(strict_ids, edge_ids):
    """[(clip_id, group)] sorted by clip_id; strict wins on overlap."""
    groups = {c: "edge" for c in edge_ids}
    groups.update({c: "strict" for c in strict_ids})
    return sorted(groups.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", type=Path, default=ROOT / "manifests")
    ap.add_argument("--out", type=Path, default=None, help="default <manifests>/week6_pose_clips.csv")
    args = ap.parse_args(argv)
    out = args.out or args.manifests / "week6_pose_clips.csv"
    strict = read_ids(args.manifests / "strict.csv")
    edge = read_ids(args.manifests / "edge_candidates_test.csv")
    rows = build_rows(strict, edge)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(out)
    per = Counter(g for _, g in rows)
    print(f"strict={per['strict']} edge={per['edge']} total={len(rows)} (edge clips also in strict: "
          f"{len(set(edge) & set(strict))}) wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
