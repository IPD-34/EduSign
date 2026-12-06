"""Write local/stress_references.csv: each stress clip gets the reference of its source clip.

Reads manifests/stress_eval.csv (columns clip_id, source_clip_id, ...) and the references file that eval/run_eval.py
reads (default local/references.csv: columns clip_id,reference, or 'video filename','sentence text'). Writes
clip_id,reference to --out, one row per stress clip, sorted by clip_id, where the reference is the one of its
source_clip_id. Stops if a source_clip_id has no reference or a stress clip_id repeats. The sentence text is written
ONLY to --out, which must be git-ignored (default local/stress_references.csv; any other path is refused before anything
is read), and is never printed. Prints counts only.

    python data/make_stress_refs.py
Options: --manifest <csv>, --references <csv>, --out <csv>.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_references import is_gitignored  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["clip_id", "reference"]


def stem(clip_id):
    return os.path.splitext(os.path.basename(clip_id.strip()))[0]


def read_references(path):
    """{clip_id stem: reference}, accepting the same two layouts as eval/run_eval.py."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        kid = "clip_id" if "clip_id" in cols else "video filename"
        kref = "reference" if "reference" in cols else "sentence text"
        if kid not in cols or kref not in cols:
            sys.exit(f"{path}: need clip_id,reference or 'video filename','sentence text'")
        return {stem(r[kid]): r[kref].strip() for r in rd}


def read_stress(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if not {"clip_id", "source_clip_id"} <= set(rd.fieldnames or []):
            sys.exit(f"{path}: needs clip_id and source_clip_id columns")
        rows = [(r["clip_id"], r["source_clip_id"]) for r in rd]
    if not rows:
        sys.exit(f"{path} is empty")
    if len({c for c, _ in rows}) != len(rows):
        sys.exit(f"{path}: a stress clip_id repeats - not guessing, stopping.")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests" / "stress_eval.csv")
    ap.add_argument("--references", type=Path, default=ROOT / "local" / "references.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "local" / "stress_references.csv")
    args = ap.parse_args(argv)
    if not is_gitignored(args.out):
        sys.exit(f"{args.out} is not git-ignored; refusing to write reference text there (use a path under local/).")
    for p in (args.manifest, args.references):
        if not p.exists():
            sys.exit(f"{p} not found")

    refs = read_references(args.references)
    stress = read_stress(args.manifest)
    missing = sorted({s for _, s in stress if s not in refs})
    if missing:
        sys.exit(f"{len(missing)} source clip(s) have no reference in {args.references.name}, e.g. {missing[:3]} "
                 "- not guessing, stopping.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows((cid, refs[src]) for cid, src in sorted(stress))
    tmp.replace(args.out)
    print(f"stress clips={len(stress)} source clips={len({s for _, s in stress})} wrote {len(stress)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
