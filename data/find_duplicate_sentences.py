"""Find sentences that occur in more than one article. Outputs hold IDs and counts only; sentence text is never printed or
written.

Reads ONLY the 'video filename' and 'sentence text' columns of local/videos.csv (same columns as make_edge_flags.py) and
the clips of manifests/{train,val,test,strict}.csv (clips in no split are ignored). A sentence is normalised by NFKC,
lowercasing, replacing every punctuation character (Unicode category P*) with a space and collapsing whitespace; sentences
that normalise to nothing are ignored. Clips with the same normalised sentence form a group; only groups that span 2 or more
different articles are kept.

Writes manifests/duplicate_sentences.csv (LF line endings): clip_id, group_id, article_id, split, group_size.
group_id is an integer 1..N, numbered by the smallest clip_id of each group; rows are sorted by group_id, then clip_id.
group_size counts all clips in the group. Prints counts only: groups, clips in groups, clips in groups per split (and for
eval300, which is a subset of test), and how many val, test, strict and eval300 clips have a sentence that also appears in
train (text overlap with train, counted over all such clips, not only those in kept groups).

    python data/find_duplicate_sentences.py
Options: --videos <csv>, --manifests <dir>, --out <csv>.
"""
import argparse
import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test", "strict")
FIELDS = ["clip_id", "group_id", "article_id", "split", "group_size"]
_SPACE = re.compile(r"\s+")


def normalise(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return _SPACE.sub(" ", text).strip()


def read_manifests(manifest_dir):
    """{clip_id: (article_id, split)} over train, val, test and strict; a clip in two manifests stops the run."""
    out = {}
    for split in SPLITS:
        p = Path(manifest_dir) / f"{split}.csv"
        if not p.exists():
            sys.exit(f"{p} missing - run python data/make_manifests.py")
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["clip_id"] in out:
                    sys.exit(f"clip {r['clip_id']} is in two manifests - not guessing, stopping.")
                out[r["clip_id"]] = (r["article_id"], split)
    return out


def read_eval300(manifest_dir):
    p = Path(manifest_dir) / "eval300.csv"
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        return {r["clip_id"] for r in csv.DictReader(f)}


def group_clips(videos_csv, clips):
    """{normalised sentence: [clip_id]} for the clips in `clips`; the text is only ever a dict key in memory."""
    groups = defaultdict(list)
    seen = set()
    with open(videos_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            i_name, i_text = header.index("video filename"), header.index("sentence text")
        except ValueError as e:
            sys.exit(f"{videos_csv}: missing required column ({e}). Columns found: {header}")
        for rec in reader:
            name = rec[i_name].strip()
            cid = name[:-4] if name.endswith(".mp4") else None
            if cid is None or cid not in clips:
                continue
            if cid in seen:
                sys.exit(f"{videos_csv}: clip {cid} appears more than once - not guessing, stopping.")
            seen.add(cid)
            key = normalise(rec[i_text])
            if key:
                groups[key].append(cid)
    missing = len(clips) - len(seen)
    if missing:
        sys.exit(f"{missing} manifest clip(s) have no row in {Path(videos_csv).name} - not guessing, stopping.")
    return groups


def build(groups, clips):
    """([(clip_id, group_id, article_id, split, group_size)], {clip_id: group_id}) for groups spanning >= 2 articles."""
    kept = [sorted(ids) for ids in groups.values() if len({clips[c][0] for c in ids}) >= 2]
    kept.sort(key=lambda ids: ids[0])
    rows = []
    for gid, ids in enumerate(kept, 1):
        rows += [(c, gid, clips[c][0], clips[c][1], len(ids)) for c in ids]
    return rows


def train_overlap(groups, clips, eval300):
    """Counts of val/test/strict/eval300 clips whose normalised sentence also appears in a train clip."""
    counts = {"val": 0, "test": 0, "strict": 0, "eval300": 0}
    for ids in groups.values():
        if not any(clips[c][1] == "train" for c in ids):
            continue
        for c in ids:
            split = clips[c][1]
            if split in counts:
                counts[split] += 1
            if c in eval300:
                counts["eval300"] += 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "local" / "videos.csv")
    ap.add_argument("--manifests", type=Path, default=ROOT / "manifests")
    ap.add_argument("--out", type=Path, default=None, help="default <manifests>/duplicate_sentences.csv")
    args = ap.parse_args(argv)
    out_path = args.out or args.manifests / "duplicate_sentences.csv"
    if not args.videos.exists():
        sys.exit(f"{args.videos} not found. Copy the dataset's videos.csv to local/videos.csv (local/ is git-ignored).")

    clips = read_manifests(args.manifests)
    eval300 = read_eval300(args.manifests)
    groups = group_clips(args.videos, clips)
    rows = build(groups, clips)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(out_path)

    print(f"manifest clips={len(clips)} distinct normalised sentences={len(groups)}")
    print(f"groups spanning >= 2 articles={len({r[1] for r in rows})} clips in groups={len(rows)} wrote {out_path}")
    for split in SPLITS:
        print(f"  clips in groups, {split:7s} {sum(r[3] == split for r in rows):6d}")
    print(f"  clips in groups, eval300  {sum(r[0] in eval300 for r in rows):6d}")
    ov = train_overlap(groups, clips, eval300)
    print("clips whose sentence also appears in train: " + ", ".join(f"{k}={v}" for k, v in ov.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
