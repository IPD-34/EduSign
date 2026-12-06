"""Counts and durations of the strict unseen-signer set, by signer, article and signer+article. Outputs hold IDs and
numbers only, no sentence text.

Reads manifests/strict.csv (clip_id, article_id, signer_id, split) and manifests/edge_candidates_test.csv (clip_id,
article_id, signer_id, split, flag). Durations come from the 'video length' column of local/videos.csv (seconds; on the
1,300 clips that also have extraction stats it matches n_frames / fps within 0.07 s). Only the 'video filename' and 'video
length' columns are read; the sentence column is never touched. Stops if a strict clip has no numeric duration.

Writes, to --out-dir (default manifests/):
    strict_stats_by_signer.csv          signer_id, clips, articles, total_duration_s, mean_duration_s
    strict_stats_by_article.csv         article_id, signer_id, clips, total_duration_s   (one row per article+signer pair)
    strict_stats_by_signer_article.csv  signer_id, article_id, clips
Durations are written with 3 decimals; rows are sorted by signer_id, then numeric article_id, so reruns are identical.
Prints counts only: strict clips, signers, articles, total duration, and for the edge candidates the clips per flag and
the number of unique clips.

    python data/make_strict_stats.py
Options: --strict, --candidates, --videos, --out-dir.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BY_SIGNER = ["signer_id", "clips", "articles", "total_duration_s", "mean_duration_s"]
BY_ARTICLE = ["article_id", "signer_id", "clips", "total_duration_s"]
BY_SIGNER_ARTICLE = ["signer_id", "article_id", "clips"]


def read_rows(path, need):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found")
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if not set(need) <= set(rd.fieldnames or []):
            sys.exit(f"{path}: needs columns {need}, found {rd.fieldnames}")
        return list(rd)


def read_durations(videos_csv, wanted):
    """{clip_id: seconds} for the wanted clips, from the 'video filename' and 'video length' columns only."""
    out = {}
    with open(videos_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            i_name, i_len = header.index("video filename"), header.index("video length")
        except ValueError as e:
            sys.exit(f"{videos_csv}: missing required column ({e}). Columns found: {header}")
        for rec in reader:
            name = rec[i_name].strip()
            if name.endswith(".mp4") and name[:-4] in wanted:
                try:
                    out[name[:-4]] = float(rec[i_len])
                except ValueError:
                    sys.exit(f"{videos_csv}: a strict clip has a non-numeric video length - not guessing, stopping.")
    missing = len(wanted) - len(out)
    if missing:
        sys.exit(f"{missing} strict clip(s) have no duration in {Path(videos_csv).name} - not guessing, stopping.")
    return out


def compute(strict_rows, dur):
    """The three tables as lists of tuples, deterministic order."""
    by_signer = defaultdict(lambda: [0, set(), 0.0])
    by_pair = defaultdict(lambda: [0, 0.0])
    for r in strict_rows:
        s, a, d = r["signer_id"], r["article_id"], dur[r["clip_id"]]
        by_signer[s][0] += 1
        by_signer[s][1].add(a)
        by_signer[s][2] += d
        by_pair[(s, a)][0] += 1
        by_pair[(s, a)][1] += d
    key = lambda sa: (sa[0], int(sa[1]))  # noqa: E731
    signer_rows = [(s, n, len(arts), f"{tot:.3f}", f"{tot / n:.3f}") for s, (n, arts, tot) in sorted(by_signer.items())]
    pairs = sorted(by_pair, key=key)
    article_rows = [(a, s, by_pair[(s, a)][0], f"{by_pair[(s, a)][1]:.3f}") for s, a in sorted(pairs, key=lambda sa: (int(sa[1]), sa[0]))]
    pair_rows = [(s, a, by_pair[(s, a)][0]) for s, a in pairs]
    return signer_rows, article_rows, pair_rows


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", type=Path, default=ROOT / "manifests" / "strict.csv")
    ap.add_argument("--candidates", type=Path, default=ROOT / "manifests" / "edge_candidates_test.csv")
    ap.add_argument("--videos", type=Path, default=ROOT / "local" / "videos.csv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "manifests")
    args = ap.parse_args(argv)
    if not args.videos.exists():
        sys.exit(f"{args.videos} not found. Copy the dataset's videos.csv to local/videos.csv (local/ is git-ignored).")

    strict = read_rows(args.strict, ["clip_id", "article_id", "signer_id"])
    cands = read_rows(args.candidates, ["clip_id", "flag"])
    if len({r["clip_id"] for r in strict}) != len(strict):
        sys.exit(f"{args.strict}: clip ids repeat - not guessing, stopping.")
    dur = read_durations(args.videos, {r["clip_id"] for r in strict})
    signer_rows, article_rows, pair_rows = compute(strict, dur)
    write_csv(args.out_dir / "strict_stats_by_signer.csv", BY_SIGNER, signer_rows)
    write_csv(args.out_dir / "strict_stats_by_article.csv", BY_ARTICLE, article_rows)
    write_csv(args.out_dir / "strict_stats_by_signer_article.csv", BY_SIGNER_ARTICLE, pair_rows)

    total = sum(dur.values())
    print(f"strict clips={len(strict)} signers={len(signer_rows)} articles={len({r['article_id'] for r in strict})} "
          f"total duration={total:.1f} s")
    per_flag = Counter(r["flag"] for r in cands)
    print("edge candidates, clips per flag: " + ", ".join(f"{k}={per_flag[k]}" for k in sorted(per_flag)))
    print(f"edge candidates: rows={len(cands)} unique clips={len({r['clip_id'] for r in cands})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
