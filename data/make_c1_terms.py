"""C1 term selection for ASL STEM Wiki: find candidate terms in the sentence text, then build ID-only term manifests.

Sentence text is read ONLY from local/videos.csv ('video filename' and 'sentence text' columns, as make_edge_flags.py
does) and is never printed or written outside local/. Everything written under manifests/ contains IDs and counts only.
Both subcommands print counts only.

1) candidates --set test|dev
   Tokens: lowercase alphabetic runs of at least 4 letters (a token counts once per clip). The --top-n (default 2000)
   most frequent tokens by clip count in train.csv are excluded (ties broken alphabetically).
   Eval clips: test.csv for --set test, val.csv for --set dev.
   Confirmation pool: clips in train.csv that are NOT in train_3k.csv.
   A token is kept if it occurs in >= --min-clips eval clips (default 5), >= --min-signers distinct eval signers
   (default 2), >= --min-articles distinct eval articles (default 2) and in >= 3 pool clips.
   Writes local/c1_candidates_<set>.csv: term, eval_clips, eval_signers, eval_articles, pool_clips, sorted by
   eval_articles desc, eval_clips desc, term.

2) build --set test|dev --terms local/c1_terms_<set>.txt   (one term per line)
   Every term must be a candidate for that set; for --set dev no term may be in the test terms file (--test-terms,
   default local/c1_terms_test.txt). Term ids are T001... (test) or D001... (dev) over the sorted terms.
   Per term, with random.Random("42:<term>") over clip ids sorted first: up to 10 eval clips (role=test) and up to 3
   pool clips (role=confirmation), the latter disjoint from the chosen eval clips by clip_id and article_id and
   preferring signers that are not among the term's chosen eval clips. A term with no confirmation clip stops the build.
   Writes manifests/c1_terms_<set>.csv (clip_id, signer_id, article_id, term_id, role), manifests/c1_term_stats_<set>.csv
   (term_id, eval_clips, eval_signers, eval_articles, confirm_clips: counts of the clips chosen into the manifest, no
   words) and local/c1_terms_<set>_ids.csv (term_id, term; local only, never put it in manifests/).
   Whether a term is fingerspelled or has an ambiguity partner is not assessed here.

    python data/make_c1_terms.py candidates --set test
    python data/make_c1_terms.py build --set test --terms local/c1_terms_test.txt
Option --out-manifests <folder> writes the two manifests there instead of into --manifests (inputs are still read from --manifests).
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
TOP_N = 2000
MIN_TOKEN_LEN = 4
MIN_CLIPS, MIN_SIGNERS, MIN_ARTICLES, MIN_POOL = 5, 2, 2, 3
N_EVAL, N_CONFIRM = 10, 3
EVAL_SPLIT = {"test": "test", "dev": "val"}
PREFIX = {"test": "T", "dev": "D"}
TOKEN_RE = re.compile(r"[^\W\d_]{%d,}" % MIN_TOKEN_LEN)
CAND_FIELDS = ["term", "eval_clips", "eval_signers", "eval_articles", "pool_clips"]
MAN_FIELDS = ["clip_id", "signer_id", "article_id", "term_id", "role"]
STAT_FIELDS = ["term_id", "eval_clips", "eval_signers", "eval_articles", "confirm_clips"]


def tokens(text):
    return frozenset(TOKEN_RE.findall(text.lower()))


def read_manifest(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} missing - run python data/make_manifests.py")
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["clip_id"], r["signer_id"], r["article_id"]) for r in csv.DictReader(f)]


def sentence_tokens(videos_csv, wanted):
    """{clip_id: frozenset(tokens)} for the wanted clips; the text itself is never stored."""
    out = {}
    with open(videos_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            i_name, i_text = header.index("video filename"), header.index("sentence text")
        except ValueError as e:
            sys.exit(f"{videos_csv}: missing required column ({e}). Columns found: {header}")
        for rec in reader:
            name = rec[i_name].strip()
            if not name.endswith(".mp4") or name[:-4] not in wanted:
                continue
            cid = name[:-4]
            if cid in out:
                sys.exit(f"{videos_csv}: clip {cid} appears more than once - not guessing, stopping.")
            out[cid] = tokens(rec[i_text])
    missing = len(wanted) - len(out)
    if missing:
        sys.exit(f"{missing} manifest clip(s) have no row in {Path(videos_csv).name} - not guessing, stopping.")
    return out


def load_sets(manifests, set_name):
    """(eval_rows, pool_rows, train_rows) as lists of (clip_id, signer_id, article_id)."""
    manifests = Path(manifests)
    train = read_manifest(manifests / "train.csv")
    in_3k = {r[0] for r in read_manifest(manifests / "train_3k.csv")}
    return read_manifest(manifests / f"{EVAL_SPLIT[set_name]}.csv"), [r for r in train if r[0] not in in_3k], train


def atomic_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    tmp.replace(path)


def find_candidates(eval_rows, pool_rows, train_rows, feats, top_n=TOP_N, min_clips=MIN_CLIPS,
                    min_signers=MIN_SIGNERS, min_articles=MIN_ARTICLES, min_pool=MIN_POOL):
    freq = Counter(t for r in train_rows for t in feats[r[0]])
    frequent = {t for t, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]}
    ev = {}
    for cid, sid, aid in eval_rows:
        for t in feats[cid]:
            if t not in frequent:
                ev.setdefault(t, []).append((sid, aid))
    pool = Counter(t for r in pool_rows for t in feats[r[0]])
    out = []
    for t, items in ev.items():
        signers, articles = {s for s, _ in items}, {a for _, a in items}
        if len(items) >= min_clips and len(signers) >= min_signers and len(articles) >= min_articles \
                and pool[t] >= min_pool:
            out.append((t, len(items), len(signers), len(articles), pool[t]))
    out.sort(key=lambda r: (-r[3], -r[1], r[0]))
    return out, len(frequent), len(ev)


def cmd_candidates(args):
    eval_rows, pool_rows, train_rows = load_sets(args.manifests, args.set)
    wanted = {r[0] for r in eval_rows} | {r[0] for r in train_rows}
    feats = sentence_tokens(args.videos, wanted)
    cands, n_freq, n_eval_tokens = find_candidates(
        eval_rows, pool_rows, train_rows, feats, args.top_n, args.min_clips, args.min_signers, args.min_articles)
    out = args.local / f"c1_candidates_{args.set}.csv"
    atomic_csv(out, CAND_FIELDS, cands)
    print(f"set={args.set} eval clips={len(eval_rows)} pool clips={len(pool_rows)} train clips={len(train_rows)}")
    print(f"frequent tokens excluded={n_freq} eval tokens outside them={n_eval_tokens} candidates={len(cands)}")
    print(f"wrote {len(cands)} rows to {out}")
    return 0


def read_terms(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} not found")
    terms = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(set(terms)) != len(terms):
        sys.exit(f"{path}: a term is listed more than once")
    return terms


def pick_term(term, eval_rows, pool_rows, feats):
    """([chosen eval rows], [chosen confirmation rows]) for one term; rows are (clip_id, signer_id, article_id)."""
    ev = sorted(r for r in eval_rows if term in feats[r[0]])
    chosen = sorted(random.Random(f"{SEED}:{term}").sample(ev, min(N_EVAL, len(ev))))
    ev_ids, ev_articles = {r[0] for r in chosen}, {r[2] for r in chosen}
    ev_signers = {r[1] for r in chosen}
    pool = sorted(r for r in pool_rows if term in feats[r[0]] and r[0] not in ev_ids and r[2] not in ev_articles)
    rng = random.Random(f"{SEED}:{term}:confirm")
    preferred = [r for r in pool if r[1] not in ev_signers]
    rest = [r for r in pool if r[1] in ev_signers]
    conf = rng.sample(preferred, min(N_CONFIRM, len(preferred)))
    if len(conf) < N_CONFIRM:
        conf += rng.sample(rest, min(N_CONFIRM - len(conf), len(rest)))
    return chosen, sorted(conf)


def cmd_build(args):
    cand_path = args.local / f"c1_candidates_{args.set}.csv"
    if not cand_path.exists():
        sys.exit(f"{cand_path} missing - run the candidates subcommand first")
    with open(cand_path, newline="", encoding="utf-8") as f:
        candidates = {r["term"] for r in csv.DictReader(f)}
    terms = sorted(read_terms(args.terms))
    if not terms:
        sys.exit("terms file is empty")
    bad = [t for t in terms if t not in candidates]
    if bad:
        sys.exit(f"{len(bad)} term(s) are not candidates for set {args.set} - not guessing, stopping.")
    if args.set == "dev":
        overlap = set(terms) & set(read_terms(args.test_terms))
        if overlap:
            sys.exit(f"{len(overlap)} dev term(s) are also in the test terms file - stopping.")

    eval_rows, pool_rows, _ = load_sets(args.manifests, args.set)
    feats = sentence_tokens(args.videos, {r[0] for r in eval_rows} | {r[0] for r in pool_rows})
    manifest_rows, stats, ids = [], [], []
    for i, term in enumerate(terms, 1):
        tid = f"{PREFIX[args.set]}{i:03d}"
        ev, conf = pick_term(term, eval_rows, pool_rows, feats)
        if not ev:
            sys.exit(f"{tid} has no eval clip - stopping.")
        if not conf:
            sys.exit(f"{tid} has no confirmation clip - stopping.")
        manifest_rows += [(c, s, a, tid, "test") for c, s, a in ev] + [(c, s, a, tid, "confirmation") for c, s, a in conf]
        stats.append((tid, len(ev), len({r[1] for r in ev}), len({r[2] for r in ev}), len(conf)))
        ids.append((tid, term))
    out_dir = args.out_manifests or args.manifests
    atomic_csv(out_dir / f"c1_terms_{args.set}.csv", MAN_FIELDS, manifest_rows)
    atomic_csv(out_dir / f"c1_term_stats_{args.set}.csv", STAT_FIELDS, stats)
    atomic_csv(args.local / f"c1_terms_{args.set}_ids.csv", ["term_id", "term"], ids)
    n_test = sum(r[4] == "test" for r in manifest_rows)
    print(f"set={args.set} terms={len(terms)} test clips={n_test} confirmation clips={len(manifest_rows) - n_test}")
    print(f"eval signers={len({r[1] for r in manifest_rows if r[4] == 'test'})} "
          f"confirmation signers={len({r[1] for r in manifest_rows if r[4] == 'confirmation'})}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "local" / "videos.csv")
    ap.add_argument("--manifests", type=Path, default=ROOT / "manifests")
    ap.add_argument("--local", type=Path, default=ROOT / "local", help="folder for the local-only files")
    ap.add_argument("--out-manifests", type=Path, default=None,
                    help="folder for the two manifests the build writes (default: --manifests, which is also where the inputs are read)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--set", choices=sorted(EVAL_SPLIT), required=True)
    c.add_argument("--min-clips", type=int, default=MIN_CLIPS)
    c.add_argument("--min-signers", type=int, default=MIN_SIGNERS)
    c.add_argument("--min-articles", type=int, default=MIN_ARTICLES)
    c.add_argument("--top-n", type=int, default=TOP_N)
    c.set_defaults(fn=cmd_candidates)
    b = sub.add_parser("build")
    b.add_argument("--set", choices=sorted(EVAL_SPLIT), required=True)
    b.add_argument("--terms", type=Path, required=True)
    b.add_argument("--test-terms", type=Path, default=ROOT / "local" / "c1_terms_test.txt")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    if not args.videos.exists():
        sys.exit(f"{args.videos} not found. Copy the dataset's videos.csv to local/videos.csv (local/ is git-ignored).")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
