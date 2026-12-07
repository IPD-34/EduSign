"""Rebuild every file listed in manifests/SHA256SUMS into a temp folder and compare it with the frozen hash.

Nothing in --manifests is written: it is only read for SHA256SUMS. Rebuilt files go to a temp folder that is deleted at the
end, and later steps read the rebuilt files, not the committed ones. Sentence text is never printed; the script prints one
status line per file and a count line.

Steps, in dependency order (each needs only the inputs named):
    make_manifests            train, val, test, strict, eval300, train_500/1k/2k/3k          local/videos.csv
    make_edge_flags           edge_text_flags, edge_candidates_test                          local/videos.csv
    make_strict_stats         strict_stats_by_signer / _by_article / _by_signer_article      local/videos.csv
    find_duplicate_sentences  duplicate_sentences                                            local/videos.csv
    make_week6_pose_clips     week6_pose_clips                                               rebuilt strict + edge candidates
    make_stress_set           stress_eval (--manifest-only)                                  rebuilt eval300
    make_c1_terms             c1_terms_{test,dev}, c1_term_stats_{test,dev}                  local/c1_terms_{test,dev}.txt in --term-lists
                              (its `candidates` step is rerun first, from videos.csv, into the temp folder; `build` needs
                              that candidates file plus the term list, and the dev build also needs the test list)
    make_pose_flags           edge_eval300_pose_flags, edge_week6_pose_flags                 --stats
    make_c1_subset            c1_isolated_subset                                             --wlasl-root

Status per file: OK (LF-normalised SHA-256 equals SHA256SUMS), MISMATCH, SKIPPED (an optional input is missing; not an error)
or FAILED (the step raised or its input is missing for a file that only needs videos.csv). Exit code 1 on any MISMATCH or
FAILED, otherwise 0.

    python data/rebuild_all.py
Options: --videos (default local/videos.csv), --manifests (default manifests), --wlasl-root, --term-lists (default local),
         --stats <path> [<path>]: a .csv FILE is the eval300 stats (local/clip_stats.csv); a FOLDER is the Week 6 stats
         (its chunk*_clip_stats.csv files, e.g. local/week6_stats).
"""
import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import find_duplicate_sentences as fd  # noqa: E402
import freeze_manifests as fz  # noqa: E402
import make_c1_subset as mcs  # noqa: E402
import make_c1_terms as mct  # noqa: E402
import make_edge_flags as mef  # noqa: E402
import make_manifests as mm  # noqa: E402
import make_pose_flags as mpf  # noqa: E402
import make_strict_stats as mss  # noqa: E402
import make_stress_set as mst  # noqa: E402
import make_week6_pose_clips as mwk  # noqa: E402

OK, MISMATCH, SKIPPED, FAILED = "OK", "MISMATCH", "SKIPPED", "FAILED"


class Ctx:
    def __init__(self, tmp, videos, wlasl_root=None, term_lists=None, stats_eval=None, stats_week6=None):
        self.tmp = Path(tmp)
        self.m = self.tmp / "manifests"          # rebuilt manifests
        self.local = self.tmp / "local"          # rebuilt local-only files (candidates, ids)
        self.videos = Path(videos)
        self.wlasl_root = Path(wlasl_root) if wlasl_root else None
        self.term_lists = Path(term_lists) if term_lists else ROOT / "local"
        self.stats_eval = Path(stats_eval) if stats_eval else None
        self.stats_week6 = [Path(p) for p in stats_week6] if stats_week6 else []


class Step:
    """files: names the step writes. needs(ctx) -> None, or a reason string when an optional input is missing.
    videos_only: the files need nothing but videos.csv (and earlier rebuilt files), so a failure is never a skip."""

    def __init__(self, name, files, run, needs=lambda ctx: None, videos_only=False):
        self.name, self.files, self.run, self.needs, self.videos_only = name, list(files), run, needs, videos_only


def _quiet(fn, argv):
    with contextlib.redirect_stdout(io.StringIO()):
        code = fn(argv)
    if code not in (0, None):
        raise RuntimeError(f"exit code {code}")


def _term_file(ctx, set_name):
    return ctx.term_lists / f"c1_terms_{set_name}.txt"


def _run_terms(ctx, set_name):
    base = ["--videos", str(ctx.videos), "--manifests", str(ctx.m), "--local", str(ctx.local)]
    _quiet(mct.main, base + ["candidates", "--set", set_name])
    _quiet(mct.main, base + ["build", "--set", set_name, "--terms", str(_term_file(ctx, set_name)),
                             "--test-terms", str(_term_file(ctx, "test"))])


def _needs_terms(set_name):
    def needs(ctx):
        missing = [f"c1_terms_{s}.txt" for s in (("test",) if set_name == "test" else ("test", "dev"))
                   if not _term_file(ctx, s).exists()]
        return f"needs {', '.join(missing)} in --term-lists" if missing else None
    return needs


def _week6_stats_files(ctx):
    files = []
    for p in ctx.stats_week6:
        files += sorted(p.glob("chunk*_clip_stats.csv")) if p.is_dir() else [p]
    return files


def steps():
    return [
        Step("make_manifests", [f"{n}.csv" for n in ("train", "val", "test", "strict", "eval300", "train_500", "train_1k", "train_2k", "train_3k")],
             lambda c: _quiet(mm.main, ["--videos", str(c.videos), "--out", str(c.m)]), videos_only=True),
        Step("make_edge_flags", ["edge_text_flags.csv", "edge_candidates_test.csv"],
             lambda c: _quiet(mef.main, ["--videos", str(c.videos), "--manifests", str(c.m), "--out", str(c.m / "edge_text_flags.csv")]),
             videos_only=True),
        Step("make_strict_stats", ["strict_stats_by_signer.csv", "strict_stats_by_article.csv", "strict_stats_by_signer_article.csv"],
             lambda c: _quiet(mss.main, ["--strict", str(c.m / "strict.csv"), "--candidates", str(c.m / "edge_candidates_test.csv"),
                                         "--videos", str(c.videos), "--out-dir", str(c.m)]), videos_only=True),
        Step("find_duplicate_sentences", ["duplicate_sentences.csv"],
             lambda c: _quiet(fd.main, ["--videos", str(c.videos), "--manifests", str(c.m), "--out", str(c.m / "duplicate_sentences.csv")]),
             videos_only=True),
        Step("make_week6_pose_clips", ["week6_pose_clips.csv"],
             lambda c: _quiet(mwk.main, ["--manifests", str(c.m)]), videos_only=True),
        Step("make_stress_set", ["stress_eval.csv"],
             lambda c: _quiet(mst.main, ["--manifest", str(c.m / "eval300.csv"), "--manifest-only",
                                         "--manifest-out", str(c.m / "stress_eval.csv")]), videos_only=True),
        Step("make_c1_terms (test)", ["c1_terms_test.csv", "c1_term_stats_test.csv"],
             lambda c: _run_terms(c, "test"), needs=_needs_terms("test")),
        Step("make_c1_terms (dev)", ["c1_terms_dev.csv", "c1_term_stats_dev.csv"],
             lambda c: _run_terms(c, "dev"), needs=_needs_terms("dev")),
        Step("make_pose_flags (eval300)", ["edge_eval300_pose_flags.csv"],
             lambda c: _quiet(mpf.main, [str(c.stats_eval), "--manifest", str(c.m / "eval300.csv"),
                                         "--out", str(c.m / "edge_eval300_pose_flags.csv")]),
             needs=lambda c: None if c.stats_eval and c.stats_eval.exists() else "needs --stats <local/clip_stats.csv>"),
        Step("make_pose_flags (week6)", ["edge_week6_pose_flags.csv"],
             lambda c: _quiet(mpf.main, [*map(str, _week6_stats_files(c)), "--manifest", str(c.m / "week6_pose_clips.csv"),
                                         "--out", str(c.m / "edge_week6_pose_flags.csv")]),
             needs=lambda c: None if _week6_stats_files(c) else "needs --stats <local/week6_stats folder>"),
        Step("make_c1_subset", ["c1_isolated_subset.csv"],
             lambda c: _quiet(mcs.main, ["--wlasl-root", str(c.wlasl_root), "--out", str(c.m / "c1_isolated_subset.csv")]),
             needs=lambda c: ("needs --wlasl-root <WLASL folder>" if not c.wlasl_root
                              else None if c.wlasl_root.is_dir() else "--wlasl-root is not a folder on this machine")),
    ]


def run(ctx, sums, step_list=None):
    """{file name: (status, detail)} for every file in `sums` (name -> hash)."""
    ctx.m.mkdir(parents=True, exist_ok=True)
    ctx.local.mkdir(parents=True, exist_ok=True)
    result = {}
    for step in (step_list if step_list is not None else steps()):
        reason = step.needs(ctx)
        if reason and not step.videos_only:
            for f in step.files:
                result[f] = (SKIPPED, reason)
            continue
        try:
            step.run(ctx)
        except (SystemExit, Exception) as e:       # a sub-script stopping on bad input is a failure, not a crash
            msg = (str(e) if not isinstance(e, SystemExit) else str(e.code or "stopped"))[:100]
            for f in step.files:
                result[f] = (FAILED, f"{step.name}: {type(e).__name__}: {msg}")
            continue
        for f in step.files:
            p = ctx.m / f
            if not p.exists():
                result[f] = (FAILED, f"{step.name} did not write it")
            elif f not in sums:
                result[f] = (MISMATCH, "not listed in SHA256SUMS")
            else:
                result[f] = (OK, "") if fz.file_hash(p) == sums[f] else (MISMATCH, "hash differs from SHA256SUMS")
    for f in sums:
        result.setdefault(f, (SKIPPED, "no rebuild step for this file"))
    return result


def exit_code(result):
    return 1 if any(s in (MISMATCH, FAILED) for s, _ in result.values()) else 0


def report(result):
    for f in sorted(result):
        s, d = result[f]
        print(f"{s:9s} {f}" + (f"  ({d})" if d else ""))
    counts = {k: sum(1 for s, _ in result.values() if s == k) for k in (OK, MISMATCH, SKIPPED, FAILED)}
    print(f"{counts[OK]} OK, {counts[MISMATCH]} MISMATCH, {counts[SKIPPED]} SKIPPED, {counts[FAILED]} FAILED of {len(result)} files")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "local" / "videos.csv")
    ap.add_argument("--manifests", type=Path, default=ROOT / "manifests", help="read only: its SHA256SUMS is the reference")
    ap.add_argument("--wlasl-root", type=Path)
    ap.add_argument("--term-lists", type=Path, default=ROOT / "local")
    ap.add_argument("--stats", type=Path, nargs="*", default=[], help="a .csv file = eval300 stats; a folder = Week 6 stats")
    args = ap.parse_args(argv)
    sums_path = args.manifests / fz.SUMS
    if not sums_path.exists():
        sys.exit(f"{sums_path} not found - run python data/freeze_manifests.py write")
    sums = fz.read_sums(sums_path)
    stats_eval = next((p for p in args.stats if not p.is_dir()), None)
    stats_week6 = [p for p in args.stats if p.is_dir()]
    with tempfile.TemporaryDirectory(prefix="rebuild_all_") as tmp:
        ctx = Ctx(tmp, args.videos, args.wlasl_root, args.term_lists, stats_eval, stats_week6)
        result = run(ctx, sums)
    report(result)
    return exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
