"""data/rebuild_all.py: the OK / MISMATCH / SKIPPED / FAILED logic and exit codes on fake steps (no local files), the step
list against the committed SHA256SUMS, and one real run that needs local/videos.csv. Run: pytest tests/data/test_rebuild_all.py -rs"""
import hashlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import rebuild_all as ra  # noqa: E402


def h(b):
    return hashlib.sha256(b).hexdigest()


def writer(name, content):
    def run(ctx):
        (ctx.m / name).write_bytes(content)
    return run


def fake_steps():
    def boom(ctx):
        raise SystemExit("input missing")
    return [
        ra.Step("good", ["good.csv"], writer("good.csv", b"a\r\nb\r\n")),                        # CRLF: hashed LF-normalised
        ra.Step("changed", ["changed.csv"], writer("changed.csv", b"new\n")),
        ra.Step("optional", ["optional.csv"], writer("optional.csv", b"x\n"), needs=lambda c: "needs --thing"),
        ra.Step("broken", ["broken.csv"], boom, videos_only=True),
        ra.Step("extra", ["unlisted.csv"], writer("unlisted.csv", b"u\n")),
    ]


SUMS = {"good.csv": h(b"a\nb\n"), "changed.csv": h(b"old\n"), "optional.csv": h(b"x\n"), "broken.csv": h(b"z\n"),
        "orphan.csv": h(b"o\n")}


def test_statuses_and_details(tmp_path):
    res = ra.run(ra.Ctx(tmp_path, tmp_path / "videos.csv"), SUMS, fake_steps())
    assert res["good.csv"][0] == ra.OK
    assert res["changed.csv"][0] == ra.MISMATCH
    assert res["optional.csv"] == (ra.SKIPPED, "needs --thing")
    assert res["broken.csv"][0] == ra.FAILED and "SystemExit" in res["broken.csv"][1]
    assert res["unlisted.csv"][0] == ra.MISMATCH                                  # rebuilt but not in SHA256SUMS
    assert res["orphan.csv"][0] == ra.SKIPPED                                     # in SHA256SUMS, no step builds it


def test_exit_codes():
    assert ra.exit_code({"a": (ra.OK, ""), "b": (ra.SKIPPED, "needs x")}) == 0       # skipped optional inputs are not an error
    assert ra.exit_code({"a": (ra.OK, ""), "b": (ra.MISMATCH, "")}) == 1
    assert ra.exit_code({"a": (ra.OK, ""), "b": (ra.FAILED, "")}) == 1
    assert ra.exit_code({}) == 0


def test_optional_step_is_skipped_but_a_videos_only_step_is_never_skipped(tmp_path):
    steps = [ra.Step("videos", ["v.csv"], writer("v.csv", b"v\n"), needs=lambda c: "needs something", videos_only=True)]
    res = ra.run(ra.Ctx(tmp_path, tmp_path / "videos.csv"), {"v.csv": h(b"v\n")}, steps)
    assert res["v.csv"][0] == ra.OK


def test_report_prints_one_line_per_file_and_counts(tmp_path, capsys):
    res = ra.run(ra.Ctx(tmp_path, tmp_path / "videos.csv"), SUMS, fake_steps())
    counts = ra.report(res)
    out = capsys.readouterr().out
    assert "1 OK, 2 MISMATCH, 2 SKIPPED, 1 FAILED of 6 files" in out
    assert counts[ra.OK] == 1 and "SKIPPED   optional.csv  (needs --thing)" in out


def test_every_file_in_the_committed_sums_has_a_rebuild_step():
    sums = ra.fz.read_sums(ROOT / "manifests" / "SHA256SUMS")
    produced = [f for s in ra.steps() for f in s.files]
    assert len(produced) == len(set(produced))
    assert set(produced) == set(sums), f"no step: {sorted(set(sums) - set(produced))}; unlisted: {sorted(set(produced) - set(sums))}"


def test_missing_sums_file_stops(tmp_path):
    with pytest.raises(SystemExit):
        ra.main(["--manifests", str(tmp_path), "--videos", str(tmp_path / "v.csv")])


def test_videos_only_step_without_videos_fails_the_run(tmp_path, capsys):
    (tmp_path / "SHA256SUMS").write_text(f"{h(b'x')}  strict.csv\n", encoding="utf-8")
    empty = tmp_path / "terms"
    empty.mkdir()
    assert ra.main(["--manifests", str(tmp_path), "--videos", str(tmp_path / "missing.csv"), "--term-lists", str(empty)]) == 1
    assert "FAILED" in capsys.readouterr().out


VIDEOS = ROOT / "local" / "videos.csv"


@pytest.mark.skipif(not VIDEOS.exists(), reason="local/videos.csv is not present (git-ignored; CI does not have it)")
def test_real_rebuild_from_videos_csv_alone(tmp_path, capsys):
    """Only videos.csv and the repo (no term lists, no stats, no WLASL): everything that needs nothing else is OK."""
    empty = tmp_path / "no_term_lists"
    empty.mkdir()
    assert ra.main(["--term-lists", str(empty)]) == 0
    out = capsys.readouterr().out
    m = re.search(r"(\d+) OK, (\d+) MISMATCH, (\d+) SKIPPED, (\d+) FAILED", out)
    assert tuple(map(int, m.groups())) == (17, 0, 7, 0), out     # 16 files from videos.csv + stress_eval (needs only the rebuilt eval300)
    assert "sentence" not in out.replace("duplicate_sentences.csv", "").lower()      # file names only, no text
