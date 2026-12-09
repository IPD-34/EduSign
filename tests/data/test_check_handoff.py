"""data/check_handoff.py on a tiny made-up fixture. Run: pytest tests/data/test_check_handoff.py"""
import csv
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import check_handoff as ch  # noqa: E402

SECRET = "zebra quokka"


def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def world(tmp_path, refs_layout="ref"):
    man = tmp_path / "manifests"
    man.mkdir()
    wcsv(man / "eval300.csv", ["clip_id", "article_id", "signer_id", "split"], [["a", "1", "P1", "test"], ["b", "1", "P1", "test"]])
    wcsv(man / "strict.csv", ["clip_id", "article_id", "signer_id", "split"], [["c", "2", "P2", "strict"]])
    wcsv(man / "stress_eval.csv", ["clip_id", "source_clip_id", "degradation", "article_id", "signer_id", "split"],
         [["a__fps15", "a", "fps15", "1", "P1", "test"], ["b__dark", "b", "dark", "1", "P1", "test"]])
    p1, p2 = tmp_path / "poses1", tmp_path / "poses2"
    p1.mkdir()
    p2.mkdir()
    for d, names in ((p1, ["a", "c", "a__fps15", "zz_extra"]), (p2, ["b", "b__dark"])):
        for n in names:
            (d / f"{n}.pkl").write_bytes(b"not a pickle")          # never opened
    refs = tmp_path / "refs.csv"
    rows = [["a", SECRET], ["b", SECRET], ["c", SECRET]]
    if refs_layout == "ref":
        wcsv(refs, ["clip_id", "reference"], rows)
    else:
        wcsv(refs, ["video filename", "sentence text"], [[f"{c}.mp4", t] for c, t in rows])
    return man, [p1, p2], refs


def run(man, poses, refs, *extra, sets=("eval300", "strict", "stress_eval")):
    argv = ["--manifests", str(man), "--poses", *map(str, poses), "--references", str(refs), "--sets", *sets, *extra]
    return ch.main(argv)


def line(out, name):
    return next(re.split(r"\s+", ln.strip()) for ln in out.splitlines() if ln.startswith(name + " "))


def test_all_found_exit_0_and_counts(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    assert run(man, poses, refs) == 0
    out = capsys.readouterr().out
    assert line(out, "eval300")[1:] == ["2", "2", "0", "2", "0"]
    assert line(out, "stress_eval")[1:] == ["2", "2", "0", "2", "0"]
    assert "all found" in out


def test_two_pose_folders_are_both_searched(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    assert run(man, poses[:1], refs) == 1                    # b is only in the second folder
    assert line(capsys.readouterr().out, "eval300")[1:] == ["2", "1", "1", "2", "0"]


def test_missing_pose_exit_1(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    (poses[0] / "c.pkl").unlink()
    assert run(man, poses, refs) == 1
    out = capsys.readouterr().out
    assert line(out, "strict")[1:] == ["1", "0", "1", "1", "0"] and "MISSING" in out


def test_missing_reference_exit_1(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    wcsv(refs, ["clip_id", "reference"], [["a", SECRET], ["c", SECRET]])
    assert run(man, poses, refs) == 1
    assert line(capsys.readouterr().out, "eval300")[1:] == ["2", "2", "0", "1", "1"]


def test_empty_reference_does_not_count(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    wcsv(refs, ["clip_id", "reference"], [["a", SECRET], ["b", "   "], ["c", SECRET]])
    assert run(man, poses, refs) == 1
    assert line(capsys.readouterr().out, "eval300")[1:] == ["2", "2", "0", "1", "1"]


def test_both_reference_layouts(tmp_path, capsys):
    for layout in ("ref", "video"):
        sub = tmp_path / layout
        sub.mkdir()
        man, poses, refs = world(sub, layout)
        assert run(man, poses, refs) == 0
        assert line(capsys.readouterr().out, "eval300")[1:] == ["2", "2", "0", "2", "0"]


def test_stress_references_come_from_source_clip_id(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    wcsv(refs, ["clip_id", "reference"], [["a__fps15", SECRET], ["b__dark", SECRET]])     # degraded ids have no reference
    assert run(man, poses, refs, sets=("stress_eval",)) == 1
    assert line(capsys.readouterr().out, "stress_eval")[1:] == ["2", "2", "0", "0", "2"]
    wcsv(refs, ["clip_id", "reference"], [["a", SECRET], ["b", SECRET]])
    assert run(man, poses, refs, sets=("stress_eval",)) == 0


def test_no_text_in_output_and_nothing_written(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    run(man, poses, refs, "--count-extra")
    out = capsys.readouterr()
    assert not any(w in (out.out + out.err).lower() for w in SECRET.split())
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_count_extra_is_off_by_default_and_counts_unlisted_pkl(tmp_path, capsys):
    man, poses, refs = world(tmp_path)
    run(man, poses, refs)
    assert "not in any listed set" not in capsys.readouterr().out
    run(man, poses, refs, "--count-extra")
    assert "pose files not in any listed set: 1" in capsys.readouterr().out          # zz_extra


def test_pose_folders_are_not_listed_without_count_extra(tmp_path, monkeypatch):
    man, poses, refs = world(tmp_path)

    def boom(*a, **k):
        raise AssertionError("listed a folder")
    monkeypatch.setattr(ch.os, "listdir", boom)
    assert run(man, poses, refs) == 0


def test_default_sets_match_the_committed_manifests():
    for name in ch.DEFAULT_SETS:
        assert (ROOT / "manifests" / f"{name}.csv").exists(), name
