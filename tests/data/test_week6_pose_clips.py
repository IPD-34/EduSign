"""data/make_week6_pose_clips.py: rebuild matches the committed manifest, and the rules on a tiny fixture.
Run: pytest tests/data/test_week6_pose_clips.py"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_week6_pose_clips as wk  # noqa: E402

MAN = ROOT / "manifests"


def lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def test_rebuild_is_byte_identical_to_the_committed_manifest(tmp_path):
    if not (MAN / "week6_pose_clips.csv").exists():
        pytest.skip("manifests/week6_pose_clips.csv not present")
    out = tmp_path / "week6_pose_clips.csv"
    assert wk.main(["--manifests", str(MAN), "--out", str(out)]) == 0
    assert lf(out) == lf(MAN / "week6_pose_clips.csv")


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_strict_wins_on_overlap_edge_is_unique_and_rows_are_sorted(tmp_path):
    _write(tmp_path / "strict.csv", ["clip_id", "article_id", "signer_id", "split"], [["c", "1", "P1", "strict"], ["a", "1", "P1", "strict"]])
    _write(tmp_path / "edge_candidates_test.csv", ["clip_id", "article_id", "signer_id", "split", "flag"],
           [["b", "2", "P2", "test", "has_digit"], ["b", "2", "P2", "test", "long_sentence"], ["a", "1", "P1", "test", "has_digit"]])
    out = tmp_path / "out" / "w.csv"
    assert wk.main(["--manifests", str(tmp_path), "--out", str(out)]) == 0
    with open(out, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == ["clip_id", "group"]
        assert [(r["clip_id"], r["group"]) for r in rd] == [("a", "strict"), ("b", "edge"), ("c", "strict")]


def test_default_output_location_is_inside_the_manifests_folder(tmp_path):
    _write(tmp_path / "strict.csv", ["clip_id"], [["a"]])
    _write(tmp_path / "edge_candidates_test.csv", ["clip_id"], [["b"]])
    assert wk.main(["--manifests", str(tmp_path)]) == 0
    assert (tmp_path / "week6_pose_clips.csv").exists()
