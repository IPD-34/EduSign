"""data/count_capped_poses.py on tiny synthetic pose files. Run: pytest tests/data/test_count_capped.py"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import count_capped_poses as cc  # noqa: E402


def _pose(path, n_kept, n_orig):
    d = {"keypoints": [np.zeros((1, 133, 2), np.float32)] * n_kept, "scores": [np.zeros((1, 133), np.float32)] * n_kept,
         "n_frames": n_orig}
    with open(path, "wb") as f:
        pickle.dump(d, f)


def _manifest(path, rows, group=False):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "group"] if group else ["clip_id"])
        w.writerows(rows)


@pytest.fixture()
def world(tmp_path):
    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    p1.mkdir()
    p2.mkdir()
    _pose(p1 / "a.pkl", 256, 600)      # capped
    _pose(p1 / "b.pkl", 100, 100)      # not capped
    _pose(p2 / "c.pkl", 256, 300)      # capped, found in the second folder
    _pose(p2 / "d.pkl", 256, 256)      # exactly 256 originally: counted, but noted
    _manifest(tmp_path / "m.csv", [["a"], ["b"], ["c"], ["d"], ["missing"]])
    _manifest(tmp_path / "g.csv", [["a", "strict"], ["b", "edge"], ["c", "strict"]], group=True)
    return tmp_path, [p1, p2]


def test_counts_capped_found_and_not_found(world):
    tmp, dirs = world
    assert cc.count_set(cc.manifest_ids(tmp / "m.csv"), dirs) == (5, 4, 3, 1)


def test_group_filter(world):
    tmp, dirs = world
    assert cc.count_set(cc.manifest_ids(tmp / "g.csv", "strict"), dirs) == (2, 2, 2, 0)
    assert cc.count_set(cc.manifest_ids(tmp / "g.csv", "edge"), dirs) == (1, 1, 0, 0)


def test_table_skips_sets_without_poses_and_missing_manifests(world, capsys):
    tmp, dirs = world
    _manifest(tmp / "none.csv", [["zzz"]])
    args = ["--poses", str(dirs[0]), "--poses", str(dirs[1]),
            "--set", f"main|{tmp / 'm.csv'}", "--set", f"empty|{tmp / 'none.csv'}", "--set", f"gone|{tmp / 'nope.csv'}"]
    assert cc.main(args) == 0
    out = capsys.readouterr().out
    assert "main" in out and "75.0%" in out                       # 3 of 4 found poses are capped
    assert "no poses on this machine" in out and "manifest not found" in out
    assert "only 4 of 5 manifest poses" in out and "256 frames but an original length" in out


def test_reads_only(world):
    tmp, dirs = world
    before = sorted(p.name for d in dirs for p in d.iterdir())
    cc.main(["--poses", str(dirs[0]), "--set", f"main|{tmp / 'm.csv'}"])
    assert before == sorted(p.name for d in dirs for p in d.iterdir())


def test_pose_without_n_frames_is_still_counted(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    with open(d / "x.pkl", "wb") as f:
        pickle.dump({"keypoints": [np.zeros((1, 133, 2), np.float32)] * 256, "scores": []}, f)
    assert cc.count_set(["x"], [d]) == (1, 1, 1, 0)
