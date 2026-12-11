import csv
from pathlib import Path

import numpy as np
import pytest

from build_index import DATA, build_index


@pytest.fixture(scope="module")
def rows():
    with (DATA / "sign_index.csv").open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def test_t1_1_unique_glosses(rows):
    glosses = [row["gloss"] for row in rows]
    assert len(glosses) == len(set(glosses))


def test_t1_2_paths_and_shapes(rows):
    for row in rows:
        assert Path(row["clip_path"]).is_file(), row["gloss"]
        pose = Path(row["landmark_path"])
        assert pose.is_file(), row["gloss"]
        array = np.load(pose, mmap_mode="r", allow_pickle=False)
        assert array.shape == (int(row["n_frames"]), 543, 2), row["gloss"]


def test_t1_3_visibility(rows):
    low = [(row["gloss"], float(row["hand_visibility"])) for row in rows if float(row["hand_visibility"]) < 0.5]
    assert not low, f"{len(low)} low-visibility signs: {low}"


def test_t1_4_deterministic(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    build_index(first)
    build_index(second)
    for name in ("sign_index.csv", "sign_index_meta.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
