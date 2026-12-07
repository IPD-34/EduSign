"""Rebuild the manifests from the real local/videos.csv into a temp folder and compare them with the committed ones.
Skipped without local/videos.csv (git-ignored, so CI does not have it). Run: pytest tests/data/test_rebuild.py -rs"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_manifests as mm  # noqa: E402

VIDEOS = ROOT / "local" / "videos.csv"


def lf(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.skipif(not VIDEOS.exists(), reason="local/videos.csv is not present (git-ignored; CI does not have it)")
def test_rebuild_is_byte_identical_to_the_committed_manifests(tmp_path):
    out = tmp_path / "rebuilt"
    mm.main(["--videos", str(VIDEOS), "--out", str(out)])
    written = sorted(p.name for p in out.iterdir())
    assert written == sorted(["train.csv", "val.csv", "test.csv", "strict.csv", "eval300.csv",
                              "train_500.csv", "train_1k.csv", "train_2k.csv", "train_3k.csv"])
    changed = [n for n in written if not (ROOT / "manifests" / n).exists() or lf(out / n) != lf(ROOT / "manifests" / n)]
    assert not changed, f"rebuilt files differ from manifests/: {changed}"
