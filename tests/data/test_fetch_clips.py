"""Atomic download-file checks for data/fetch_clips.py."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import fetch_clips as fc  # noqa: E402


def test_write_atomic_cleans_up_after_write_failure(tmp_path, monkeypatch):
    destination = tmp_path / "clip.mp4"
    original_write_bytes = Path.write_bytes

    def write_then_fail(path, data):
        original_write_bytes(path, data)
        raise OSError("synthetic write failure")

    monkeypatch.setattr(Path, "write_bytes", write_then_fail)
    with pytest.raises(OSError, match="synthetic write failure"):
        fc.write_atomic(destination, b"synthetic")

    assert not destination.exists()
    assert list(tmp_path.glob("*.part")) == []
