"""data/make_stress_set.py on a tiny synthetic video built in tmp_path. Run: pytest tests/data/test_stress_set.py"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_stress_set as ms  # noqa: E402

W, H, N, FPS = 160, 120, 60, 30


def _make_clip(path):
    """Textured frames (random noise smoothed once) so blur and brightness effects are measurable."""
    rng = np.random.RandomState(0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened()
    for _ in range(N):
        vw.write(rng.randint(60, 255, (H, W, 3)).astype(np.uint8))
    vw.release()


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


@pytest.fixture()
def setup(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    _make_clip(clips / "c1.mp4")
    manifest = tmp_path / "eval.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "article_id", "signer_id", "split"])
        w.writerow(["c1", "7", "P3", "test"])
    return tmp_path, clips, manifest


def _run(tmp_path, clips, manifest, tag="a"):
    out, mo = tmp_path / f"out_{tag}", tmp_path / f"stress_{tag}.csv"
    assert ms.main(["--manifest", str(manifest), "--clips", str(clips), "--out", str(out),
                    "--manifest-out", str(mo), "--n", "5"]) == 0
    return out, mo


def test_fps15_halves_frame_count(setup):
    out, _ = _run(*setup)
    n = len(_frames(out / "c1__fps15.mp4"))
    assert abs(n - N // 2) <= 1, n


def test_res360_gives_height_360(setup):
    out, _ = _run(*setup)
    assert _frames(out / "c1__res360.mp4")[0].shape[0] == 360


def test_dark_lowers_mean_brightness(setup):
    tmp_path, clips, manifest = setup
    out, _ = _run(tmp_path, clips, manifest)
    src = np.mean([f.mean() for f in _frames(clips / "c1.mp4")])
    assert np.mean([f.mean() for f in _frames(out / "c1__dark.mp4")]) < 0.6 * src


def test_blur_lowers_laplacian_variance(setup):
    tmp_path, clips, manifest = setup
    out, _ = _run(tmp_path, clips, manifest)
    lap = lambda p: np.mean([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for f in _frames(p)])  # noqa: E731
    assert lap(out / "c1__blur.mp4") < 0.5 * lap(clips / "c1.mp4")


def test_crop_reduces_frame_size(setup):
    out, _ = _run(*setup)
    h, w = _frames(out / "c1__crop.mp4")[0].shape[:2]
    assert (w, h) == (int(W * 0.75), int(H * 0.75))


def test_same_inputs_give_identical_manifests(setup):
    tmp_path, clips, manifest = setup
    _, m1 = _run(tmp_path, clips, manifest, "a")
    _, m2 = _run(tmp_path, clips, manifest, "b")
    assert m1.read_bytes() == m2.read_bytes()


def test_manifest_columns_exact_and_values(setup):
    _, mo = _run(*setup)
    with open(mo, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["clip_id", "source_clip_id", "degradation", "article_id", "signer_id", "split"]
    assert [r["clip_id"] for r in rows] == [f"c1__{d}" for d in ms.DEGRADATIONS]
    assert all(r["source_clip_id"] == "c1" and r["article_id"] == "7" and r["signer_id"] == "P3"
               and r["split"] == "test" for r in rows)


def test_existing_outputs_are_skipped(setup, capsys):
    tmp_path, clips, manifest = setup
    out, mo = _run(tmp_path, clips, manifest)
    target = out / "c1__blur.mp4"
    before = target.stat().st_mtime_ns, target.read_bytes()
    capsys.readouterr()
    assert ms.main(["--manifest", str(manifest), "--clips", str(clips), "--out", str(out),
                    "--manifest-out", str(mo), "--n", "5"]) == 0
    assert (target.stat().st_mtime_ns, target.read_bytes()) == before
    assert "written=0 skipped (already existed)=5" in capsys.readouterr().out


# ---------------------------------------------------------------- --manifest-only
def test_manifest_only_matches_the_full_run_and_touches_no_video(setup, monkeypatch):
    tmp_path, clips, manifest = setup
    _, full = _run(tmp_path, clips, manifest, "full")
    monkeypatch.setattr(ms, "_read_frames", lambda *a, **k: pytest.fail("a video was read"))
    monkeypatch.setattr(ms, "write_video", lambda *a, **k: pytest.fail("a video was written"))
    only = tmp_path / "only.csv"
    # no --clips and no --out: nothing but the manifest is needed
    assert ms.main(["--manifest", str(manifest), "--manifest-only", "--manifest-out", str(only), "--n", "5"]) == 0
    assert only.read_bytes() == full.read_bytes()
    assert not (tmp_path / "out_only").exists()


def test_clips_and_out_are_still_required_without_manifest_only(setup):
    _, _, manifest = setup
    with pytest.raises(SystemExit):
        ms.main(["--manifest", str(manifest)])


def test_real_manifest_only_rebuild_matches_the_committed_stress_manifest(tmp_path):
    real = ROOT / "manifests" / "stress_eval.csv"
    if not (ROOT / "manifests" / "eval300.csv").exists() or not real.exists():
        pytest.skip("manifests/eval300.csv or manifests/stress_eval.csv not present")
    out = tmp_path / "stress_eval.csv"
    assert ms.main(["--manifest-only", "--manifest-out", str(out)]) == 0
    assert out.read_bytes().replace(b"\r\n", b"\n") == real.read_bytes().replace(b"\r\n", b"\n")
