"""Smoke-test validation without model/data downloads or artifact writes."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"
spec = importlib.util.spec_from_file_location("check_env", SCRIPT)
check_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_env)


def test_missing_inputs_are_reported_before_model_import(tmp_path, capsys):
    result = check_env.main(["--unisign-dir", str(tmp_path / "missing-source"),
                             "--checkpoint", str(tmp_path / "missing-checkpoint"),
                             "--pose-dir", str(tmp_path / "missing-poses")])
    assert result == 1
    error = capsys.readouterr().err
    assert "Missing:" in error and "missing-checkpoint" in error and "found 0" in error


def test_clip_ids_cannot_escape_pose_directory(tmp_path):
    args = argparse.Namespace(unisign_dir=tmp_path, checkpoint=tmp_path / "absent",
                              pose_dir=tmp_path, clip_ids=["../x", "y", "z"])
    with pytest.raises(ValueError, match="stems"):
        check_env.input_files(args)


def test_real_loader_pose_shape():
    pose = {"keypoints": np.zeros((4, 1, 133, 2)), "scores": np.zeros((4, 1, 133))}
    check_env.validate_pose(pose)
    pose["scores"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        check_env.validate_pose(pose)
    with pytest.raises(ValueError, match="Expected"):
        check_env.validate_pose({"keypoints": np.zeros((4, 69, 3)), "scores": np.zeros((4, 69))})


def test_missing_package_version_is_unknown(monkeypatch):
    def missing(name):
        raise check_env.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(check_env.metadata, "version", missing)
    assert set(check_env.installed_versions().values()) == {"UNKNOWN (not installed)"}


def test_three_clip_pipeline_uses_fixed_settings(monkeypatch, tmp_path, capsys):
    from eval import run_eval
    calls = []
    monkeypatch.setattr(check_env, "input_files", lambda args: [tmp_path / f"{i}.pkl" for i in range(3)])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        use_deterministic_algorithms=lambda enabled: calls.append(enabled),
        backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True))))
    pose = {"keypoints": np.zeros((700, 1, 133, 2)), "scores": np.zeros((700, 1, 133))}
    monkeypatch.setattr(run_eval, "make_pose_loader", lambda directory: lambda cid: pose)
    def build(cfg):
        assert cfg["dtype"] == "fp32" and cfg["max_frames"] == 256 and cfg["seed"] == 42
        def translate(pose):
            assert len(pose["scores"]) == 256
            calls.append("translate")
            return "0"
        return translate, "cuda:0", {}
    monkeypatch.setattr(run_eval, "build_translate", build)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.setenv(key, "1" if key != "CUBLAS_WORKSPACE_CONFIG" else ":4096:8")
    assert check_env.main(["--unisign-dir", str(tmp_path), "--checkpoint", str(tmp_path / "absent"),
                           "--pose-dir", str(tmp_path)]) == 0
    assert calls == [True, "translate", "translate", "translate"]
    assert "device: cuda:0" in capsys.readouterr().out


def test_cpu_reports_blocker(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check_env, "input_files", lambda args: [])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.setenv(key, "1" if key != "CUBLAS_WORKSPACE_CONFIG" else ":4096:8")
    assert check_env.main(["--unisign-dir", str(tmp_path), "--checkpoint", str(tmp_path / "absent"),
                           "--pose-dir", str(tmp_path)]) == 1
    assert "CUDA is unavailable" in capsys.readouterr().err


def test_gpu_smoke_opt_in(monkeypatch):
    # Explicit local paths only; absent data/GPU skips instead of failing collection.
    names = ("EDUSIGN_UNISIGN_DIR", "EDUSIGN_CHECKPOINT", "EDUSIGN_POSE_DIR")
    if not all(os.environ.get(n) for n in names):
        pytest.skip("set EDUSIGN_UNISIGN_DIR, EDUSIGN_CHECKPOINT, EDUSIGN_POSE_DIR for GPU smoke")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU unavailable")
    paths = [Path(os.environ[n]).resolve() for n in names]
    if not all(p.exists() for p in paths) or len(list(paths[2].glob("*.pkl"))) < 3:
        pytest.skip("local model/data unavailable")
    # build_translate changes cwd; restore it and process settings after this test.
    monkeypatch.chdir(Path.cwd())
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_benchmark = torch.backends.cudnn.benchmark
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.setenv(key, os.environ.get(key, ":4096:8" if key == "CUBLAS_WORKSPACE_CONFIG" else "1"))
    try:
        assert check_env.main(["--unisign-dir", str(paths[0]), "--checkpoint", str(paths[1]),
                               "--pose-dir", str(paths[2])]) == 0
    finally:
        torch.use_deterministic_algorithms(old_deterministic)
        torch.backends.cudnn.benchmark = old_benchmark
