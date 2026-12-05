"""CPU/memory mocks only: no media, pose, checkpoint, model or network writes."""
import copy
from importlib import metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.session import Session, SessionStop, atomic_json, safe_layout, saved_path
from notebooks import kaggle_run as kr
from scripts import make_budget


CFG = {"mode": "train", "profile": "fixture", "limit_seconds": 60, "reserve_seconds": 10}


def test_full_dry_flow_no_real_backend(monkeypatch, capsys):
    monkeypatch.setattr(kr, "RealBackend", lambda *a: pytest.fail("real backend forbidden"))
    report = kr.execute(CFG, dry_run=True)
    assert report["status"] == "dry_run_complete"
    assert report["n_clips"] == 2 and report["gpu_hours"] is None and report["peak_gpu_mem_mb"] is None
    assert [e["kind"] for e in report["events"]] == ["fetch", "extraction", "fetch", "extraction", "epoch"]
    assert all(e["seconds"] >= 0 for e in report["events"])


def test_dry_rerun_cache_skips_completed_clips():
    backend = kr.MockBackend(CFG)
    kr.execute(CFG, dry_run=True, backend=backend)
    second = kr.execute(CFG, dry_run=True, backend=backend)
    assert [e["kind"] for e in second["events"]] == ["cache_hit", "cache_hit", "epoch"]


def test_wall_guard_emits_clean_status():
    now = [0.0]
    class SlowMock(kr.MockBackend):
        def fetch(self, cid):
            super().fetch(cid)
            now[0] = 51.0
    backend = SlowMock(CFG)
    report = kr.execute(CFG, dry_run=True, backend=backend, clock=lambda: now[0])
    assert report["status"] == "stopped_at_reserve"
    assert ("pose", "fixture_0") not in backend.done


def test_environment_mismatch_stops_before_backend(monkeypatch):
    monkeypatch.setattr(kr, "environment_differences", lambda *a: [{"package": "torch"}])
    monkeypatch.setattr(kr, "RealBackend", lambda *a: pytest.fail("backend must not be constructed"))
    with pytest.raises(RuntimeError, match="STOP"):
        kr.execute(CFG)


def test_recursive_pin_check_reports_actual_difference(tmp_path):
    (tmp_path / "base.txt").write_text("torch==2.1.1+cu121\npeft==0.10.0\n")
    root = tmp_path / "kaggle.txt"
    root.write_text("-r base.txt\n")
    def version(name):
        if name == "torch":
            return "2.11.0+cu128"
        raise metadata.PackageNotFoundError(name)
    result = kr.environment_differences(root, version)
    assert len(result) == 2 and result[1]["installed"].startswith("UNKNOWN")


def test_output_and_input_guards(tmp_path):
    work, out, inputs = tmp_path / "work", tmp_path / "save", tmp_path / "inputs"
    cache = work / "cache"
    safe_layout(work, cache, out, inputs)
    for bad in (out, out / "poses"):
        with pytest.raises(ValueError):
            safe_layout(work, bad, out, inputs)
    with pytest.raises(ValueError):
        safe_layout(work, cache, inputs / "saved", inputs)
    for name in ("clip.pkl", "clip.mp4", "poses.npy", "pred_x.csv", "epoch_0.pt"):
        with pytest.raises(ValueError, match="allows only"):
            saved_path(out / name, out)
    assert saved_path(out / "best_adapter.pt", out).name == "best_adapter.pt"
    assert saved_path(out / "timing.json", out).name == "timing.json"


def test_cache_receipts_ignore_partial_and_corrupt_payloads(tmp_path, monkeypatch):
    # Mock payload is numeric JSON, never a pose/video fixture on disk.
    payload = tmp_path / "payload.json"
    cache = kr.Cache(tmp_path, "fixture-fingerprint")
    monkeypatch.setattr(cache, "path", lambda *a: payload)
    payload.with_name("payload.json.part").write_text("{}")
    assert not cache.complete("pose", "c0")
    atomic_json(payload, {"n": 1})
    assert not cache.complete("pose", "c0")
    cache.finish("pose", "c0")
    assert cache.complete("pose", "c0")
    atomic_json(payload, {"n": 2})
    assert not cache.complete("pose", "c0")


def test_cache_rejects_escaping_ids(tmp_path):
    cache = kr.Cache(tmp_path, "fingerprint")
    with pytest.raises(ValueError):
        cache.path("pose", "../x")


def test_budget_refuses_dry_run_missing_and_preserves_output(tmp_path):
    path = tmp_path / "timing.json"
    atomic_json(path, {"schema_version": 1, "dry_run": True})
    with pytest.raises(ValueError, match="real measurements"):
        make_budget.build_budget([path])
    with pytest.raises(FileNotFoundError):
        make_budget.build_budget([tmp_path / "missing.json"])
    output = tmp_path / "budget.md"
    with pytest.raises(ValueError):
        make_budget.main(["--timings", str(path), "--out", str(output)])
    assert not output.exists()


def test_budget_arithmetic_from_memory_only_schema_fixture(monkeypatch):
    # Pure numerical mock, never persisted or presented as measured GPU evidence.
    fixture = {"schema_version": 1, "dry_run": False, "run_id": "fixture",
               "profile": "fixture", "profile_signature": "fixture", "gpu_name": "mock",
               "gpu_count": 1, "gpu_hours": 1.0, "peak_gpu_mem_mb": 1.0,
               "events": [{"kind": "extraction", "seconds": 2.0, "complete": True},
                          {"kind": "epoch", "seconds": 10.0, "complete": True}],
               "plan": [{"name": "fixture-plan", "profile": "fixture", "extraction_clips": 5, "epochs": 2}]}
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: json.dumps(fixture))
    text = make_budget.build_budget(["memory-only.json"])
    assert f"{30 / 3600:.6f}" in text
    fixture["events"] = []
    with pytest.raises(ValueError, match="UNKNOWN"):
        make_budget.build_budget(["memory-only.json"])


def test_training_wall_stop_saves_only_mocked_state(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from train import train_lora as tr
    cfg = {"stage": 1, "train_manifest": "t", "train_guard_manifest": "t", "validation_manifest": "v",
           "eval_manifest": "e", "pose_dir": str(tmp_path), "references": "r", "unisign_dir": "u",
           "checkpoint": "c", "out_dir": str(tmp_path / "save"), "checkpoint_dir": str(tmp_path / "cache"),
           "lr_lora": 0.0001, "lr_projection": 0.0003, "epochs": 1, "batch_size": 1,
           "gradient_accumulation": 1, "label_smoothing": 0.1, "seed": 42,
           "validation_subset_size": 1, "patience": 1}
    rows = [{"clip_id": "c0", "article_id": "1"}]
    monkeypatch.setattr(tr, "manifest_sets", lambda c: (rows, rows))
    monkeypatch.setattr(tr, "read_references", lambda p: {"c0": "0"})
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: True if p.suffix == ".pkl" else original(p))
    monkeypatch.setattr(tr.runtime, "seed_all", lambda *a: None)
    monkeypatch.setattr(tr.runtime, "load_base", lambda *a: (Mock(), SimpleNamespace(collate_fn=None)))
    monkeypatch.setattr(tr.adapters, "configure_adapters", lambda *a: None)
    monkeypatch.setattr(tr.adapters, "parameter_groups", lambda *a: [])
    monkeypatch.setattr(tr.adapters, "trainable_names", lambda *a: [])
    monkeypatch.setattr(tr.adapters, "adapter_state", lambda *a: {"mocked": True})
    monkeypatch.setattr(tr.torch.optim, "AdamW", lambda *a: Mock(state_dict=lambda: {}))
    monkeypatch.setattr(tr, "DataLoader", lambda *a, **k: [])
    saved = {}
    monkeypatch.setattr(tr, "atomic_state", lambda p, state: saved.update(path=p, state=state))
    monkeypatch.setattr(tr, "atomic_json", lambda *a: None)
    monkeypatch.setattr(tr, "rng_state", lambda: {})
    now = [0.0]
    session = Session(60, 10, lambda: now[0])
    def stop(*a):
        now[0] = 51.0
        session.check()
    monkeypatch.setattr(tr, "train_epoch", stop)
    with pytest.raises(SessionStop):
        tr.main(cfg, session=session)
    assert saved["path"].name == "interrupted.pt"
    assert saved["state"]["epoch_complete"] is False and saved["state"]["phase"] == "train"
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("*.pkl"))


def test_dry_cli_uses_one_real_yaml_but_no_input_mounts(capsys):
    repo = Path(__file__).resolve().parents[1]
    result = kr.main([str(repo / "experiments" / "kaggle_smoke.yaml"), "--dry-run"])
    assert result["status"] == "dry_run_complete"
    assert '"gpu_hours": null' in capsys.readouterr().out


def test_auto_resume_selects_latest_final_name_only(monkeypatch):
    old = SimpleNamespace(stat=lambda: SimpleNamespace(st_mtime_ns=1))
    newest = SimpleNamespace(stat=lambda: SimpleNamespace(st_mtime_ns=2))
    def glob(path, pattern):
        assert pattern == "*.pt"
        return [old, newest]
    monkeypatch.setattr(Path, "glob", glob)
    assert kr.latest_checkpoint("memory-only") is newest


def test_real_backend_removes_only_known_json_staging_with_mock_cuda(tmp_path, monkeypatch):
    work, cache, out, inputs = [tmp_path / p for p in ("work", "work/cache", "save", "inputs")]
    out.mkdir()
    inputs.mkdir()
    staging = out / "timing.json.part"
    staging.write_text("{}")
    fixture = inputs / "numeric.json"
    atomic_json(fixture, {"n": 1})
    fake_cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                get_device_name=lambda: "mock", reset_peak_memory_stats=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    cfg = {"working_root": work, "cache_root": cache, "output_root": out, "kaggle_input_root": inputs,
           "reference_temp_dir": cache / "references",
           "extraction_device": "cuda", "kaggle_inputs": {k: "numeric.json" for k in
                                                            ("checkpoint", "det_model", "pose_model")}}
    cfg["kaggle_inputs"]["unisign_dir"] = "."
    kr.RealBackend(cfg)  # constructor only; torch is mocked; no fetch/extract/model calls
    assert not staging.exists()


def test_finalize_only_removes_validated_metadata_cache(tmp_path):
    work, cache, out, inputs = [tmp_path / p for p in ("work", "work/cache", "save", "inputs")]
    atomic_json(cache / "metadata.json", {"n": 1})
    atomic_json(out / "timing.json", {"runs": []})
    cfg_path = tmp_path / "config.json"
    atomic_json(cfg_path, {"working_root": str(work), "cache_root": str(cache),
                           "output_root": str(out), "kaggle_input_root": str(inputs)})
    kr.main([str(cfg_path), "--finalize"])
    assert not cache.exists() and (out / "timing.json").is_file()


def test_preparation_overrides_unsafe_run_output_paths_without_models(tmp_path, monkeypatch):
    from eval import run_eval, reporting
    row = {"clip_id": "c0", "article_id": "1", "signer_id": "P0", "split": "test"}
    adapter_metadata = tmp_path / "metadata.json"
    atomic_json(adapter_metadata, {"n": 1})  # numeric file fixture, no checkpoint
    backend = object.__new__(kr.RealBackend)
    backend.cfg = {"mode": "eval", "profile": "../../untrusted-label",
                   "run": {"manifest": "m", "train_manifest": "t", "pose_dir": str(tmp_path / "saved/poses"),
                           "adapter_path": str(adapter_metadata)}}
    backend.cache_root, backend.output = tmp_path / "cache", tmp_path / "saved"
    backend.inputs = {"unisign_dir": "u", "checkpoint": "c", "references": "r"}
    monkeypatch.setattr(backend, "ensure_references", lambda ids: "r")
    monkeypatch.setattr(reporting, "read_manifest", lambda *a: [row])
    monkeypatch.setattr(run_eval, "read_references", lambda *a: {"c0": "0"})
    assert backend.prepare() == ["c0"]
    assert Path(backend.run_cfg["pose_dir"]) == backend.cache_root / "pose"
    assert Path(backend.run_cfg["checkpoint_dir"]).is_relative_to(backend.cache_root)
    assert backend.run_cfg["out_dir"] == str(backend.output)
