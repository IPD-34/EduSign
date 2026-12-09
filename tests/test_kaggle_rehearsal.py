"""Real preparation with ID manifests, fake mount files and synthetic references."""
import csv
from pathlib import Path, PurePosixPath
import re

import pytest
import yaml

from notebooks import kaggle_run as kr
from eval import reporting, run_eval

CONFIGS = ("kaggle_smoke.yaml", "kaggle_eval300_zero_shot.yaml", "kaggle_eval300.yaml",
           "kaggle_strict_zero_shot.yaml", "kaggle_strict.yaml",
           "kaggle_lora_s1_1k.yaml", "kaggle_lora_s1_3k.yaml",
           "kaggle_lora_s1_3k_warm.yaml", "kaggle_lora_s1_3k_noaug.yaml",
           "kaggle_eval300b_zero_shot.yaml", "kaggle_eval300b.yaml")
LORA_MANIFESTS = {"kaggle_lora_s1_1k.yaml": "manifests/train_1k.csv",
                  "kaggle_lora_s1_3k.yaml": "manifests/train_3k.csv"}


@pytest.fixture
def layout(tmp_path, monkeypatch):
    def build(name):
        source = kr.REPO / "experiments" / name
        raw = yaml.safe_load(source.read_text())
        values = {
            "EDUSIGN_SESSION_WORKING_ROOT": str(tmp_path / "session"),
            "EDUSIGN_SAVED_OUTPUT": str(tmp_path / "saved"),
            "EDUSIGN_POSE_PYTHON": str(tmp_path / "fake_extractor.py"),
            "EDUSIGN_SESSION_LIMIT_SECONDS": "60000",
            "EDUSIGN_SESSION_RESERVE_SECONDS": "600",
            "EDUSIGN_EVAL_ADAPTER": str(tmp_path / "adapter.pt"),
            "EDUSIGN_1K_ADAPTER": str(tmp_path / "initial_adapter.pt"),
        }
        for key in set(re.findall(r"\$\{([^}]+)\}", source.read_text())):
            assert key in values, f"fixture needs an explicit value for {key}"
            monkeypatch.setenv(key, values[key])
        cfg = kr.load_config(source)
        mount = tmp_path / "inputs"
        for key, value in cfg["kaggle_inputs"].items():
            relative = PurePosixPath(value).relative_to(PurePosixPath(raw["kaggle_input_root"]))
            target = mount.joinpath(*relative.parts)
            cfg["kaggle_inputs"][key] = str(target)
            if key == "unisign_dir":
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"FAKE")
        cfg["kaggle_input_root"] = str(mount)
        Path(cfg["extractor_python"]).write_text("# fake interpreter; never executed\n")
        if cfg["run"].get("adapter_path"):
            Path(cfg["run"]["adapter_path"]).write_bytes(b"FAKE")
        if cfg["run"].get("init_adapter"):
            Path(cfg["run"]["init_adapter"]).write_bytes(b"FAKE")
        return cfg
    return build


@pytest.fixture
def backend_factory(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MOCK")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    def create(cfg, omit=False):
        backend = kr.RealBackend(cfg)
        def fetch(command, stage):
            assert stage == "reference fetch"
            manifest = Path(command[command.index("--manifest") + 1])
            target = Path(command[command.index("--out") + 1])
            assert "--allow-session-temp" in command
            with manifest.open(newline="") as fh:
                ids = [r["clip_id"] for r in csv.DictReader(fh)]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["clip_id", "reference"])
                writer.writerows((cid, "SYNTHETIC_PLACEHOLDER") for cid in (ids[:-1] if omit else ids))
        monkeypatch.setattr(backend, "child", fetch)
        return backend
    return create


@pytest.mark.parametrize("name", CONFIGS)
def test_real_prepare_rehearsal(name, layout, backend_factory, monkeypatch, capsys, caplog):
    if name in LORA_MANIFESTS:
        expected_config = yaml.safe_load((kr.REPO / 'experiments/kaggle_smoke.yaml').read_text())
        expected_config['profile'] = Path(name).stem
        expected_config['run']['train_manifest'] = LORA_MANIFESTS[name]
        expected_config['run']['epochs'] = 5
        expected_config['extraction_gpus'] = 2
        assert yaml.safe_load((kr.REPO / 'experiments' / name).read_text()) == expected_config
    backend = backend_factory(layout(name))
    reads = []
    original = run_eval.read_references
    def read(path):
        reads.append(path)
        return original(path)
    monkeypatch.setattr(run_eval, "read_references", read)
    ids = backend.prepare()
    cfg = backend.run_cfg
    if backend.cfg["mode"] == "train":
        from train.train_lora import manifest_sets, validate_config
        validate_config(cfg)
        if name in LORA_MANIFESTS:
            assert Path(cfg['train_manifest']) == (kr.REPO / LORA_MANIFESTS[name]).resolve()
            assert cfg['epochs'] == 5
            assert backend.cfg['extraction_gpus'] == 2
        train, val = manifest_sets(cfg)
        expected = sorted({r["clip_id"] for r in train + val})
    else:
        run_eval.validate_config(cfg)
        expected = sorted(r["clip_id"] for r in reporting.read_manifest(cfg["manifest"], train_manifest=cfg["train_manifest"]))
    assert ids == expected
    assert Path(cfg["references"]).is_relative_to(backend.reference_temp)
    assert len(reads) == 2  # fetch verification followed by prepare's coverage check
    assert set(original(cfg["references"])) == set(ids)
    output = capsys.readouterr()
    assert "SYNTHETIC_PLACEHOLDER" not in output.out + output.err + caplog.text


def test_rehearsal_missing_coverage(layout, backend_factory):
    backend = backend_factory(layout(CONFIGS[0]), omit=True)
    with pytest.raises(RuntimeError, match="reference fetch incomplete"):
        backend.prepare()


def test_rehearsal_saved_reference_refused(layout, backend_factory):
    cfg = layout(CONFIGS[0])
    cfg["references_path"] = str(Path(cfg["output_root"]) / "references.csv")
    with pytest.raises(ValueError, match="reference path"):
        backend_factory(cfg).prepare()


def test_rehearsal_missing_input(layout, backend_factory):
    cfg = layout(CONFIGS[0])
    Path(cfg["kaggle_inputs"]["pose_model"]).unlink()
    with pytest.raises(FileNotFoundError, match="pose_model"):
        backend_factory(cfg)


def test_rehearsal_wires_session_predictions(layout, backend_factory):
    cfg = layout('kaggle_eval300_zero_shot.yaml')
    cfg['predictions_dir'] = str(Path(cfg['working_root']) / 'predictions')
    backend = backend_factory(cfg)
    backend.prepare()
    assert backend.run_cfg['predictions_dir'] == cfg['predictions_dir']
    assert backend.run_cfg['kaggle_inputs'] == backend.inputs
