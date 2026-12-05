"""CPU fake-interpreter/memory tests; never write poses/checkpoints/sentence data."""
import ast
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core import extraction_process as ep
from core.session import atomic_json
from notebooks import kaggle_run as kr
from eval import reporting, run_eval


@pytest.fixture
def fake_interpreter(tmp_path):
    root = tmp_path / "env"
    site = root / "lib" / "python3.10" / "site-packages"
    for name in ("cudnn", "cublas"):
        (site / "nvidia" / name / "lib").mkdir(parents=True)
    script = tmp_path / "fake_interpreter.py"
    script.write_text('''import json,os,sys,time
from pathlib import Path
if sys.argv[1] == '-c':
    print(json.dumps([os.environ['FAKE_SITE']]))
    raise SystemExit(0)
args=sys.argv[2:]
mode=os.environ['FAKE_MODE']
if mode == 'nonzero': raise SystemExit(7)
if mode == 'cpu':
    print('pose is not running on CUDA',file=sys.stderr)
    raise SystemExit(9)
provider='CPUExecutionProvider' if mode == 'cpu_attestation' else 'CUDAExecutionProvider'
start=time.monotonic()
report={'providers':{'pose':[provider],'detector':[provider]},'stopped':False,
        'clips':[] if mode == 'partial' else [{'clip_id':'c0','seconds':time.monotonic()-start}]}
Path(args[args.index('--timing-json')+1]).write_text(json.dumps(report))
''')
    interpreter = root / "bin" / "python"
    def runner(mode):
        def run(command, **kwargs):
            env = dict(kwargs.pop("env", os.environ))
            env.update(FAKE_SITE=str(site), FAKE_MODE=mode)
            return subprocess.run([sys.executable, "-B", str(script), *command[1:]], env=env, **kwargs)
        return run
    return interpreter, site, runner


def test_ld_library_path_from_fake_tree(fake_interpreter, tmp_path):
    interpreter, site, runner = fake_interpreter
    old = str(tmp_path / "previous-libs")
    env = ep.subprocess_environment(interpreter, runner("success"), {"LD_LIBRARY_PATH": old})
    expected = sorted(str(p) for p in site.glob("nvidia/*/lib"))
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(expected + [old])


@pytest.mark.parametrize("mode,error", [("success", None), ("nonzero", "exit 7"),
    ("partial", "partial extraction"), ("cpu", "CPU-only"), ("cpu_attestation", "CPU-only"),
    ("missing_file", "final pose file missing")])
def test_fake_extraction_subprocess(fake_interpreter, tmp_path, mode, error):
    interpreter, _, runner = fake_interpreter
    manifest = tmp_path / "ids.csv"
    manifest.write_text("clip_id\nc0\n")  # ID-only metadata, never prediction CSV
    kwargs = dict(runner=runner(mode), exists=lambda path: mode != "missing_file")
    def call():
        return ep.extract(interpreter, tmp_path, manifest, tmp_path / "clips", tmp_path / "poses",
                          "det-model-config-value", "pose-model-config-value", tmp_path / "timing.json", 30, **kwargs)
    if error:
        with pytest.raises(RuntimeError, match=error):
            call()
    else:
        report = call()
        assert report["providers"]["pose"][0] == "CUDAExecutionProvider"
        assert len(report["clips"]) == 1
    assert not list(tmp_path.rglob("*.pkl")) and not list(tmp_path.rglob("*.mp4"))


def test_verified_pin_fixture_and_real_mismatch():
    versions = dict(torch="2.11.0+cu128", transformers="4.40.0", tokenizers="0.19.1", peft="0.10.0",
                    numpy="1.26.4", sacrebleu="2.6.0", **{"rouge-score":"0.1.2", "pyyaml":"6.0.3",
                    "pytest":"8.2.2", "accelerate":"1.16.0", "huggingface-hub":"0.36.2"})
    path = kr.REPO / "requirements-kaggle.txt"
    assert kr.environment_differences(path, lambda name: versions[name]) == []
    versions["accelerate"] = "1.15.0"
    assert kr.environment_differences(path, lambda name: versions[name]) == [
        {"package":"accelerate", "expected":"==1.16.0", "installed":"1.15.0"}]


def test_training_import_guard_blocks_extraction_libraries():
    from core.training_imports import TrainingOnlyFinder
    finder = TrainingOnlyFinder()
    for name in ("cv2", "rtmlib", "onnxruntime", "onnxruntime.capi"):
        with pytest.raises(ImportError, match="extraction-only"):
            finder.find_spec(name)
    assert finder.find_spec("numpy") is None
    tree = ast.parse((kr.REPO / "notebooks" / "kaggle_run.py").read_text())
    imported = {a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not imported & {"cv2", "rtmlib", "onnxruntime", "extract_rtmw"}


def reference_backend(tmp_path):
    backend = object.__new__(kr.RealBackend)
    backend.cache_root = (tmp_path / "cache").resolve()
    backend.reference_temp = backend.cache_root / "references"
    backend.output = tmp_path / "save"
    backend.cfg = {"kaggle_input_root": str(tmp_path / "inputs"), "extractor_python": "fake-interpreter"}
    return backend


@pytest.mark.parametrize("where", ["save", "inputs"])
def test_reference_path_in_saved_output_or_inputs_refused(tmp_path, where):
    backend = reference_backend(tmp_path)
    backend.cfg["references_path"] = str(tmp_path / where / "references.csv")
    with pytest.raises(ValueError, match="reference path"):
        backend.ensure_references(["c0"])


def test_reference_fetch_is_session_confined_and_never_logged(tmp_path, monkeypatch, capsys):
    backend = reference_backend(tmp_path)
    token = "PRIVATE_SYNTHETIC_TOKEN_MEMORY_ONLY"
    def child(command, stage):
        assert "--allow-session-temp" in command and "--session-temp-dir" in command
        target = Path(command[command.index('--out') + 1])
        target.parent.mkdir(parents=True)
        target.write_text("clip_id,reference\n")  # header only, no sentence stored
    monkeypatch.setattr(backend, "child", child)
    monkeypatch.setattr(run_eval, "read_references", lambda p: {"c0": token})
    path = backend.ensure_references(["c0"])
    assert Path(path).is_relative_to(backend.cache_root)
    assert token not in capsys.readouterr().out


def test_reference_helper_explicit_mode_bypasses_git_without_writing_sentences(tmp_path, monkeypatch, capsys):
    pytest.importorskip("remotezip")
    from data import fetch_references as refs
    temp, saved, inputs = tmp_path / "cache" / "references", tmp_path / "saved", tmp_path / "inputs"
    out = temp / "references.csv"
    assert refs.validate_session_output(out, temp, saved, [inputs]) == out.resolve()
    with pytest.raises(ValueError):
        refs.validate_session_output(saved / "references.csv", saved, saved, [inputs])
    monkeypatch.setattr(refs, "is_gitignored", lambda p: pytest.fail("no .git check in explicit session mode"))
    monkeypatch.setattr(refs, "read_manifest_ids", lambda p: ["c0"])
    class Source:
        def __enter__(self): return io.BytesIO()
        def __exit__(self, *a): pass
    monkeypatch.setattr(refs, "open_videos_csv", lambda u: Source())
    token = "PRIVATE_TOKEN_MEMORY_ONLY"
    monkeypatch.setattr(refs, "select_references", lambda *a: ({"c0":token}, 0))
    class Sink(io.StringIO):
        def close(self): pass
    sink = Sink()
    monkeypatch.setattr(refs, "open", lambda *a, **k: sink, raising=False)
    monkeypatch.setattr(Path, "replace", lambda *a: None)
    assert refs.main(["--manifest", "ID-only-fixture", "--out", str(out), "--allow-session-temp",
                      "--session-temp-dir", str(temp), "--saved-output-dir", str(saved), "--input-root", str(inputs)]) == 0
    captured = capsys.readouterr()
    assert token not in captured.out + captured.err
    assert not out.exists()


def test_finalize_removes_reference_file(tmp_path):
    cache = tmp_path / "work" / "cache"
    ref = cache / "references" / "references.csv"
    ref.parent.mkdir(parents=True)
    ref.write_text("clip_id,reference\n")  # header only
    cfg = tmp_path / "config.json"
    atomic_json(cfg, {"working_root":str(tmp_path / 'work'), "cache_root":str(cache),
                      "output_root":str(tmp_path / 'save'), "kaggle_input_root":str(tmp_path / 'inputs'),
                      "reference_temp_dir":str(ref.parent)})
    kr.main([str(cfg), "--finalize"])
    assert not ref.exists()


def test_zero_shot_config_and_strict_counts_warning():
    cfg = kr.load_config(kr.REPO / "experiments/kaggle_eval300_zero_shot.yaml", expand=False)
    assert cfg["run"]["adapter_path"] is None and cfg["run"]["manifest"] == "manifests/eval300.csv"
    strict = kr.load_config(kr.REPO / "experiments/kaggle_strict_zero_shot.yaml", expand=False)
    assert strict["run"]["small_group_n"] == 30
    rows = reporting.read_manifest(kr.REPO / "manifests/strict.csv", train_manifest=kr.REPO / "manifests/train.csv")
    assert len(rows) == 468
    assert sum(r["signer_id"] == "P1" for r in rows) == 25
    # Synthetic tokens in memory, not actual evaluation/reference data.
    fixture = [{"signer_id":"P1", "article_id":"x"} for _ in range(25)]
    table = reporting.breakdowns(fixture, ["a"]*25, ["a"]*25, small_group_n=30)
    assert table["signer_id"][0]["n_clips"] == 25 and table["signer_id"][0]["warning"]


def test_prepare_and_run_base_without_adapter(tmp_path, monkeypatch):
    backend = object.__new__(kr.RealBackend)
    backend.cfg = {"mode":"eval", "profile":"zero-shot", "run":{"adapter_path":None,
                    "manifest":"m", "train_manifest":"t"}}
    backend.cache_root, backend.output = tmp_path / "cache", tmp_path / "save"
    backend.inputs = {"unisign_dir":"u", "checkpoint":"c"}
    monkeypatch.setattr(backend, "ensure_references", lambda ids: "reference-temp-config-value")
    monkeypatch.setattr(reporting, "read_manifest", lambda *a: [{"clip_id":"c0", "article_id":"1", "signer_id":"P0", "split":"test"}])
    monkeypatch.setattr(run_eval, "read_references", lambda p: {"c0":"0"})
    assert backend.prepare() == ["c0"] and backend.run_cfg["adapter_path"] is None
    calls = []
    monkeypatch.setattr(run_eval, "main", lambda cfg, **kwargs: calls.append((cfg,kwargs)))
    backend.run(None)
    assert calls[0][0]["adapter_path"] is None and calls[0][1]["json_only"] is True
