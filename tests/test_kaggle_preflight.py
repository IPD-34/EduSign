"""Fake mount metadata and mocked subprocess reports; never execute a probe."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import kaggle_preflight as pf


@pytest.fixture
def preflight_fixture(tmp_path, monkeypatch):
    expected = yaml.safe_load((pf.REPO / 'experiments/kaggle_expected.yaml').read_text())
    repo = tmp_path / 'repo'
    (repo / 'experiments').mkdir(parents=True)
    (repo / 'experiments/kaggle_expected.yaml').write_text(yaml.safe_dump(expected))
    monkeypatch.setattr(pf, 'REPO', repo)
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    files = {key: inputs / key for key in ('checkpoint', 'det_model', 'pose_model')}
    files['mt5'] = inputs / 'uni/pretrained_weight/mt5-base/pytorch_model.bin'
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'FAKE')
    pose = tmp_path / 'env_pose/bin/python'
    pose.parent.mkdir(parents=True)
    pose.write_text('# fake interpreter\n')
    site = tmp_path / 'env_pose/lib/python3.10/site-packages'
    (site / 'nvidia/cudnn/lib').mkdir(parents=True)
    cfg = dict(working_root=str(tmp_path / 'work'), output_root=str(tmp_path / 'save'),
               kaggle_input_root=str(inputs), limit_seconds='${TEST_LIMIT}', reserve_seconds=30,
               kaggle_inputs={k:str(v) for k,v in files.items() if k != 'mt5'})
    cfg['kaggle_inputs']['unisign_dir'] = str(inputs / 'uni')
    source = tmp_path / 'config.yaml'
    source.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv('TEST_LIMIT', '600')
    monkeypatch.setenv('EDUSIGN_TRAIN_VENV', str(tmp_path / 'train'))
    monkeypatch.setenv('EDUSIGN_POSE_PYTHON', str(pose))
    original = Path.stat
    sizes = {p:expected['sizes'][k] for k,p in files.items()}
    def stat(path, **kwargs):
        info = original(path, **kwargs)
        return SimpleNamespace(st_size=sizes[path], st_mode=info.st_mode) if path in sizes else info
    monkeypatch.setattr(Path, 'stat', stat)
    training = dict(python=expected['training_python'], versions=dict(expected['training']), cuda_available=True,
                    imports={name:'PASS' for name in ('eval.reporting','eval.run_eval','core.runtime','core.adapters',
                             'core.infer','train.train_lora','notebooks.kaggle_run','run_batch_unisign')},
                    tokenizer_length=expected['tokenizer_size'], guard_returns_none=True,
                    prepare={'status':'PASS','n_clips':2})
    extraction = dict(python=expected['extraction_python'], versions=expected['extraction'], gpu_count=1,
                      providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    calls = []
    def runner(command, **kwargs):
        calls.append((command, kwargs))
        if command[1:2] == ['-c']:
            value = [str(site)]
        elif command[-1] == pf.TRAIN_PROBE:
            assert command[1] == '-B'
            value = training
        else:
            assert command[-1] == pf.EXTRACTION_PROBE and command[1] == '-B'
            assert str(site / 'nvidia/cudnn/lib') in kwargs['env']['LD_LIBRARY_PATH']
            value = extraction
        return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr='')
    disk = lambda path: SimpleNamespace(free=12345)
    return source, runner, disk, training, extraction, sizes, files, calls


def test_all_preflight_checks_pass_with_mocked_probes(preflight_fixture, capsys):
    source, runner, disk, _, _, _, _, calls = preflight_fixture
    checks = pf.run(source, runner=runner, disk_usage=disk)
    assert checks and all(passed for _,passed,_ in checks)
    assert len(calls) == 3
    out = capsys.readouterr().out
    assert 'free_bytes=12345' in out and 'limit_seconds=600 reserve_seconds=30' in out
    assert 'SYNTHETIC_PLACEHOLDER' not in out


@pytest.mark.parametrize('fault', ['version', 'cuda', 'import', 'tokenizer', 'guard', 'prepare', 'cpu', 'size', 'missing'])
def test_preflight_fails_loudly(preflight_fixture, fault):
    source, runner, disk, train, extraction, sizes, files, _ = preflight_fixture
    if fault == 'version': train['versions']['numpy'] = 'WRONG'
    elif fault == 'cuda': train['cuda_available'] = False
    elif fault == 'import': train['imports']['core.runtime'] = 'ImportError'
    elif fault == 'tokenizer': train['tokenizer_length'] = 0
    elif fault == 'guard': train['guard_returns_none'] = False
    elif fault == 'prepare': train['prepare'] = {'status':'FAIL','reason':'ValueError'}
    elif fault == 'cpu': extraction['providers'] = ['CPUExecutionProvider']
    elif fault == 'size': sizes[files['checkpoint']] -= 1
    else: files['pose_model'].unlink()
    assert any(not passed for _,passed,_ in pf.run(source, runner=runner, disk_usage=disk))


def test_missing_environment_stops_before_any_subprocess(preflight_fixture, monkeypatch):
    source, runner, disk, _, _, _, _, calls = preflight_fixture
    monkeypatch.delenv('TEST_LIMIT')
    assert pf.run(source, runner=runner, disk_usage=disk) == [('environment variables', False, 'TEST_LIMIT')]
    assert not calls


def test_main_exit_status_and_subprocess_failure(preflight_fixture, monkeypatch):
    source, _, disk, *_ = preflight_fixture
    def fail(*args, **kwargs):
        return SimpleNamespace(returncode=9, stdout='SYNTHETIC_PLACEHOLDER', stderr='SYNTHETIC_PLACEHOLDER')
    checks = pf.run(source, runner=fail, disk_usage=disk)
    assert any(name == 'training subprocess' and not ok for name,ok,_ in checks)
    monkeypatch.setattr(pf, 'run', lambda source: checks)
    assert pf.main([str(source)]) == 1


def test_probe_scripts_are_syntax_valid_and_offline():
    compile(pf.TRAIN_PROBE, '<training-probe>', 'exec')
    compile(pf.EXTRACTION_PROBE, '<extraction-probe>', 'exec')
    assert 'legacy=False,local_files_only=True' in pf.TRAIN_PROBE
    assert 'TemporaryDirectory' in pf.TRAIN_PROBE and 'b.prepare()' in pf.TRAIN_PROBE


def test_extras_are_not_read_by_runner_pin_checker(monkeypatch):
    from notebooks import kaggle_run as kr
    versions = yaml.safe_load((kr.REPO / 'experiments/kaggle_expected.yaml').read_text())['training']
    original = Path.read_text
    reads = []
    def read(path, *a, **k):
        reads.append(path.name)
        assert path.name != 'requirements-kaggle-extras.txt'
        return original(path, *a, **k)
    monkeypatch.setattr(Path, 'read_text', read)
    assert kr.environment_differences(kr.REPO / 'requirements-kaggle.txt', lambda n: versions[n]) == []
    assert set(reads) == {'requirements-kaggle.txt', 'requirements-local.txt'}
