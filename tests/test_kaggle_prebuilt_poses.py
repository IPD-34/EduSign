"""Preflight checks for the required prebuilt dataset hash files."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os

import pytest

from scripts import kaggle_preflight as pf
from scripts import build_kaggle_folder as builder
from notebooks import kaggle_run as kr


def test_preflight_reports_missing_prebuilt_hashes(tmp_path, monkeypatch):
    config = tmp_path / 'config.yaml'
    config.write_text('', encoding='utf-8')
    directory = tmp_path / 'prebuilt'
    directory.mkdir()
    (directory / 'ids.sha256').write_text('0' * 64 + '\n', encoding='utf-8')
    cfg = {'prebuilt_pose_dir': str(directory), 'kaggle_input_root': str(tmp_path),
           'kaggle_inputs': {key: str(tmp_path / key) for key in ('checkpoint', 'det_model', 'pose_model', 'unisign_dir')},
           'working_root': str(tmp_path), 'limit_seconds': 10, 'reserve_seconds': 1}
    monkeypatch.setattr(pf.kr, 'load_config', lambda path: cfg)
    monkeypatch.delenv('EDUSIGN_TRAIN_VENV', raising=False)
    monkeypatch.delenv('EDUSIGN_POSE_PYTHON', raising=False)
    checks = pf.run(config, disk_usage=lambda path: SimpleNamespace(free=0))
    found = {name: passed for name, passed, reason in checks}
    # One hash file exists; the other does not.
    assert found['prebuilt ids.sha256'] is True
    assert found['prebuilt files.sha256'] is False


@pytest.fixture
def prebuilt(tmp_path):
    root = tmp_path / 'input'
    root.mkdir()
    for cid, payload in [('clip_1', b'x1'), ('clip_2', b'x2'), ('clip_3', b'x3')]:
        (root / (cid + '.pkl')).write_bytes(payload)
    lines = [hashlib.sha256(payload).hexdigest() + '  ' + cid + '.pkl'
             for cid, payload in [('clip_1', b'x1'), ('clip_2', b'x2'), ('clip_3', b'x3')]]
    (root / 'files.sha256').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    checksum = hashlib.sha256(b'clip_1\nclip_2\nclip_3').hexdigest()
    (root / 'ids.sha256').write_text(checksum + '\n', encoding='utf-8')
    backend = object.__new__(kr.RealBackend)
    backend.cfg = {'prebuilt_pose_dir': str(root)}
    backend.cache = kr.Cache(tmp_path / 'cache', 'fingerprint_a')
    return backend, root, checksum


def test_correct_hash_creates_valid_receipt(prebuilt, tmp_path, monkeypatch):
    from train import train_lora
    from eval import run_eval
    backend, _, checksum = prebuilt
    backend.cfg.update(mode='train', profile='profile_a',
                       run={'train_manifest': 'train.csv', 'validation_manifest': 'val.csv'})
    backend.cache_root = tmp_path / 'cache'
    backend.output = tmp_path / 'output'
    backend.inputs = {'unisign_dir': 'unused', 'checkpoint': 'unused'}
    monkeypatch.setattr(kr, 'REPO', tmp_path)
    monkeypatch.setattr(train_lora, 'validate_preparation_config', lambda cfg: cfg)
    monkeypatch.setattr(train_lora, 'validate_config', lambda cfg: cfg)
    monkeypatch.setattr(train_lora, 'manifest_sets', lambda cfg: ([{'clip_id': 'clip_1'}], []))
    monkeypatch.setattr(backend, 'ensure_references', lambda ids: 'unused')
    monkeypatch.setattr(run_eval, 'read_references', lambda path: {'clip_1': ''})
    ids = backend.prepare()
    backend.import_prebuilt_poses(ids)
    receipt = json.loads(backend.cache.receipt('pose', 'clip_1').read_text())
    # One selected source has a matching byte hash, so one complete receipt exists.
    assert backend.cache.complete('pose', 'clip_1')
    assert receipt['source'] == 'prebuilt' and receipt['ids_sha256'] == checksum


def test_hash_mismatch_remains_pending(prebuilt, capsys, tmp_path, monkeypatch):
    backend, root, _ = prebuilt
    (root / 'clip_1.pkl').write_bytes(b'bad')
    backend.import_prebuilt_poses(['clip_1'])
    # One changed file has no receipt and remains incomplete.
    assert not backend.cache.receipt('pose', 'clip_1').exists()
    assert not backend.cache.complete('pose', 'clip_1')
    assert 'hash mismatch' in capsys.readouterr().out
    (root / 'clip_1.pkl').write_bytes(b'x1')
    (root / 'clip_2.pkl').write_bytes(b'bad')
    received = record_extraction_queue(backend, tmp_path, monkeypatch)
    # Three selected IDs minus two valid prebuilt IDs leaves clip_2.
    assert received == ['clip_2']
    assert backend.cache.complete('pose', 'clip_1')
    assert backend.cache.complete('pose', 'clip_3')


def test_missing_source_remains_pending(prebuilt, tmp_path, monkeypatch):
    backend, root, _ = prebuilt
    (root / 'clip_1.pkl').unlink()
    backend.import_prebuilt_poses(['clip_1'])
    # One missing file has no receipt and remains incomplete.
    assert not backend.cache.receipt('pose', 'clip_1').exists()
    assert not backend.cache.complete('pose', 'clip_1')
    (root / 'clip_1.pkl').write_bytes(b'x1')
    (root / 'clip_3.pkl').unlink()
    received = record_extraction_queue(backend, tmp_path, monkeypatch)
    # Three selected IDs minus two available prebuilt IDs leaves clip_3.
    assert received == ['clip_3']


def test_unselected_file_is_not_copied(prebuilt):
    backend, _, _ = prebuilt
    backend.import_prebuilt_poses(['clip_1'])
    # Of three indexed IDs only the one selected ID is copied.
    assert backend.cache.path('pose', 'clip_1').is_file()
    assert not backend.cache.path('pose', 'clip_2').exists()
    assert not backend.cache.path('pose', 'clip_3').exists()


def test_prebuilt_directory_not_listed(prebuilt, monkeypatch):
    backend, _, _ = prebuilt
    def reject(*args, **kwargs):
        raise AssertionError('directory listing')
    with monkeypatch.context() as m:
        for name in ('iterdir', 'glob', 'rglob'):
            m.setattr(Path, name, reject)
        m.setattr(os, 'listdir', reject)
        backend.import_prebuilt_poses(['clip_1'])
    # One exact-path source is accepted without listing the directory.
    assert backend.cache.complete('pose', 'clip_1')


def test_no_prebuilt_keeps_cache_incomplete(prebuilt, tmp_path, monkeypatch):
    backend, _, _ = prebuilt
    backend.cfg = {}
    backend.import_prebuilt_poses(['clip_1', 'clip_2'])
    # Zero out of the two selected IDs have receipts, so both remain pending.
    assert [cid for cid in ('clip_1', 'clip_2') if not backend.cache.complete('pose', cid)] == ['clip_1', 'clip_2']
    received = record_extraction_queue(backend, tmp_path, monkeypatch)
    # Three selected IDs minus zero prebuilt IDs leaves all three in order.
    assert received == ['clip_1', 'clip_2', 'clip_3']


def record_extraction_queue(backend, tmp_path, monkeypatch):
    from train import train_lora
    from eval import run_eval
    ids = ['clip_1', 'clip_2', 'clip_3']
    backend.cfg.update(mode='train', profile='profile_a', limit_seconds=1000, reserve_seconds=1,
                       run={'train_manifest': 'train.csv', 'validation_manifest': 'val.csv'})
    backend.cache_root = tmp_path / 'cache'
    backend.output = tmp_path / 'output'
    backend.inputs = {'unisign_dir': 'unused', 'checkpoint': 'unused'}
    backend.gpu_count, backend.gpu_name = 0, 'fake'
    monkeypatch.setattr(kr, 'REPO', tmp_path)
    monkeypatch.setattr(train_lora, 'validate_preparation_config', lambda cfg: cfg)
    monkeypatch.setattr(train_lora, 'validate_config', lambda cfg: cfg)
    monkeypatch.setattr(train_lora, 'manifest_sets', lambda cfg: ([{'clip_id': cid} for cid in ids], []))
    monkeypatch.setattr(backend, 'ensure_references', lambda selected: 'unused')
    monkeypatch.setattr(run_eval, 'read_references', lambda path: {cid: '' for cid in ids})
    received = []
    monkeypatch.setattr(backend, 'fetch_many', lambda selected: None)
    monkeypatch.setattr(backend, 'extract_many', lambda selected, session: received.extend(selected))
    monkeypatch.setattr(backend, 'run', lambda session: {})
    monkeypatch.setattr(backend, 'peak', lambda: 0.0)
    monkeypatch.setattr(backend, 'emit', lambda report: None)
    monkeypatch.setattr(backend, 'close', lambda: None)
    kr._run_flow(backend.cfg, {}, [], False, backend, kr.time.monotonic)
    return received


def test_metrics_record_manifest_hashes(tmp_path, monkeypatch):
    from train import train_lora
    train = tmp_path / 'train.csv'
    val = tmp_path / 'val.csv'
    train.write_bytes(b'clip_id\nclip_1\n')
    val.write_bytes(b'clip_id\nclip_2\n')
    out = tmp_path / 'out'
    out.mkdir()
    backend = object.__new__(kr.RealBackend)
    backend.cfg = {'mode': 'train'}
    backend.run_cfg = {'train_manifest': str(train), 'validation_manifest': str(val)}
    backend.output = out
    monkeypatch.setattr(kr, 'REPO', tmp_path)
    def fake_main(cfg, session=None):
        (out / 'metrics.json').write_text('{"git_hash":"UNKNOWN"}', encoding='utf-8')
        return {}
    monkeypatch.setattr(train_lora, 'main', fake_main)
    backend.run(None)
    data = json.loads((out / 'metrics.json').read_text())
    # Each SHA-256 is computed from the exact bytes of its one fake manifest.
    assert data['train_manifest_sha256'] == hashlib.sha256(b'clip_id\nclip_1\n').hexdigest()
    assert data['val_manifest_sha256'] == hashlib.sha256(b'clip_id\nclip_2\n').hexdigest()
    assert data['git_hash'] == 'UNKNOWN'
    assert data['build_commit'] == 'UNKNOWN'


def test_builder_commit_and_unavailable(tmp_path, monkeypatch):
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'HEAD').write_text('fixture', encoding='utf-8')
    def copytree(source, target, ignore):
        target.mkdir(parents=True)
    monkeypatch.setattr(builder.shutil, 'copytree', copytree)
    monkeypatch.setattr(builder, 'verify', lambda folder: {})
    calls = []
    def fake_git(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='abc123\n' if command[1] == 'rev-parse' else ' M x\n')
    monkeypatch.setattr(builder.subprocess, 'run', fake_git)
    builder.build(tmp_path)
    result = json.loads((tmp_path / 'kaggle_build/edusign_kaggle/build_commit.json').read_text())
    # Two mocked Git calls yield the supplied commit and a nonempty dirty status.
    assert len(calls) == 2 and result == {'commit': 'abc123', 'dirty': True}
    def missing(*args, **kwargs):
        raise FileNotFoundError('unavailable')
    monkeypatch.setattr(builder.subprocess, 'run', missing)
    builder.build(tmp_path)
    result = json.loads((tmp_path / 'kaggle_build/edusign_kaggle/build_commit.json').read_text())
    assert result == {'commit': 'UNKNOWN', 'dirty': 'UNKNOWN'}
