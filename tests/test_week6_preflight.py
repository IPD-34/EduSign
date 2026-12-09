"""Synthetic CPU input inventories; no model, real checkpoint or pose writes."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from eval import reporting, run_eval, week6_preflight as wp
from eval.local_progress import claim_lock


@pytest.fixture
def inventory(monkeypatch):
    groups = {'strict': [], 'edge': []}
    for i in range(756):
        group = 'strict' if i < 561 else 'edge'
        signer = 'P1' if i < 25 else 'P27' if i < 468 else 'P31' if i < 561 else 'P2'
        groups[group].append(dict(clip_id=f'c{i}', signer_id=signer, article_id=str(i),
                                  split='strict' if group == 'strict' else 'test', group=group))
    ids = {r['clip_id'] for rows in groups.values() for r in rows}
    refs = {cid: '0' for cid in ids}
    calls = []
    monkeypatch.setattr(wp, 'verify_eval', lambda cfg: calls.append('hashes') or {str(i): 'hash' for i in range(24)})
    monkeypatch.setattr(reporting, 'read_manifest', lambda *a, **kw: groups[kw['group']])
    monkeypatch.setattr(wp, 'pose_ids', lambda directory: ids.copy())
    monkeypatch.setattr(run_eval, 'read_references', lambda path: refs.copy())
    artifacts = {'adapter_size': 10279259, 'adapter_sha256': 'a' * 64, 'base_checkpoint_exists': True}
    monkeypatch.setattr(wp, 'verify_model_artifacts', lambda cfg: calls.append('artifacts') or artifacts)
    return groups, ids, refs, calls


def config(tmp_path):
    return dict(manifest=str(tmp_path / 'week6.csv'), manifest_metadata=str(tmp_path / 'flags.csv'),
                train_manifest=str(tmp_path / 'train.csv'), pose_dir=str(tmp_path / 'poses'),
                references=str(tmp_path / 'references.csv'), checkpoint=str(tmp_path / 'base.bin'))


def test_inventory_checks_all_756_before_artifacts(tmp_path, inventory):
    result = wp.preflight(config(tmp_path))
    assert result['pose_count'] == result['reference_count'] == 756
    assert result['hash_entries'] == 24
    assert inventory[3] == ['hashes', 'artifacts']


@pytest.mark.parametrize('failure', ['hashes', 'poses', 'references', 'pose_ids', 'reference_ids'])
def test_inventory_failure_refuses_before_artifact_checks(tmp_path, inventory, monkeypatch, failure):
    ids, refs, calls = inventory[1:]
    if failure == 'hashes':
        def bad(cfg):
            raise ValueError('hash mismatch')
        monkeypatch.setattr(wp, 'verify_eval', bad)
    elif failure.startswith('pose'):
        bad_ids = set(sorted(ids)[1:])
        if failure == 'pose_ids':
            bad_ids.add('wrong_id')
        monkeypatch.setattr(wp, 'pose_ids', lambda p: bad_ids)
    else:
        bad_refs = dict(refs)
        bad_refs.pop('c0')
        if failure == 'reference_ids':
            bad_refs['wrong_id'] = ''
        monkeypatch.setattr(run_eval, 'read_references', lambda p: bad_refs)
    with pytest.raises(ValueError):
        wp.preflight(config(tmp_path))
    assert 'artifacts' not in calls


def test_adapter_size_hash_and_base_existence(tmp_path):
    base, adapter = tmp_path / 'base.bin', tmp_path / 'adapter.bin'
    base.write_bytes(b'fake-base')
    adapter.write_bytes(b'fake-adapter')
    cfg = dict(checkpoint=str(base), audit_adapter_path=str(adapter), adapter_expected_size=adapter.stat().st_size,
               adapter_expected_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest())
    result = wp.verify_model_artifacts(cfg)
    assert result['adapter_size'] == cfg['adapter_expected_size']
    assert result['adapter_sha256'] == cfg['adapter_expected_sha256']
    cfg['adapter_expected_size'] += 1
    with pytest.raises(ValueError, match='size mismatch'):
        wp.verify_model_artifacts(cfg)
    cfg['adapter_expected_size'] -= 1
    cfg['adapter_expected_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        wp.verify_model_artifacts(cfg)
    base.unlink()
    with pytest.raises(FileNotFoundError, match='checkpoint'):
        wp.verify_model_artifacts(cfg)


@pytest.mark.parametrize('failure', ['hashes', 'poses', 'references', 'adapter size', 'adapter hash', 'base checkpoint'])
def test_run_never_claims_lock_when_preflight_fails(tmp_path, monkeypatch, failure):
    from eval import frozen, local_progress
    cfg = dict(config(tmp_path), unisign_dir=str(tmp_path), out_dir=str(tmp_path / 'metrics'),
               one_shot_lock=str(tmp_path / 'run.lock'), group='strict', local_run=True,
               control='all', dtype='fp32', seed=42, max_frames=256)
    monkeypatch.setattr(frozen, 'verify_eval', lambda cfg: {})
    def bad(cfg):
        raise ValueError(failure)
    monkeypatch.setattr(wp, 'preflight', bad)
    monkeypatch.setattr(local_progress, 'claim_lock', lambda *a, **kw: pytest.fail('lock must not be claimed'))
    monkeypatch.setattr(run_eval, 'build_translate', lambda *a: pytest.fail('model must not run'))
    with pytest.raises(ValueError, match=failure):
        run_eval.main(cfg)
    assert not Path(cfg['one_shot_lock']).exists()


def test_dry_run_reads_exactly_three_and_creates_nothing(tmp_path, inventory, monkeypatch):
    cfg = config(tmp_path)
    before = list(tmp_path.iterdir())
    calls = []
    def load(cid):
        calls.append(cid)
        # Actual RTMW scores can exceed 1; no probability-range assumption.
        return {'keypoints': np.zeros((2, 1, 133, 2)), 'scores': np.full((2, 1, 133), 1.2)}
    monkeypatch.setattr(run_eval, 'build_translate', lambda *a: pytest.fail('model must not run'))
    result = wp.dry_run(cfg, wp.preflight(cfg), load_pose=load)
    assert len(calls) == result['clips_checked'] == 3
    assert result['files_written'] is result['one_shot_lock_written'] is result['model_run'] is False
    assert list(tmp_path.iterdir()) == before


def test_lock_records_verified_adapter_size_and_hash(tmp_path):
    checks = {'hash_entries': 24, 'pose_count': 756, 'reference_count': 756}
    entry = claim_lock(tmp_path / 'one-shot.json', 'config', 'a' * 64, adapter_size=10279259, preflight=checks)
    assert entry['adapter_size'] == 10279259 and entry['adapter_hash'] == 'a' * 64
    assert entry['preflight'] == checks


def test_week6_metadata_join_filters_strict_before_signer_guard(tmp_path):
    manifest, metadata, train = tmp_path / 'week6.csv', tmp_path / 'flags.csv', tmp_path / 'train.csv'
    manifest.write_text('clip_id,group\nc0,strict\nc1,edge\n')
    metadata.write_text('clip_id,article_id,signer_id,split,short\nc0,1,P1,strict,False\nc1,2,P2,test,True\n')
    train.write_text('clip_id,article_id,signer_id,split\nc2,3,P2,train\n')
    strict = reporting.read_manifest(manifest, train_manifest=train, group='strict', metadata_path=metadata)
    edge = reporting.read_manifest(manifest, train_manifest=train, group='edge', metadata_path=metadata)
    assert [r['clip_id'] for r in strict] == ['c0']
    assert [r['clip_id'] for r in edge] == ['c1']
    assert 'short' not in strict[0]  # only canonical ID metadata is joined
