"""CPU synthetic in-memory poses/adapters; only ID manifests are written."""
import copy
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts import leakage_audit, make_splits
from eval.gate_g1 import prediction_from_summary


def row(i, article=None, signer='P0', split='test'):
    return dict(clip_id=f'c{i}', article_id=str(i if article is None else article), signer_id=signer, split=split)


def ids(path, rows):
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=make_splits.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def test_leakage_cli_reports_counts_and_clip_failure(tmp_path, capsys):
    train = ids(tmp_path / 'train.csv', [row(1, signer='P1')])
    evaluation = ids(tmp_path / 'eval.csv', [row(1, signer='P1'), row(2, signer='P2')])
    cfg = dict(train_manifest=train, eval_manifests=[evaluation], seed=42)
    path = tmp_path / 'audit.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert leakage_audit.main(['--config', str(path)]) == 1
    result = json.loads(capsys.readouterr().out)['overlaps'][0]
    assert result['clip_id']['shared'] == 1
    assert result['clip_id']['eval_fraction'] == 0.5
    assert result['signer_id']['train_fraction'] == 1
    ids(Path(evaluation), [row(3, article=1, signer='P1')])
    assert leakage_audit.main(['--config', str(path)]) == 0  # article/signer reported, not exit policy


def test_revision_logging_reads_metadata_without_git(tmp_path, monkeypatch):
    from core.provenance import git_hash
    monkeypatch.delenv('EDUSIGN_GIT_HASH', raising=False)
    directory = tmp_path / '.git'
    directory.mkdir()
    (directory / 'HEAD').write_text('ref: refs/heads/example')
    ref = directory / 'refs/heads/example'
    ref.parent.mkdir(parents=True)
    ref.write_text('a' * 40)
    assert git_hash(tmp_path) == 'a' * 40
    assert git_hash(tmp_path, 'b' * 40) == 'b' * 40
    ref.unlink()
    assert git_hash(tmp_path) == 'UNKNOWN'


def test_split_seed_guards_and_id_only_outputs(tmp_path):
    full = [row(i, signer='P1' if i % 2 else 'P0') for i in range(30)]
    cfg = dict(full_manifests=[ids(tmp_path / 'full.csv', full)],
               train_manifests=[ids(tmp_path / 'train.csv', [row(0)])],
               eval300_manifest=ids(tmp_path / 'old.csv', [row(1)]), seed=42,
               validation_size=3, eval300b_size=3,
               outputs={k: str(tmp_path / (k + '.csv')) for k in ('validation', 'eval300b', 'article_heldout', 'strict')})
    counts = make_splits.create(cfg)
    result = {k: list(csv.DictReader(open(p))) for k, p in cfg['outputs'].items()}
    assert counts['validation']['clips'] == counts['eval300b']['clips'] == 3
    for rows in result.values():
        assert not {r['clip_id'] for r in rows} & {'c0', 'c1'}
        assert all(set(r) == set(make_splits.FIELDS) for r in rows)
    assert not {r['article_id'] for r in result['validation']} & {r['article_id'] for r in result['eval300b']}
    assert {r['signer_id'] for r in result['strict']} == {'P1'}
    with pytest.raises(FileExistsError):
        make_splits.create(cfg)
    cfg['outputs'] = {k: str(tmp_path / ('again_' + k + '.csv')) for k in result}
    assert make_splits.create(cfg) == counts
    assert all(list(csv.DictReader(open(cfg['outputs'][k]))) == result[k] for k in result)
    cfg['validation_size'] = 1000
    with pytest.raises(ValueError, match='insufficient'):
        make_splits.create(cfg)


def test_prediction_path_uses_producer_label(tmp_path):
    meta = {'label': 'lora_eval300', 'provenance': {'config': {'predictions_dir': str(tmp_path), 'label': 'lora_eval300'}}}
    assert prediction_from_summary(meta) == str(tmp_path / 'lora_eval300_real.csv')
    with pytest.raises(ValueError, match='UNKNOWN'):
        prediction_from_summary({})
    meta['label'] = '../escape'
    with pytest.raises(ValueError, match='invalid'):
        prediction_from_summary(meta)


def test_new_run_configs_and_real_manifest_guards():
    pytest.importorskip('peft')
    from core.splits import read_rows, assert_disjoint
    from train.train_lora import manifest_sets
    root = Path(__file__).resolve().parents[1]
    warm, noaug = [yaml.safe_load((root / 'experiments' / name).read_text()) for name in
                   ('kaggle_lora_s1_3k_warm.yaml', 'kaggle_lora_s1_3k_noaug.yaml')]
    assert warm['run']['augment']['enabled'] is True
    assert noaug['run']['augment']['enabled'] is False
    expected = copy.deepcopy(warm)
    expected['profile'] = noaug['profile']
    expected['run']['augment']['enabled'] = False
    assert expected == noaug
    assert warm['run']['init_adapter'] == '${EDUSIGN_1K_ADAPTER}'
    cfg = copy.deepcopy(warm['run'])
    for key in ('train_manifest', 'train_guard_manifest', 'validation_manifest', 'eval_manifest'):
        cfg[key] = str(root / cfg[key])
    train, val = manifest_sets(cfg)
    assert len(train) == 2000 and len(val) == 300
    old = read_rows(root / 'manifests/train_1k.csv')
    assert not {r['clip_id'] for r in train} & {r['clip_id'] for r in old}
    evaluation = read_rows(root / 'manifests/eval300b.csv')
    assert len(evaluation) == 300
    assert_disjoint(val, evaluation)
    old_validation = read_rows(root / 'manifests/val.csv')
    assert_disjoint(old_validation, evaluation)
    original = yaml.safe_load((root / 'experiments/gate_g1_eval300.yaml').read_text())
    fresh = yaml.safe_load((root / 'experiments/gate_g1_eval300b.yaml').read_text())
    for key in ('seed', 'min_bleu_delta', 'min_chrf_delta', 'alpha'):
        assert fresh[key] == original[key]


def test_mirror_swaps_body_hands_and_face_without_changing_input():
    pytest.importorskip('peft')
    from core.augmentation import mirror_pose
    pose = np.zeros((2, 69, 3), np.float32)
    pose[..., 0] = np.arange(69) / 128
    pose[..., 1] = np.arange(69) / 100
    pose[..., 2] = 1
    before = pose.copy()
    mirrored = mirror_pose(pose)
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 30), (29, 50), (51, 59), (60, 64), (65, 67)):
        np.testing.assert_array_equal(mirrored[:, a, 1:], pose[:, b, 1:])
        np.testing.assert_array_equal(mirrored[:, a, 0], 1 - pose[:, b, 0])
    np.testing.assert_array_equal(mirror_pose(mirrored), pose)
    np.testing.assert_array_equal(pose, before)


def test_augmentation_seed_cap_missing_and_train_only(monkeypatch):
    pytest.importorskip('peft')
    from core.augmentation import augment_pose, augment_raw
    from train import train_lora as training
    pose = np.ones((300, 1, 133, 2), np.float32) * 0.5
    raw = dict(keypoints=pose, scores=np.ones((300, 1, 133), np.float32))
    cfg = dict(enabled=True, temporal_jitter=2, xy_jitter_std=0.01, mirror_p=0.5, hand_dropout_p=0.1)
    a, b = augment_raw(raw, cfg, 42, 'c0'), augment_raw(raw, cfg, 42, 'c0')
    assert len(a['scores']) == 256
    np.testing.assert_array_equal(a['keypoints'], b['keypoints'])
    assert np.all(raw['keypoints'] == 0.5)
    missing = np.zeros((2, 69, 3), np.float32)
    assert not augment_pose(missing, cfg, 42).any()
    values = np.ones((2, 69, 3), np.float32)
    assert augment_pose(values, {'enabled': False}, 42) is values
    dropped = augment_pose(values, {'enabled': True, 'hand_dropout_p': 1}, 42)
    assert not dropped[:, 9:51].any()
    monkeypatch.setattr(training, 'make_pose_loader', lambda p: lambda cid: raw)
    monkeypatch.setattr(training.runtime, 'pose_sample', lambda loader, pose, *a: pose)
    calls = []
    monkeypatch.setattr(training, 'augment_raw', lambda *a: calls.append(a) or raw)
    for train in (False, True):
        data = training.PoseDataset([row(0)], {'c0': ''}, '.', None, train=train, augment=cfg, seed=42)
        data[0]
        assert len(calls) == int(train)


@pytest.mark.parametrize('cfg', [{'enabled': 'yes'}, {'temporal_jitter': -1}, {'temporal_jitter': True},
    {'xy_jitter_std': float('nan')}, {'mirror_p': 2}, {'hand_dropout_p': -1}, {'typo': 1}])
def test_bad_augmentation_settings(cfg):
    pytest.importorskip('peft')
    from core.augmentation import validate_augmentation
    with pytest.raises(ValueError):
        validate_augmentation(cfg)


def test_warm_adapter_output_and_fresh_optimizer(monkeypatch):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('peft')
    from core import adapters
    from train.train_lora import initialize_adapter
    torch.set_num_threads(1)
    torch.manual_seed(42)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pose_proj = torch.nn.Linear(8, 8)
            self.mt5_model = transformers.MT5ForConditionalGeneration(transformers.MT5Config(
                vocab_size=16, d_model=8, d_kv=4, d_ff=16, num_layers=1, num_decoder_layers=1,
                num_heads=2, dropout_rate=0))
        def forward(self, x):
            return self.mt5_model(inputs_embeds=self.pose_proj(x), decoder_input_ids=torch.zeros((1, 1), dtype=torch.long)).logits
    saved = Tiny()
    fresh = copy.deepcopy(saved)
    adapters.configure_adapters(saved)
    with torch.no_grad():
        for name, parameter in saved.named_parameters():
            if 'lora_B' in name:
                parameter.fill_(0.02)
    buffer = io.BytesIO()
    torch.save(adapters.adapter_state(saved), buffer)  # memory only, no checkpoint file
    buffer.seek(0)
    payload = torch.load(buffer, weights_only=False)
    monkeypatch.setattr(torch, 'load', lambda *a, **k: payload)
    initialize_adapter(fresh, {'init_adapter': 'memory-only', 'stage': 1})
    saved.eval()
    fresh.eval()
    x = torch.ones((1, 2, 8))
    with torch.no_grad():
        assert torch.equal(saved(x), fresh(x))
    optimizer = torch.optim.AdamW(adapters.parameter_groups(fresh, 1e-4, 3e-4))
    assert not optimizer.state
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('resume must supersede initialization'))
    initialize_adapter(fresh, {'init_adapter': 'ignored', 'resume': 'memory-only', 'stage': 1})
