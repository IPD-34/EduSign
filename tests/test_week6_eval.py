"""CPU-only ID fixtures and mocks; no datasets, models or repository text writes."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from eval import bootstrap, reporting, run_eval
from eval.frozen import file_hash, verify_hashes, verify_eval
from eval.local_progress import Progress, claim_lock, finish_lock, outside_repo
from eval.strict_report import balanced_metric, frame_statistics, length_statistics, stats_tables
from eval.views import summarize


def ids(path, rows):
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['clip_id', 'article_id', 'signer_id', 'split', 'group'])
        writer.writeheader()
        writer.writerows(rows)


def rows():
    return [dict(clip_id=f'c{i}', article_id=str(i), signer_id='P1' if i == 0 else 'P27', split='strict', group='strict') for i in range(4)]


def test_hash_verification_detects_change_and_requires_coverage(tmp_path):
    target = tmp_path / 'ids.csv'
    ids(target, rows())
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text(file_hash(target) + '  ids.csv\n')
    assert verify_hashes(sums, [target])[str(target)] == file_hash(target)
    with pytest.raises(ValueError, match='not covered'):
        verify_hashes(sums, [tmp_path / 'absent.csv'])
    target.write_text(target.read_text() + '\n')
    with pytest.raises(ValueError, match='mismatch'):
        verify_hashes(sums)


def test_strict_missing_hashes_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_eval(dict(manifest=str(tmp_path / 'week6_pose_clips.csv'), group='edge'))
    assert verify_eval(dict(manifest=str(tmp_path / 'ordinary.csv'))) is None


def test_hash_traversal_rejected(tmp_path):
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text('0' * 64 + '  ../outside.csv\n')
    with pytest.raises(ValueError, match='unsafe'):
        verify_hashes(sums)


def test_duplicate_views_reuse_predictions(tmp_path, monkeypatch):
    calls = []
    def score(selected, refs, systems, seed, **kwargs):
        calls.append((selected, systems))
        return {'n_clips': len(selected), 'systems': {}, 'comparisons': {}}
    monkeypatch.setattr(reporting, 'summarize', score)
    path = tmp_path / 'duplicates.csv'
    path.write_text('clip_id\nc0\n')
    predictions = {r['clip_id']: str(i) for i, r in enumerate(rows())}
    result = summarize(rows(), predictions, {'real': predictions}, 42, label='mock', exclude_clips=path)
    assert result['duplicate_views']['all']['n_clips'] == 4
    assert result['duplicate_views']['without_duplicates']['n_clips'] == 3
    assert calls[0][1]['real'] is predictions
    assert calls[1][1]['real'] == {k: v for k, v in predictions.items() if k != 'c0'}
    assert len(predictions) == 4


def test_signer_balanced_mean_is_equal_weight_not_clip_weight():
    tagged = [(1., 'P1'), (0., 'P27'), (0., 'P27'), (0., 'P27')]
    assert balanced_metric(tagged, [0] * 4, lambda h, r: sum(h) / len(h)) == 0.5
    # Within-signer bootstrap always retains all signers and their clip counts.
    fn = lambda h, r: balanced_metric(h, r, lambda a, b: sum(a) / len(a))
    interval = bootstrap.bootstrap_ci(tagged, [0] * 4, fn, seed=42, strata=[s for _, s in tagged])
    assert interval['estimate'] == interval['ci_low'] == interval['ci_high'] == 0.5
    paired = bootstrap.paired_bootstrap(tagged, tagged, [0] * 4, fn, seed=42, strata=[s for _, s in tagged])
    assert paired['mean_delta'] == 0 and paired['p_value'] == 1


def test_one_shot_guard_resume_force_and_decision_log(tmp_path):
    path, log = tmp_path / 'run.lock.json', tmp_path / 'decisions.md'
    original = '| Decision | Alternatives | Evidence | Date |\n|---|---|---|---|\n'
    log.write_text(original)
    claim_lock(path, 'config', 'adapter')
    assert claim_lock(path, 'config', 'adapter', resume=True)['status'] == 'in_progress'
    with pytest.raises(ValueError, match='hashes differ'):
        claim_lock(path, 'different', 'adapter', resume=True)
    with pytest.raises(FileExistsError):
        claim_lock(path, 'config', 'adapter')
    finish_lock(path)
    with pytest.raises(FileExistsError):
        claim_lock(path, 'config', 'adapter', resume=True)
    with pytest.raises(ValueError, match='reason'):
        claim_lock(path, 'config', 'adapter', force=True)
    claim_lock(path, 'config', 'adapter', force=True, reason='operator requested reproducibility check', decision_log=log)
    assert log.read_text().startswith(original)
    assert 'Force strict evaluation rerun' in log.read_text()
    entry = json.loads(path.read_text())
    assert entry['config_hash'] == 'config' and entry['adapter_hash'] == 'adapter' and entry['date']
    assert entry['previous']['status'] == 'completed'
    path.write_text('{')
    with pytest.raises(ValueError, match='incomplete'):
        claim_lock(path, 'config', 'adapter', resume=True)
    claim_lock(path, 'config', 'adapter', force=True, reason='recover interrupted lock publication', decision_log=log)
    assert json.loads(path.read_text())['previous']['status'] == 'incomplete_lock'


def test_resume_skips_completed_clip_and_condition(tmp_path):
    path = tmp_path / 'progress.json'
    progress = Progress(path, 'identity')
    calls = []
    def pose(cid):
        calls.append(cid)
        return {'keypoints': [np.zeros((1, 133, 2))], 'scores': [np.zeros((1, 133))], 'n_frames': 1}
    count = [0]
    def translate(pose):
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError('synthetic interruption')
        return str(count[0])
    with pytest.raises(RuntimeError, match='interruption'):
        run_eval.run_clips(['c0', 'c1'], pose, 'real', 256, 42, translate, progress=progress)
    resumed = Progress(path, 'identity', resume=True)
    calls.clear()
    result = run_eval.run_clips(['c0', 'c1'], pose, 'real', 256, 42, lambda p: '2', progress=resumed)
    assert calls == ['c1'] and result == ['1', '2']
    calls.clear()
    run_eval.run_clips(['c0', 'c1'], pose, 'zeroed', 256, 42, lambda p: '0', progress=resumed)
    assert calls == ['c0', 'c1']
    with pytest.raises(ValueError, match='hashes differ'):
        Progress(path, 'changed', resume=True)


def test_local_data_paths_refuse_repo():
    from eval.local_progress import REPO
    with pytest.raises(ValueError, match='outside'):
        outside_repo(REPO / 'local' / 'progress.json')


def test_frame_cap_and_lengths_counts_only():
    progress = {'completed': {'real': {r['clip_id']: {'source_frames': n, 'observed_frames': min(n, 256)}
                                     for r, n in zip(rows(), [10, 256, 300, 400])}}}
    stats = frame_statistics(progress, rows())
    assert stats['capped_clips'] == 2 and stats['capped_fraction'] == 0.5
    progress['completed']['real']['c1']['source_frames'] = None
    assert frame_statistics(progress, rows())['capped_clips'] is None
    assert length_statistics(['1 2', '3 4'], ['1', '2']) == {
        'mean_hypothesis_words': 2, 'mean_reference_words': 1, 'length_ratio': 2}


def test_unknown_stats_schema_is_not_invented():
    with pytest.raises(ValueError, match='UNKNOWN'):
        stats_tables(None, rows(), {}, {})


def test_cli_accepts_local_overrides_without_model(monkeypatch):
    captured = {}
    def config(path, overrides):
        assert path == 'operator.yaml'
        captured.update(overrides)
        return overrides
    monkeypatch.setattr(run_eval, 'load_config', config)
    monkeypatch.setattr(run_eval, 'main', lambda cfg: cfg)
    result = run_eval.cli(['operator.yaml', '--manifest', 'ids.csv', '--pose_dir', 'external',
                          '--references', 'references.csv', '--exclude_clips', 'duplicates.csv', '--resume'])
    assert result['pose_dir'] == 'external' and result['resume'] is True
    assert captured['exclude_clips'] == 'duplicates.csv'


def test_hash_failure_precedes_model_construction(tmp_path, monkeypatch):
    cfg = dict(unisign_dir='unused', checkpoint='unused', manifest=str(tmp_path / 'strict.csv'),
               pose_dir=str(tmp_path / 'poses'), references=str(tmp_path / 'refs.csv'), out_dir=str(tmp_path / 'metrics'),
               train_manifest=str(tmp_path / 'train.csv'), control='all', dtype='fp32', seed=42, max_frames=256)
    monkeypatch.setattr(run_eval, 'build_translate', lambda *a: pytest.fail('must not construct model'))
    with pytest.raises(FileNotFoundError):
        run_eval.main(cfg)


def test_report_retains_disagreeing_verdicts_and_contains_no_text(monkeypatch):
    from eval import strict_report as strict
    references = {r['clip_id']: str(1000 + i) for i, r in enumerate(rows())}
    predictions = {role + '_' + condition: references.copy() for role in ('zero_shot', 'adapter')
                   for condition in ('real', 'zeroed', 'shuffled')}
    passing = {name: {'mean_delta': delta, 'p_value': 0.01} for name, delta in (('bleu', 2), ('chrf', 3))}
    failing = {name: dict(value, p_value=1) for name, value in passing.items()}
    monkeypatch.setattr(strict.reporting, 'summarize', lambda *a, **k: {
        'clip_ids': list(references), 'n_clips': 4, 'comparisons': {'adapter_real-minus-zero_shot_real': {'metrics': passing}}})
    monkeypatch.setattr(strict, 'balanced_summary', lambda *a, cached=None: {'comparisons': {'real': failing}, 'systems': {}})
    monkeypatch.setattr(strict, 'group_scores', lambda *a: [])
    report = strict.build_report(rows(), references, predictions, limits=strict.thresholds())
    assert report['all']['g1_full']['verdict'] == 'PASS'
    assert report['all']['g1_signer_balanced']['verdict'] == 'FAIL'
    assert report['all']['verdicts_disagree'] is True
    assert 'No view selected' in report['all']['decision']
    payload = json.dumps(report)
    assert all(value not in payload for value in references.values())
    monkeypatch.setattr(strict.reporting, 'markdown', lambda *a: '')
    result = dict(views=report, stats_tables={}, frames={}, flags={'covered_clips': 0, 'missing_clips': 4, 'flags': {}})
    # Empty mocked paired score details are unnecessary for the renderer test.
    report['all']['signer_balanced']['comparisons'] = {}
    assert 'signer-balanced: **FAIL**' in strict.markdown(result)


def test_flag_discovery_uses_actual_boolean_columns_only(tmp_path, monkeypatch):
    from eval import strict_report as strict
    path = tmp_path / 'flags.csv'
    path.write_text('clip_id,flag_a,measurement\nc0,true,3\nc1,false,4\n')
    monkeypatch.setattr(strict.metrics, 'METRICS', {'fixture': lambda h, r: len(h)})
    references = {r['clip_id']: '' for r in rows()}
    result = strict.flag_breakdowns(path, rows(), references, {'mock': references})
    assert result['covered_clips'] == result['missing_clips'] == 2
    assert set(result['flags']) == {'flag_a'}
    assert result['flags']['flag_a']['n_clips'] == 1
