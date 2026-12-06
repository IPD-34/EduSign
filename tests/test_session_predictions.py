"""Session-only CSVs contain synthetic placeholder text only."""
import csv
import json
from pathlib import Path

import pytest

from eval import run_eval, gate_g1
from notebooks import kaggle_run as kr


def config(tmp_path):
    return dict(working_root=str(tmp_path / 'work'), cache_root=str(tmp_path / 'work/cache'),
                output_root=str(tmp_path / 'save'), kaggle_input_root=str(tmp_path / 'inputs'),
                kaggle_inputs={'checkpoint': str(tmp_path / 'other-input/model')},
                predictions_dir=str(tmp_path / 'work/predictions'), label='fixture',
                control='all', max_frames=256, seed=42)


def test_null_writes_nothing(tmp_path):
    assert run_eval.write_session_predictions(['c'], ['SYNTHETIC_PLACEHOLDER'], {'predictions_dir': None}, 'real') is None
    assert list(tmp_path.iterdir()) == []


def test_scored_systems_export_gate_format(tmp_path, monkeypatch, capsys, caplog):
    cfg = config(tmp_path)
    rows = [{'clip_id': 'c'}]
    monkeypatch.setattr(run_eval, 'run_clips', lambda *a: ['SYNTHETIC_PLACEHOLDER'])
    scored = []
    def summarize(*a, **k):
        scored.append(True)
        return {'systems': {c: {} for c in run_eval.CONTROLS}}
    monkeypatch.setattr(run_eval.reporting, 'summarize', summarize)
    original = run_eval.write_session_predictions
    def write(*a):
        assert scored
        return original(*a)
    monkeypatch.setattr(run_eval, 'write_session_predictions', write)
    run_eval.evaluate_manifest(rows, {'c': 'SYNTHETIC_PLACEHOLDER'}, cfg, None, None, 'mock', {})
    for control in run_eval.CONTROLS:
        path = Path(cfg['predictions_dir']) / f'fixture_{control}.csv'
        with path.open(newline='') as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == ['id', 'condition', 'hypothesis']
            assert list(reader) == [dict(id='c', condition=control, hypothesis='SYNTHETIC_PLACEHOLDER')]
    assert gate_g1.read_real_predictions(Path(cfg['predictions_dir']) / 'fixture_real.csv') == {'c': 'SYNTHETIC_PLACEHOLDER'}
    output = capsys.readouterr()
    assert 'SYNTHETIC_PLACEHOLDER' not in output.out + output.err + caplog.text


@pytest.mark.parametrize('where', ['save', 'inputs', 'other-input', 'outside', 'work'])
def test_unsafe_prediction_paths_refused(tmp_path, where):
    cfg = config(tmp_path)
    cfg['predictions_dir'] = str(tmp_path / where)
    with pytest.raises(ValueError):
        run_eval.validate_predictions_dir(cfg)


def test_finalize_deletes_session_predictions(tmp_path):
    cfg = config(tmp_path)
    path = run_eval.write_session_predictions(['c'], ['SYNTHETIC_PLACEHOLDER'], cfg, 'real')
    source = tmp_path / 'cfg.json'
    source.write_text(json.dumps(cfg))
    kr.main([str(source), '--finalize'])
    assert not path.exists()
