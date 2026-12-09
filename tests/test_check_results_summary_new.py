"""Synthetic checks for final-result placeholder rejection."""
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('check_results_summary_new', Path(__file__).parents[1] / 'scripts' / 'check_results_summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_final_with_no_result_slot(monkeypatch):
    monkeypatch.setattr(Path, 'read_text', lambda *args, **kwargs: 'done')
    assert module.main(['--final', 'unused']) == 0


def test_final_rejects_unresolved_slot(monkeypatch):
    monkeypatch.setattr(Path, 'read_text', lambda *args, **kwargs: '[RESULT: value]')
    with pytest.raises(SystemExit) as exc:
        module.main(['--final', 'unused'])
    assert exc.value.code != 0
