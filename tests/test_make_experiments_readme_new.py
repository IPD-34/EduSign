"""Synthetic README rendering tests without running the builder."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('yaml', reason='PyYAML is required for experiment README')
spec = importlib.util.spec_from_file_location('readme_new', Path(__file__).parents[1] / 'scripts' / 'make_experiments_readme.py')
readme = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readme)


class MemoryFile:
    def __init__(self, name, source):
        self.name, self.source = name, source

    def read_text(self, **kwargs):
        return self.source


SMOKE = readme.SMOKE
DOC = '\n'.join([
    '"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py ' + SMOKE,
    '"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py ' + SMOKE + ' --dry-run',
    '"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py ' + SMOKE,
    '"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py ' + SMOKE + ' --finalize',
])


def test_rows_and_commands():
    files = [MemoryFile('a.yaml', 'kaggle_inputs: {}\nrun:\n  train_manifest: train.csv\n  manifest: eval.csv\nadapter: ${EDUSIGN_EVAL_ADAPTER}'),
             MemoryFile('b.yaml', 'mode: eval')]
    result = readme.render(files, DOC)
    assert 'train.csv | eval.csv | EDUSIGN_EVAL_ADAPTER | default 1' in result
    assert 'not a kaggle_run.py config' in result
    assert result.count('experiments/a.yaml') == 4
    assert SMOKE not in result


def test_missing_and_duplicate_commands():
    files = [MemoryFile('a.yaml', 'kaggle_inputs: {}')]
    for document in (DOC.splitlines()[0], DOC + '\n' + DOC.splitlines()[1]):
        result = readme.render(files, document)
        assert 'DECISION NEEDED' in result
        assert '```bash' not in result


def test_bare_dry_run_is_ignored_and_duplicate_prefixed_is_rejected():
    files = [MemoryFile('a.yaml', 'kaggle_inputs: {}')]
    bare = 'python -B notebooks/kaggle_run.py ' + SMOKE + ' --dry-run'
    result = readme.render(files, DOC + '\n' + bare)
    assert 'DECISION NEEDED' not in result
    assert bare not in result
    assert result.count('--dry-run') == 1
    result = readme.render(files, DOC + '\n  ' + DOC.splitlines()[1])
    assert 'DECISION NEEDED' in result
    assert '```bash' not in result


def test_parse_error_names_file():
    with pytest.raises(ValueError, match='bad.yaml'):
        readme.render([MemoryFile('bad.yaml', 'a: [')], DOC)
