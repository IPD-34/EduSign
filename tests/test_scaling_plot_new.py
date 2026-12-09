"""In-memory synthetic scaling table validation."""
import importlib.util
import io
import builtins
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('scaling_plot_new', Path(__file__).parents[1] / 'eval' / 'scaling_plot.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_read_table(monkeypatch):
    data = ','.join(module.COLUMNS) + '\na,1,2,1,3,4,3,5\n'
    monkeypatch.setattr(Path, 'open', lambda *args, **kwargs: io.StringIO(data))
    _, rows = module.read_table(Path('unused'))
    assert rows[0]['bleu'] == '2'


@pytest.mark.parametrize('data', ['label\na\n', ','.join(module.COLUMNS) + '\na,1,2,3,4,4,3,5\n'])
def test_invalid_table(monkeypatch, data):
    monkeypatch.setattr(Path, 'open', lambda *args, **kwargs: io.StringIO(data))
    with pytest.raises(ValueError):
        module.read_table(Path('unused'))


def test_missing_matplotlib_copies_csv(monkeypatch, capsys):
    data = ','.join(module.COLUMNS) + '\na,1,2,1,3,4,3,5\n'
    output = io.StringIO()
    class Output(io.StringIO):
        def close(self):
            pass
    output = Output()
    monkeypatch.setattr(Path, 'open', lambda self, *args, **kwargs: output if self.name == 'scaling.csv' else io.StringIO(data))
    monkeypatch.setattr(Path, 'mkdir', lambda *args, **kwargs: None)
    original_import = builtins.__import__
    def no_matplotlib(name, *args, **kwargs):
        if name.startswith('matplotlib'):
            raise ImportError('unavailable')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_matplotlib)
    assert module.main(['input.csv', '--output-dir', 'out']) == 0
    assert 'a,1,2,1,3,4,3,5' in output.getvalue()
    assert 'matplotlib not available' in capsys.readouterr().out
