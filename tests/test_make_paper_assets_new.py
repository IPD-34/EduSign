"""In-memory synthetic coverage of paper asset selection and guards."""
import importlib.util
import io
import json
from pathlib import Path

import pytest

pytest.importorskip('yaml', reason='PyYAML is required for paper assets')
spec = importlib.util.spec_from_file_location('assets_new', Path(__file__).parents[1] / 'scripts' / 'make_paper_assets.py')
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


def test_flatten_drops_bool_and_nonallowlisted_strings():
    values = list(assets.flatten({'flag': True, 'text': 'hidden', 'label': 'ok', 'a': [3]}))
    assert [(k, v) for k, v, keep in values if keep] == [('label', 'ok'), ('a[0]', 3)]
    assert sum(not keep for _, _, keep in values) == 2


@pytest.mark.parametrize('value', ['x' * 81, 'one two three four five six seven'])
def test_long_text_guard(value):
    with pytest.raises(ValueError, match='text limit'):
        list(assets.flatten({'label': value}))


def test_unknown_role_and_missing_file(monkeypatch):
    source = {'roles': {'unexpected': 'x'}}
    monkeypatch.setattr(Path, 'read_text', lambda *a, **k: json.dumps(source))
    with pytest.raises(ValueError, match='unknown role'):
        assets.build(Path('config.yaml'))
    source['roles'] = {'gate_g1': 'missing.json'}
    monkeypatch.setattr(Path, 'is_file', lambda *a: False)
    with pytest.raises(ValueError, match='missing'):
        assets.build(Path('config.yaml'))


def test_csv_role(monkeypatch):
    data = 'label,score,text\na,1,private\nb,2,private\n'
    monkeypatch.setattr(Path, 'open', lambda *a, **k: io.StringIO(data))
    rows, dropped = assets.csv_rows(Path('unused'))
    assert rows == [('[0].label', 'a'), ('[0].score', 1.0), ('[1].label', 'b'), ('[1].score', 2.0)]
    assert dropped == 1


def test_truncation(monkeypatch):
    monkeypatch.setattr(Path, 'read_text', lambda *a, **k: '{"roles":{"gate_g1":"x"}}')
    monkeypatch.setattr(Path, 'is_file', lambda *a: True)
    monkeypatch.setattr(assets, 'json_rows', lambda path: ([(str(i), i) for i in range(2002)], 0))
    result = assets.build(Path('config.yaml'))['gate_g1']
    assert len(result['rows']) == 2000
    assert result['omitted'] == 2
