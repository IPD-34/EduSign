from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_kaggle_folder as builder


def repo_fixture(root):
    for name in builder.REQUIRED:
        path = root / name
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('clip_id,article_id,signer_id,split\n' if path.suffix == '.csv' else '# fixture\n')
        else:
            path.mkdir(parents=True, exist_ok=True)


def test_build_excludes_and_replaces_old_build(tmp_path):
    repo_fixture(tmp_path)
    for name in builder.EXCLUDED - {'kaggle_build'}:
        path = tmp_path / name
        path.mkdir(exist_ok=True)
        (path / 'excluded.txt').write_text('fixture')
    (tmp_path / 'env_pose/extra.txt').write_text('fixture')
    (tmp_path / 'fake.pkl').write_bytes(b'FAKE')
    old = tmp_path / 'kaggle_build/old.txt'
    old.parent.mkdir()
    old.write_text('fixture')
    result = builder.build(tmp_path)
    assert not result['errors'] and result['file_count'] > 0
    out = tmp_path / 'kaggle_build/edusign_kaggle'
    assert not old.exists() and not (out / 'fake.pkl').exists()
    assert sorted(p.name for p in (out / 'env_pose').iterdir()) == ['pyproject.toml', 'uv.lock']
    assert builder.main(['--repo', str(tmp_path)]) == 0


def test_verify_rejects_forbidden_csv_and_missing_required(tmp_path):
    (tmp_path / 'x.pt').write_bytes(b'FAKE')
    (tmp_path / 'x.csv').write_text('clip_id,Hypothesis\n')
    errors = builder.verify(tmp_path)['errors']
    assert any('forbidden extension' in e for e in errors)
    assert any('text-like CSV' in e for e in errors)
    assert any('missing required' in e for e in errors)


def test_verify_rejects_large_file_without_writing_one(tmp_path, monkeypatch):
    path = tmp_path / 'large.txt'
    path.write_text('fixture')
    original = Path.stat
    monkeypatch.setattr(Path, 'stat', lambda p, **k: SimpleNamespace(st_size=5_000_001, st_mode=original(p, **k).st_mode)
                        if p == path else original(p, **k))
    assert any('over 5 MB' in e for e in builder.verify(tmp_path)['errors'])


def test_allowlisted_boolean_columns_pass(tmp_path):
    repo_fixture(tmp_path)
    (tmp_path / 'manifests/edge_text_flags.csv').write_text(
        'clip_id,long_sentence,short_sentence\n'
        'c0,True,False\nc1,0,1\nc2,true,false\nc3,TRUE,fAlSe\n')
    assert not builder.verify(tmp_path)['errors']


@pytest.mark.parametrize('value', ['SYNTHETIC_PLACEHOLDER_' * 20, '', '2', ' true '])
def test_allowlisted_column_rejects_non_boolean_values(tmp_path, value):
    repo_fixture(tmp_path)
    (tmp_path / 'manifests/edge_text_flags.csv').write_text(
        f'clip_id,long_sentence,short_sentence\nc0,{value},True\n')
    assert any('text-like CSV' in e for e in builder.verify(tmp_path)['errors'])


@pytest.mark.parametrize('name,column', [('other.csv', 'long_sentence'),
                                       ('edge_text_flags.csv', 'reference')])
def test_flagged_columns_outside_allowlist_fail(tmp_path, name, column):
    repo_fixture(tmp_path)
    (tmp_path / 'manifests' / name).write_text(f'clip_id,{column}\nc0,True\n')
    assert any('text-like CSV' in e for e in builder.verify(tmp_path)['errors'])


def test_duplicate_allowlisted_headers_cannot_hide_non_boolean_values(tmp_path):
    repo_fixture(tmp_path)
    (tmp_path / 'manifests/edge_text_flags.csv').write_text(
        'clip_id,long_sentence,long_sentence\nc0,SYNTHETIC_PLACEHOLDER,True\n')
    assert any('text-like CSV' in e for e in builder.verify(tmp_path)['errors'])
