import csv
import hashlib
import os
from pathlib import Path

import pytest
from scripts import build_pose_dataset as builder


@pytest.fixture
def case(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    for name, data in [('clip_1', b'x1'), ('clip_2', b'x2'), ('extra_1', b'extra')]:
        (source / (name + '.pkl')).write_bytes(data)
    manifest = tmp_path / 'ids.csv'
    def write(ids, path=manifest):
        with path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.writer(fh)
            writer.writerow(['clip_id'])
            writer.writerows([cid] for cid in ids)
    write(['clip_1', 'clip_2', 'clip_3'])
    out = tmp_path / 'out'
    def args(*extra):
        return ['--manifest', str(manifest), '--poses', str(source), '--out', str(out), *extra]
    return source, out, write, args, tmp_path


def test_missing_refuses_without_output(case, capsys):
    _, out, _, args, _ = case
    # Three manifest IDs minus two present IDs leaves one missing.
    assert builder.main(args()) == 1
    assert not out.exists()
    assert capsys.readouterr().out == 'missing=1\n'


def test_allow_missing_copies_present(case, capsys):
    _, out, _, args, _ = case
    # Three manifest IDs minus two present IDs leaves exactly clip_3 missing.
    assert builder.main(args('--allow-missing')) == 0
    assert (out / 'missing_ids.txt').read_text() == 'clip_3\n'
    assert 'copied=2' in capsys.readouterr().out
    # Sorted copied IDs use one newline between IDs and no trailing newline.
    copied_hash = hashlib.sha256(b'clip_1\nclip_2').hexdigest()
    # Sorted manifest IDs use one newline between IDs and no trailing newline.
    manifest_hash = hashlib.sha256(b'clip_1\nclip_2\nclip_3').hexdigest()
    assert (out / 'ids.sha256').read_text() == copied_hash + '\n'
    assert (out / 'manifest_ids.sha256').read_text() == manifest_hash + '\n'


def test_forbidden_and_duplicate(case):
    _, out, write, args, root = case
    write(['clip_1', 'clip_2'])
    forbidden = root / 'forbid.csv'
    write(['clip_2'], forbidden)
    # One shared ID causes refusal before creating output.
    assert builder.main(args('--forbid-manifest', str(forbidden))) == 1
    assert not out.exists()
    write(['clip_1', 'clip_1'])
    # Two equal rows contain one duplicate ID.
    assert builder.main(args()) == 1
    assert not out.exists()


def test_refuses_output_locations(case):
    source, out, write, args, _ = case
    write(['clip_1', 'clip_2'])
    argv = args()
    argv[argv.index('--out') + 1] = str(Path(builder.__file__).resolve().parents[1] / 'forbidden')
    # One repository-internal output is rejected.
    assert builder.main(argv) == 1
    argv[argv.index('--out') + 1] = str(source / 'nested')
    # One source-internal output is rejected.
    assert builder.main(argv) == 1
    out.mkdir()
    (out / 'existing').write_bytes(b'x')
    # A pre-existing output with one file is rejected.
    assert builder.main(args()) == 1


def test_copy_hashes_and_no_source_listing(case, monkeypatch, capsys):
    source, out, write, args, _ = case
    write(['clip_2', 'clip_1'])
    def forbidden(*a, **k):
        raise AssertionError('directory listing forbidden')
    with monkeypatch.context() as m:
        for name in ('iterdir', 'glob', 'rglob'):
            m.setattr(Path, name, forbidden)
        m.setattr(os, 'listdir', forbidden)
        # Both manifest IDs exist, so two files are copied successfully.
        assert builder.main(args()) == 0
    assert not (out / 'extra_1.pkl').exists()
    # Sorted ids are clip_1 then clip_2; each digest is SHA-256 of the two input bytes.
    expected = ''.join(hashlib.sha256(data).hexdigest() + '  ' + name + '.pkl\n'
                       for name, data in [('clip_1', b'x1'), ('clip_2', b'x2')])
    assert (out / 'files.sha256').read_text() == expected
    # Sorted IDs joined by one newline have exactly the bytes below.
    checksum = hashlib.sha256(b'clip_1\nclip_2').hexdigest()
    assert (out / 'ids.sha256').read_text() == checksum + '\n'
    assert 'copied=2' in capsys.readouterr().out
