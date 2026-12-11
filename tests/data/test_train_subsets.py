"""Read-only training-subset and strict-set guards."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "manifests"
SUBSETS = ('train_500', 'train_1k', 'train_2k', 'train_3k')


def load(name):
    path = MAN / f'{name}.csv'
    assert path.exists(), 'missing manifest count: 1'
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def test_subsets_are_contained_in_train():
    train = {row['clip_id'] for row in load('train')}
    for name in SUBSETS:
        missing = len({row['clip_id'] for row in load(name)} - train)
        assert missing == 0, f'{name} clips outside train: {missing}'


def test_subsets_have_unique_clips():
    for name in SUBSETS:
        rows = load(name)
        duplicates = len(rows) - len({row['clip_id'] for row in rows})
        assert duplicates == 0, f'{name} duplicate clip count: {duplicates}'


def test_subsets_are_nested():
    subsets = [{row['clip_id'] for row in load(name)} for name in SUBSETS]
    for i in range(len(subsets) - 1):
        missing = len(subsets[i] - subsets[i + 1])
        assert missing == 0, f'{SUBSETS[i]} clips outside {SUBSETS[i + 1]}: {missing}'


def test_subsets_are_disjoint_from_strict():
    strict = load('strict')
    for name in SUBSETS:
        rows = load(name)
        clips = len({r['clip_id'] for r in rows} & {r['clip_id'] for r in strict})
        articles = len({r['article_id'] for r in rows} & {r['article_id'] for r in strict})
        signers = len({r['signer_id'] for r in rows} & {r['signer_id'] for r in strict})
        assert clips == 0, f'{name} strict clip_id overlap: {clips}'
        assert articles == 0, f'{name} strict article_id overlap: {articles}'
        assert signers == 0, f'{name} strict signer_id overlap: {signers}'


def test_subset_row_counts():
    # Each count is the manifest's defined size, as named by its file.
    for name, expected in zip(SUBSETS, (500, 1000, 2000, 3000)):
        actual = len(load(name))
        assert actual == expected, f'{name} row count: {actual}; expected: {expected}'
