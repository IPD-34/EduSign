import numpy as np
import pytest
from core.c1_match import TermBank


def test_bank(tmp_path):
    bank = TermBank()
    bank.add('term_b', [1, 0])
    bank.add('term_a', [1, 0])
    bank.add('term_a', [0, 1])
    # Dot([1,0],[1,0]) = 1; the alphabetically first tied id is term_a.
    assert bank.scores([1, 0]) == {'term_a': 1.0, 'term_b': 1.0}
    assert bank.best([1, 0]) == ('term_a', 1.0)
    assert bank.match([1, 0], 1.0) == ('term_a', 1.0)
    # Maximum dot 1 is below 1.1.
    assert bank.match([1, 0], 1.1) is None
    assert bank.with_shuffled_terms(42)._ids == bank.with_shuffled_terms(42)._ids
    assert bank._ids == ['term_b', 'term_a', 'term_a']
    prefix = tmp_path / 'bank'
    bank.save(prefix)
    assert TermBank.load(prefix).scores([1, 0]) == bank.scores([1, 0])


def test_validation():
    bank = TermBank()
    assert bank.best([1, 0]) is None
    for term, vec in [('', [1, 0]), (None, [1, 0]), ('a', [0, 0]), ('a', [[1]]), ('a', [np.nan])]:
        with pytest.raises(ValueError):
            bank.add(term, vec)
    bank.add('a', [1, 0])
    with pytest.raises(ValueError):
        bank.scores([1, 0, 0])
    with pytest.raises(ValueError):
        bank.match([1, 0], float('nan'))
    with pytest.raises(ValueError):
        bank.match([1, 0], 1)
    with pytest.raises(ValueError):
        bank.scores(['x'])


def test_invalid_saved_shape(tmp_path):
    prefix = tmp_path / 'bank'
    bank = TermBank()
    bank.add('term_a', [1, 0])
    bank.save(prefix)
    (tmp_path / 'bank.json').write_text('{"term_ids":["term_a"],"dimension":3,"entry_count":1}')
    with pytest.raises(ValueError):
        TermBank.load(prefix)


def test_highest_and_seed_variation():
    bank = TermBank()
    for name, vector in [('term_a', [1, 0]), ('term_b', [0, 1]), ('term_c', [-1, 0]), ('term_d', [0, -1])]:
        bank.add(name, vector)
    # Dot products with [1,0] are 1, 0, -1 and 0, respectively.
    assert bank.best([1, 0]) == ('term_a', 1.0)
    assert bank.scores([1, 0]) == {'term_a': 1.0, 'term_b': 0.0, 'term_c': -1.0, 'term_d': 0.0}
    original = bank._ids.copy()
    assert bank.with_shuffled_terms(42)._ids == bank.with_shuffled_terms(42)._ids
    assert bank.with_shuffled_terms(42)._ids != bank.with_shuffled_terms(7)._ids
    assert bank._ids == original
