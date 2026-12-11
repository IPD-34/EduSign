import pytest
from eval.term_accuracy import hit, tokens


def test_matching():
    assert tokens('ÀA1-B2') == ['a1', 'b2']
    assert hit('A1 B2ES', 'a1 b2')
    assert hit('A1 B2S', 'a1 b2')
    assert not hit('A1S B2', 'a1 b2')
    assert not hit('A1 X1 B2', 'a1 b2')
    with pytest.raises(ValueError):
        hit('a1', 'À')


def test_target_hit_and_other_term_false_positive():
    from eval.term_accuracy import false_positive_count
    terms = {'term_a': 'term_a', 'term_b': 'term_b'}
    # The target appears once, and the one other term is one false positive.
    assert hit('term_a term_b', terms['term_a']) is True
    assert false_positive_count('term_a term_b', 'term_a', terms) == 1


def test_false_positive_count_three_rows_three_terms():
    from eval.term_accuracy import false_positive_count
    terms = {'term_a': 'term_a', 'term_b': 'term_b', 'term_c': 'term_c'}
    rows = [('term_a', 'term_a term_b'), ('term_b', 'term_b term_c'), ('term_c', 'term_c')]
    count = sum(false_positive_count(hyp, target, terms) for target, hyp in rows)
    # Two non-target hits divided by 3 rows * (3 terms - 1) = 2/6.
    assert count == 2
    assert count / (len(rows) * (len(terms) - 1)) == 1 / 3
