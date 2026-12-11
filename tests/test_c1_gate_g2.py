import csv
import pytest
from eval.gate_g2 import calculate, main


def inputs():
    test = [{'clip_id': 'clip_1', 'article_id': 'article_1', 'term_id': 'term_a', 'role': 'test'},
            {'clip_id': 'clip_2', 'article_id': 'article_2', 'term_id': 'term_b', 'role': 'test'}]
    hits = [{'clip_id': r['clip_id'], 'condition': condition, 'hit': value}
            for r in test for condition, value in [('adapter_only', 0), ('c1', 1)]]
    return hits, test, [], []


def test_gate_and_determinism(capsys, tmp_path):
    hits, test, confirm, train = inputs()
    first = calculate(hits, test, confirm, train)
    # Every paired clip difference is 1, so 100 points and p=0 for all resamples.
    assert first['comparisons']['c1_minus_adapter_only']['clips']['mean_delta'] == 100
    assert first['comparisons']['c1_minus_adapter_only']['clips']['p_value'] == 0
    assert first['pass']
    assert first == calculate(hits, test, confirm, train)
    for row in hits:
        row['hit'] = 0
    # Every difference is 0, hence mean 0 and p=1.
    assert not calculate(hits, test, confirm, train)['pass']
    for name, rows, fields in [('hits', hits, ['clip_id', 'condition', 'hit']),
                                ('test', test, ['clip_id', 'article_id', 'term_id', 'role']),
                                ('confirm', [], ['clip_id', 'article_id', 'term_id', 'role']),
                                ('train', [], ['clip_id', 'article_id'])]:
        with (tmp_path / (name + '.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    main(['--hits', str(tmp_path / 'hits.csv'), '--test-clips', str(tmp_path / 'test.csv'),
          '--confirm-clips', str(tmp_path / 'confirm.csv'), '--train-manifest', str(tmp_path / 'train.csv'),
          '--out', str(tmp_path / 'out.json')])
    assert capsys.readouterr().out.strip() == 'NEGATIVE RESULT'


def test_guards():
    hits, test, _, _ = inputs()
    with pytest.raises(ValueError):
        calculate(hits, test, [test[0]], [])
    with pytest.raises(ValueError):
        calculate(hits, test, [], [test[0]])
    with pytest.raises(ValueError):
        calculate(hits[:-1], test, [], [])
    with pytest.raises(ValueError):
        calculate(hits + [hits[0]], test, [], [])
    with pytest.raises(ValueError):
        calculate([h for h in hits if h['condition'] != 'c1'], test, [], [])
    with pytest.raises(ValueError):
        calculate([h for h in hits if h['condition'] != 'adapter_only'], test, [], [])
    with pytest.raises(ValueError):
        calculate(hits, test, [{'clip_id': 'clip_x', 'article_id': 'article_1'}], [])
    with pytest.raises(ValueError):
        calculate(hits, test, [], [{'clip_id': 'clip_x', 'article_id': 'article_1'}])
    with pytest.raises(ValueError):
        calculate(hits + [{'clip_id': 'clip_x', 'condition': 'c1', 'hit': 0}], test, [], [])
    with pytest.raises(ValueError):
        calculate([dict(hits[0], hit=2)] + hits[1:], test, [], [])
    with pytest.raises(ValueError):
        calculate(hits, test + [test[0]], [], [])
    with pytest.raises(ValueError):
        calculate([], [], [], [])


def test_multi_term_pairs_and_duplicate_guards():
    test = [{'clip_id': 'clip_1', 'article_id': 'article_1', 'term_id': term}
            for term in ('term_a', 'term_b')]
    hits = [dict(clip_id=row['clip_id'], term_id=row['term_id'], condition=condition, hit=0)
            for row in test for condition in ('adapter_only', 'c1')]
    # Two unique pairs for one clip are accepted; both zero hits give accuracy 0.
    assert calculate(hits, test, [], [], resamples=2)['accuracy']['c1'] == 0
    with pytest.raises(ValueError):
        calculate(hits, test + [test[0]], [], [], resamples=2)
    with pytest.raises(ValueError):
        calculate(hits + [hits[0]], test, [], [], resamples=2)


def test_cluster_bootstrap_row_weighting():
    import numpy as np
    test = [{'clip_id': clip, 'article_id': clip, 'term_id': term}
            for clip, term in [('clip_1', 'term_a'), ('clip_1', 'term_b'), ('clip_2', 'term_a')]]
    hits = [dict(clip_id=row['clip_id'], term_id=row['term_id'], condition=condition,
                 hit=int(condition == 'c1' and row['clip_id'] == 'clip_1'))
            for row in test for condition in ('adapter_only', 'c1')]
    result = calculate(hits, test, [], [], seed=42, resamples=8)
    # Two successful rows out of three give the row-weighted point accuracy 2/3.
    assert result['accuracy']['c1'] == 2 / 3
    draws = np.random.default_rng(42).integers(0, 2, size=(8, 2))
    # Each clip_1 draw adds two successful rows; clip_2 adds one zero row.
    values = [100 * (2 * int((draw == 0).sum())) / (2 * int((draw == 0).sum()) + int((draw == 1).sum())) for draw in draws]
    assert result['comparisons']['c1_minus_adapter_only']['clips']['mean_delta'] == pytest.approx(np.mean(values))


def test_single_row_clips_equal_old_bootstrap():
    import numpy as np
    hits, test, confirm, train = inputs()
    # Paired differences are [1, 1]; every old resample has mean 100 and p 0.
    old = {'mean_delta': 100.0, 'ci_low': 100.0, 'ci_high': 100.0, 'p_value': 0.0}
    result = calculate(hits, test, confirm, train, resamples=8)
    assert result['comparisons']['c1_minus_adapter_only']['clips'] == old
    assert result['comparisons']['c1_minus_adapter_only']['terms'] == old
    assert result['accuracy'] == {'adapter_only': 0.0, 'c1': 1.0}
    assert result['pass'] is True


def test_conditions_require_same_pairs():
    test = [{'clip_id': 'clip_1', 'article_id': 'article_1', 'term_id': term}
            for term in ('term_a', 'term_b')]
    hits = [dict(clip_id=row['clip_id'], term_id=row['term_id'], condition=condition, hit=0)
            for row in test for condition in ('adapter_only', 'c1')]
    # Removing one of two C1 pairs leaves a mismatched condition row set.
    with pytest.raises(ValueError):
        calculate(hits[:-1], test, [], [], resamples=2)


def test_full_output_matches_old_one_row_formula():
    import numpy as np
    hits, test, confirm, train = inputs()
    # Differences [1, 1] have mean and both CI bounds 100, with p=0, for clips and terms.
    old_summary = {'mean_delta': 100.0, 'ci_low': 100.0, 'ci_high': 100.0, 'p_value': 0.0}
    old_output = {'accuracy': {'adapter_only': 0.0, 'c1': 1.0},
                  'comparisons': {'c1_minus_adapter_only': {'clips': old_summary, 'terms': old_summary}},
                  'per_term': [{'term_id': term, 'n_clips': 1, 'hits': {'adapter_only': 0, 'c1': 1}}
                               for term in ('term_a', 'term_b')], 'pass': True}
    assert calculate(hits, test, confirm, train, resamples=8) == old_output
