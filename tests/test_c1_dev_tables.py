from eval.c1_dev_tables import threshold_table, bias_table, main
import pytest


def test_tables_and_cli(tmp_path, capsys):
    rows = [{'term_id': 'a', 'matched_term_id': 'a', 'cosine': '0.9', 'bias': '2', 'hit': '1'},
            {'term_id': 'b', 'matched_term_id': 'a', 'cosine': '0.5', 'bias': '2', 'hit': '0'}]
    # At 0.5: 2/2 matched, 1/2 correct, recall 1/2. At 1: none.
    assert threshold_table(rows, [0.5, 1.0]) == [
        {'threshold': 0.5, 'n_matched': 2, 'match_rate': 1.0, 'precision': 0.5, 'recall': 0.5},
        {'threshold': 1.0, 'n_matched': 0, 'match_rate': 0.0, 'precision': None, 'recall': 0.0}]
    # One hit among two rows gives 1/2.
    assert bias_table(rows) == [{'bias': '2', 'accuracy': 0.5}]
    file = tmp_path / 'in.csv'
    file.write_text('term_id,matched_term_id,cosine,bias,hit\na,a,0.9,2,1\n')
    main([str(file), '--threshold', '0.5'])
    assert 'thresholds' in capsys.readouterr().out


def test_empty():
    with pytest.raises(ValueError):
        threshold_table([], [0.5])


def test_selection_maximizes_accuracy_minus_false_positive_rate(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    def evaluate(setting):
        return ((0.9, 0.4) if setting['bias'] == 1 else (0.8, 0.1))
    choices, _ = select_settings(dev, ['term_a'], [1, 2], [0.5], evaluate, tmp_path / 'choice.json', lambda: [])
    # 0.8 - 0.1 = 0.7 exceeds 0.9 - 0.4 = 0.5 for both conditions.
    assert choices['c1']['bias'] == choices['all_terms']['bias'] == 2


def test_selection_ties_use_smaller_bias_then_threshold(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    choices, _ = select_settings(dev, ['term_a'], [2, 1], [0.8, 0.5], lambda s: (1, 0), tmp_path / 'choice.json', lambda: [])
    # All scores are 1 - 0 = 1, so the minima are bias 1 and threshold 0.5.
    assert choices['c1'] == {'condition': 'c1', 'bias': 1, 'threshold': 0.5}
    assert choices['all_terms'] == {'condition': 'all_terms', 'bias': 1}


def test_selection_rejects_non_dev_id(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    with pytest.raises(ValueError):
        select_settings(dev, ['term_b'], [1], [0.5], lambda s: (1, 0), tmp_path / 'choice.json', lambda: [])
    # Zero selections are written when the supplied term is outside the dev set.
    assert not (tmp_path / 'choice.json').exists()


def test_selection_file_precedes_test_reader(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    path = tmp_path / 'choice.json'
    events = []
    def evaluate(setting):
        events.append('evaluate')
        return 1, 0
    def reader():
        events.append('reader')
        assert path.is_file()
        return []
    select_settings(dev, ['term_a'], [1], [0.5], evaluate, path, reader)
    # Two condition evaluations precede the one reader call.
    assert events == ['evaluate', 'evaluate', 'reader']


def test_both_conditions_use_supplied_grids(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    seen = []
    def evaluate(setting):
        seen.append(setting.copy())
        return setting['bias'], 0
    choices, _ = select_settings(dev, ['term_a'], [1, 2], [0.5, 0.8], evaluate, tmp_path / 'choice.json', lambda: [])
    # Four C1 combinations plus two all-terms biases = six evaluations.
    assert len(seen) == 6
    assert choices['c1']['bias'] == choices['all_terms']['bias'] == 2
    assert {s['threshold'] for s in seen if s['condition'] == 'c1'} == {0.5, 0.8}


def test_changing_bias_grid_changes_selection(tmp_path):
    from eval.run_c1 import select_settings
    dev = tmp_path / 'dev.csv'
    dev.write_text('term_id\nterm_a\n')
    def choose(grid):
        return select_settings(dev, ['term_a'], grid, [0.5], lambda s: (s['bias'], 0), tmp_path / 'choice.json', lambda: [])[0]
    # Maximizing the bias-based fixture score picks 2 from [1, 2] and 3 from [1, 3].
    assert choose([1, 2])['c1']['bias'] == 2
    assert choose([1, 3])['c1']['bias'] == 3
