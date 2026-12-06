import csv
import json

import numpy as np
import pytest

from eval import c4_eval as c4

CONFIDENCES = [0.4, 0.9, 0.7, 0.7, 0.1]
SCORES = [90, 20, 80, 30, 100]


def test_hand_calculated_five_clip_curve_with_stable_ties():
    # Stable confidence order: indices [1,2,3,0,4]. For cutoff 50, success bits
    # are [0,1,0,1,1]. Prefix failures are [1,1,2,2,2], so risks are
    # [1,1/2,2/3,1/2,2/5]; coverage=[1/5,2/5,3/5,4/5,1].
    # AURC=(1+1/2+2/3+1/2+2/5)/5=46/75.
    coverage, risk = c4.risk_coverage(CONFIDENCES, SCORES, 50)
    assert isinstance(coverage, list) and isinstance(risk, list)
    assert coverage == pytest.approx([1 / 5, 2 / 5, 3 / 5, 4 / 5, 1])
    assert risk == pytest.approx([1, 1 / 2, 2 / 3, 1 / 2, 2 / 5])
    assert np.mean(risk) == pytest.approx(46 / 75)


@pytest.mark.parametrize('target,expected', [(0.01, 0.9), (0.2, 0.9), (0.4, 0.7),
                                           (0.6, 0.7), (0.8, 0.4), (1, 0.1)])
def test_threshold_for_explicit_target_including_ties(target, expected):
    threshold = c4.threshold_for_coverage(CONFIDENCES, target)
    assert threshold == expected
    assert np.mean(np.array(CONFIDENCES) >= threshold) >= target
    assert np.mean(np.array(CONFIDENCES) >= np.nextafter(threshold, np.inf)) < target


def test_threshold_boundary_does_not_round_up_the_rank():
    # 7/100 meets 0.07, even though float multiplication 100*0.07 exceeds 7.
    assert c4.threshold_for_coverage(list(range(100)), 0.07) == 93


def test_trigger_rate_is_strictly_below_threshold():
    assert c4.trigger_rate(CONFIDENCES, 0.7) == 2 / 5
    assert c4.trigger_rate(CONFIDENCES, 0.0) == 0
    assert c4.trigger_rate(CONFIDENCES, 1.0) == 1


def test_score_at_cutoff_is_success():
    assert c4.risk_coverage([1, 0.5], [50, 49], 50) == ([0.5, 1.0], [0.0, 0.5])


@pytest.mark.parametrize('confidences,scores,cutoff', [([], [], 50), ([0.1], [], 50),
    ([0.1, 0.2], [1], 50), ([float('nan')], [1], 50), ([float('inf')], [1], 50),
    ([0.1], [float('nan')], 50), ([0.1], [float('inf')], 50), ([0.1], [-1], 50),
    ([0.1], [101], 50), ([0.1], [1], -1), ([0.1], [1], 101),
    ([0.1], [1], float('nan')), ([0.1], [1], float('inf')), ([[0.1]], [1], 50)])
def test_invalid_curve_inputs_raise(confidences, scores, cutoff):
    with pytest.raises(ValueError):
        c4.risk_coverage(confidences, scores, cutoff)


@pytest.mark.parametrize('target', [0, -0.1, 1.1, float('nan'), float('inf')])
def test_undefined_or_unattainable_target_raises(target):
    with pytest.raises(ValueError):
        c4.threshold_for_coverage(CONFIDENCES, target)


@pytest.mark.parametrize('function,args', [(c4.threshold_for_coverage, ([], 0.5)),
    (c4.threshold_for_coverage, ([float('nan')], 0.5)), (c4.trigger_rate, ([], 0.5)),
    (c4.trigger_rate, ([float('inf')], 0.5)), (c4.trigger_rate, ([0.5], float('nan'))),
    (c4.trigger_rate, ([0.5], float('inf')))])
def test_empty_and_non_finite_helpers_raise(function, args):
    with pytest.raises(ValueError):
        function(*args)


def write_csv(path, rows, header=('clip_id', 'system', 'confidence', 'score')):
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def test_csv_text_column_is_rejected(tmp_path):
    source = tmp_path / 'ids.csv'
    write_csv(source, [(101, 'real', 0.9, 90, 0)], header=('clip_id', 'system', 'confidence', 'score', 'text'))
    with pytest.raises(ValueError, match='exactly'):
        c4.read_numeric_csv(source)


@pytest.mark.parametrize('rows', [[], [(101, 'real', 0.5, float('inf'))],
    [(101, 'real', float('nan'), 50)], [(101, 'real', 0.5, 101)],
    [(101, 'real', 0.5)], [(101, 'real', 0.5, 50, 1)], [(101, 'real', 0.5, '')]])
def test_invalid_numeric_csv_raises(tmp_path, rows):
    source = tmp_path / 'ids.csv'
    write_csv(source, rows)
    with pytest.raises(ValueError):
        c4.read_numeric_csv(source)


@pytest.mark.parametrize('with_threshold', [False, True])
def test_cli_end_to_end_is_numeric_only(tmp_path, with_threshold, capsys):
    source, output = tmp_path / 'ids.csv', tmp_path / 'metrics.json'
    rows = [(100 + i, 'real', c, s) for i, (c, s) in enumerate(zip(CONFIDENCES, SCORES))]
    rows += [(201, 'zeroed', 0.1, 0), (202, 'zeroed', 0.7, 20),
             (301, 'shuffled', 0.8, 10), (302, 'shuffled', 0.2, 0)]
    write_csv(source, rows)
    args = ['--input', str(source), '--cutoff', '50', '--out', str(output)]
    if with_threshold:
        args += ['--threshold', '0.7']
    assert c4.main(args) == 0
    report = json.loads(output.read_text())
    assert report['real']['n_clips'] == 5
    assert report['real']['aurc'] == pytest.approx(46 / 75)
    assert report['real']['risk'] == pytest.approx([1, 1 / 2, 2 / 3, 1 / 2, 2 / 5])
    if with_threshold:
        assert report['trigger_rate'] == {'real': 2 / 5, 'zeroed': 1 / 2, 'shuffled': 1 / 2}
    else:
        assert 'trigger_rate' not in report
    def numeric_leaves(value):
        if isinstance(value, dict):
            return all(numeric_leaves(v) for v in value.values())
        if isinstance(value, list):
            return all(numeric_leaves(v) for v in value)
        return isinstance(value, (int, float))
    assert numeric_leaves(report) and capsys.readouterr().out == ''


def test_cli_requires_cutoff_and_real_rows(tmp_path):
    source, output = tmp_path / 'ids.csv', tmp_path / 'metrics.json'
    write_csv(source, [(101, 'zeroed', 0.5, 10)])
    with pytest.raises(SystemExit):
        c4.main(['--input', str(source), '--out', str(output)])
    with pytest.raises(ValueError, match='real-system'):
        c4.main(['--input', str(source), '--cutoff', '50', '--out', str(output)])
    assert not output.exists()
