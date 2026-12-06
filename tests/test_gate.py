import numpy as np
import pytest

from core.gate import gate


def test_accept_at_threshold_does_not_call_matcher(capsys, caplog):
    calls = []
    confidence = np.float64(0.5)
    result = gate(101, confidence, 0.5, lambda: calls.append(1))
    assert result == dict(action='accept', text=101, confidence=confidence, term=None)
    assert result['confidence'] is confidence and calls == []
    captured = capsys.readouterr()
    assert captured.out == captured.err == caplog.text == ''


def test_low_confidence_calls_matcher_once_without_arguments():
    calls = []
    def match(*args, **kwargs):
        calls.append((args, kwargs))
        return 'ID_7'
    result = gate(102, 0.2, 0.5, match)
    assert result == dict(action='c1_match', text=102, confidence=0.2, term='ID_7')
    assert calls == [((), {})] and set(result) == {'action', 'text', 'confidence', 'term'}


@pytest.mark.parametrize('matched', [None, '', 0, 7])
def test_empty_or_non_string_match_clarifies(matched):
    result = gate(103, 0.2, 0.5, lambda: matched)
    assert result == dict(action='clarify', text=103, confidence=0.2, term=None)


def test_absent_matcher_clarifies_and_preserves_payload():
    identifier = 104
    result = gate(identifier, -2, -1)
    assert result == dict(action='clarify', text=identifier, confidence=-2, term=None)


@pytest.mark.parametrize('confidence,threshold', [(float('nan'), 0), (float('inf'), 0),
    (-float('inf'), 0), (0, float('nan')), (0, float('inf')), (0, -float('inf')), (None, 0), (0, None)])
def test_non_finite_numbers_raise_before_matcher(confidence, threshold):
    calls = []
    with pytest.raises(ValueError):
        gate(105, confidence, threshold, lambda: calls.append(1))
    assert calls == []
