import math

import numpy as np
import pytest

from core.confidence import sentence_confidence


@pytest.mark.parametrize('variant,expected', [
    ('mean_prob', 3 / 8), ('min_prob', 1 / 4),
    ('mean_logprob', (math.log(1 / 2) + math.log(1 / 4)) / 2)])
def test_hand_calculated_variants(variant, expected):
    # Probabilities 1/2 and 1/4: arithmetic mean=3/8, minimum=1/4.
    values = [math.log(1 / 2), math.log(1 / 4)]
    result = sentence_confidence(values, variant)
    assert isinstance(result, float) and result == pytest.approx(expected)
    assert sentence_confidence(np.array(values), variant) == result


@pytest.mark.parametrize('values', [[], [float('nan')], [float('inf')], [-float('inf')],
                                    [2e-9], [[-1, -2]], -1])
def test_invalid_logprob_inputs_raise(values):
    with pytest.raises(ValueError):
        sentence_confidence(values, 'mean_prob')


@pytest.mark.parametrize('variant', [None, 0, 'unknown'])
def test_unknown_variant_raises(variant):
    with pytest.raises(ValueError):
        sentence_confidence([-1], variant)


def test_positive_tolerance_is_not_clipped_or_changed():
    assert sentence_confidence([1e-9], 'mean_logprob') == 1e-9
    assert sentence_confidence([0], 'mean_prob') == 1.0


def test_mean_of_finite_extreme_values_does_not_overflow():
    assert sentence_confidence([-1e308, -1e308], 'mean_logprob') == -1e308
