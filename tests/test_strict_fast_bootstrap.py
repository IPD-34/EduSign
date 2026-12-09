"""Synthetic equivalence and timing for cached strict-report bootstrap."""
import time

import numpy as np
import pytest

pytest.importorskip('rouge_score', reason='not installed in .venv-eval')

from eval import bootstrap, metrics
from eval.fast_bootstrap import CachedScores
from eval.strict_report import balanced_metric


def test_fast_bootstrap_matches_reference_and_timing():
    refs = ['one two three four', 'red green blue yellow', 'small blue circle moves',
            'a short example here', 'hands move over head', 'winter rain falls slowly']
    a = ['one two three four', 'red green blue', 'small circle moves',
         'a short example', 'hands over head', 'winter rain falls']
    b = ['one two three', 'red green blue yellow', 'small blue circle moves',
         'a short sample here', 'hands move over head', 'winter rain']
    signers = ['A', 'A', 'A', 'B', 'B', 'B']
    cached = CachedScores({'a': a, 'b': b}, refs)
    for key, fn in metrics.METRICS.items():
        for strata in (None, signers):
            if strata:
                ta, tb = list(zip(a, strata)), list(zip(b, strata))
                reference_fn = lambda h, r: balanced_metric(h, r, fn)
            else:
                ta, tb, reference_fn = a, b, fn
            expected = bootstrap.bootstrap_ci(ta, refs, reference_fn, seed=42, strata=strata)
            actual = cached.interval('a', key, seed=42, strata=strata)
            expected_pair = bootstrap.paired_bootstrap(ta, tb, refs, reference_fn, seed=42, strata=strata)
            actual_pair = cached.paired('a', 'b', key, seed=42, strata=strata)
            for name, value in expected.items():
                assert actual[name] == pytest.approx(value, abs=1e-10)
            for name, value in expected_pair.items():
                assert actual_pair[name] == pytest.approx(value, abs=1e-10)
            assert actual_pair['p_value'] == expected_pair['p_value']
    start = time.perf_counter()
    big_refs = (refs * 94)[:561]
    big_hyps = (a * 94)[:561]
    big = CachedScores({'a': big_hyps}, big_refs)
    for metric in metrics.METRICS:
        big.interval('a', metric, seed=42, n_resamples=50)
    print(f'561 clips, one system, 50 resamples, all metrics including precompute: {time.perf_counter() - start:.6f} seconds', flush=True)
