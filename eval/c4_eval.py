"""Risk/coverage from IDs and precomputed numeric confidences/chrF scores only."""
import argparse
import csv
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np


def _vector(values):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('expected finite one-dimensional numbers') from None
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError('expected non-empty finite one-dimensional numbers')
    return array


def _scalar(value):
    if not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError('expected a finite number')
    return float(value)


def risk_coverage(confidences, scores, cutoff):
    confidences, scores = _vector(confidences), _vector(scores)
    cutoff = _scalar(cutoff)
    if len(confidences) != len(scores):
        raise ValueError('confidences and scores must have matching lengths')
    if np.any((scores < 0) | (scores > 100)) or not 0 <= cutoff <= 100:
        raise ValueError('scores and cutoff must be in 0..100')
    order = np.argsort(-confidences, kind='stable')
    k = np.arange(1, len(confidences) + 1, dtype=np.float64)
    coverage = k / len(confidences)
    risk = 1 - np.cumsum(scores[order] >= cutoff) / k
    return coverage.tolist(), risk.tolist()


def threshold_for_coverage(confidences, target_coverage):
    confidences = _vector(confidences)
    target = _scalar(target_coverage)
    if not 0 < target <= 1:
        raise ValueError('target_coverage must be in (0,1]; otherwise no largest finite threshold exists')
    for k, threshold in enumerate(np.sort(confidences)[::-1], start=1):
        if k / len(confidences) >= target:
            return float(threshold)


def trigger_rate(confidences, threshold):
    return float(np.mean(_vector(confidences) < _scalar(threshold)))


def read_numeric_csv(path):
    fields = {'clip_id', 'system', 'confidence', 'score'}
    systems = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if len(reader.fieldnames or []) != 4 or set(reader.fieldnames or []) != fields:
            raise ValueError('CSV must have exactly clip_id, system, confidence, score columns')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('CSV rows must have exactly four values')
            if not row['clip_id'] or row['system'] not in ('real', 'zeroed', 'shuffled'):
                raise ValueError('CSV requires clip IDs and real/zeroed/shuffled systems')
            try:
                confidence, score = float(row['confidence']), float(row['score'])
            except (ValueError, OverflowError):
                raise ValueError('CSV confidence and score must be finite numbers') from None
            if not math.isfinite(confidence) or not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError('CSV requires finite numbers and scores in 0..100')
            confs, scores = systems.setdefault(row['system'], ([], []))
            confs.append(confidence)
            scores.append(score)
    if not systems:
        raise ValueError('CSV input must not be empty')
    return systems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--cutoff', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    systems = read_numeric_csv(args.input)
    if 'real' not in systems:
        raise ValueError('real-system rows are required for the risk-coverage curve')
    confs, scores = systems['real']
    coverage, risk = risk_coverage(confs, scores, args.cutoff)
    result = {'real': {'n_clips': len(confs), 'coverage': coverage, 'risk': risk,
                       'aurc': float(np.mean(risk))}}
    if args.threshold is not None:
        result['trigger_rate'] = {system: trigger_rate(values[0], args.threshold)
                                  for system, values in systems.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
