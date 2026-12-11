"""Paired clip and term bootstrap for the C1 gate."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def calculate(hits, test, confirm, train, min_delta_points=10.0, alpha=0.05, seed=42, resamples=1000):
    if not test or resamples < 1:
        raise ValueError('test clips and resamples must be nonempty')
    for col in ('clip_id', 'article_id'):
        if {r[col] for r in confirm} & {r[col] for r in test}:
            raise ValueError('confirmation overlaps test')
        if {r[col] for r in test} & {r[col] for r in train}:
            raise ValueError('test overlaps training')
    ids = [r['clip_id'] for r in test]
    pairs = [(r['clip_id'], r['term_id']) for r in test]
    if len(pairs) != len(set(pairs)):
        raise ValueError('duplicate test clip and term')
    expected = set(pairs)
    expected_clips = set(ids)
    unique_clips = list(dict.fromkeys(ids))
    clip_indices = [[i for i, cid in enumerate(ids) if cid == clip] for clip in unique_clips]
    conditions = {}
    for row in hits:
        condition = row['condition']
        if row['clip_id'] not in expected_clips:
            raise ValueError('unexpected hit clip')
        group = conditions.setdefault(condition, {})
        matching = [pair for pair in pairs if pair[0] == row['clip_id']]
        if 'term_id' not in row and len(matching) != 1:
            raise ValueError('term_id required for multi-term clip')
        pair = (row['clip_id'], row['term_id']) if 'term_id' in row else matching[0]
        if pair in group:
            raise ValueError('duplicate hit clip and term')
        if row['hit'] not in ('0', '1', 0, 1):
            raise ValueError('hit must be binary')
        group[pair] = int(row['hit'])
    if not {'adapter_only', 'c1'} <= set(conditions):
        raise ValueError('missing gate condition')
    if any(set(group) != expected for group in conditions.values()):
        raise ValueError('missing hit clip')
    arrays = {name: np.asarray([group[pair] for pair in pairs]) for name, group in conditions.items()}
    terms = sorted({row['term_id'] for row in test})
    term_indices = [[i for i, row in enumerate(test) if row['term_id'] == term] for term in terms]
    output = {'accuracy': {name: float(np.mean(a)) for name, a in arrays.items()},
              'comparisons': {}, 'per_term': []}
    for term, indices in zip(terms, term_indices):
        output['per_term'].append({'term_id': term, 'n_clips': len(indices),
                                   'hits': {name: int(a[indices].sum()) for name, a in arrays.items()}})
    for b, a in (('c1', 'adapter_only'), ('c1', 'all_terms'), ('c1', 'random_bank'), ('oracle', 'adapter_only')):
        if b not in arrays or a not in arrays:
            continue
        delta = arrays[b] - arrays[a]
        indices = np.random.default_rng(seed).integers(0, len(unique_clips), size=(resamples, len(unique_clips)))
        clip = np.asarray([delta[np.concatenate([clip_indices[i] for i in draw])].mean() * 100
                           for draw in indices])
        draws = np.random.default_rng(seed).integers(0, len(terms), size=(resamples, len(terms)))
        term_scores = [float(np.mean(delta[np.concatenate([term_indices[i] for i in draw])]) * 100)
                       for draw in draws]
        def summary(values):
            low, high = np.percentile(values, [2.5, 97.5])
            return {'mean_delta': float(np.mean(values)), 'ci_low': float(low), 'ci_high': float(high),
                    'p_value': float(np.mean(np.asarray(values) <= 0))}
        output['comparisons'][b + '_minus_' + a] = {'clips': summary(clip), 'terms': summary(term_scores)}
    gate = output['comparisons']['c1_minus_adapter_only']['clips']
    output['pass'] = gate['mean_delta'] >= min_delta_points and gate['p_value'] < alpha
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('hits', 'test-clips', 'confirm-clips', 'train-manifest', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--min-delta-points', type=float, default=10.0)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resamples', type=int, default=1000)
    args = parser.parse_args(argv)
    result = calculate(read_csv(args.hits), read_csv(args.test_clips), read_csv(args.confirm_clips),
                       read_csv(args.train_manifest), args.min_delta_points, args.alpha, args.seed, args.resamples)
    result['arguments'] = vars(args)
    Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not result['pass']:
        print('NEGATIVE RESULT')
    return result


if __name__ == '__main__':
    main()
