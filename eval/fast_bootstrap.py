"""Cached per-clip statistics for the existing paired bootstrap scheme."""
import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from rouge_score.rouge_scorer import RougeScorer

from eval import bootstrap


class CachedScores:
    def __init__(self, systems, references, *, indices=None, source=None):
        self.scorers = source.scorers if source else {
            'bleu': BLEU(tokenize='13a', lowercase=False, smooth_method='exp', effective_order=False),
            'chrf': CHRF(char_order=6, word_order=0, beta=2, whitespace=False, eps_smoothing=False)}
        if source:
            self.data = {name: {metric: values[indices] for metric, values in scores.items()}
                         for name, scores in source.data.items()}
        else:
            rouge = RougeScorer(['rougeL'], use_stemmer=False)
            self.data = {}
            for name, hypotheses in systems.items():
                bootstrap._validate(1, hypotheses, references)
                self.data[name] = {
                    key: np.asarray(scorer._extract_corpus_statistics(hypotheses, [references]), dtype=np.int64)
                    for key, scorer in self.scorers.items()}
                self.data[name]['rouge_l'] = np.asarray(
                    [rouge.score(ref, hyp)['rougeL'].fmeasure for hyp, ref in zip(hypotheses, references)])
        self.n = len(next(iter(next(iter(self.data.values())).values())))

    def subset(self, indices):
        return CachedScores(None, None, indices=np.asarray(indices), source=self)

    def score(self, name, metric, indices, signers=None):
        values = self.data[name][metric]
        if signers is not None:
            groups = {}
            for i in indices:
                groups.setdefault(signers[i], []).append(i)
            return sum(self.score(name, metric, group) for group in groups.values()) / len(groups)
        if metric == 'rouge_l':
            # Match the reference's Python summation order exactly.
            return sum(values[i] for i in indices) / len(indices) * 100
        totals = values[indices].sum(axis=0).tolist()
        return float(self.scorers[metric]._compute_score_from_stats(totals).score)

    def interval(self, name, metric, *, seed=42, n_resamples=1000, strata=None):
        rng = np.random.default_rng(seed)
        draws = [self.score(name, metric, bootstrap.resample_indices(rng, self.n, strata), strata)
                 for _ in range(n_resamples)]
        low, high = np.percentile(draws, [2.5, 97.5])
        return {'estimate': self.score(name, metric, range(self.n), strata),
                'ci_low': float(low), 'ci_high': float(high), 'n_clips': self.n,
                'n_resamples': n_resamples, 'seed': seed}

    def paired(self, a, b, metric, *, seed=42, n_resamples=1000, strata=None):
        rng = np.random.default_rng(seed)
        deltas = []
        for _ in range(n_resamples):
            idx = bootstrap.resample_indices(rng, self.n, strata)
            deltas.append(self.score(b, metric, idx, strata) - self.score(a, metric, idx, strata))
        low, high = np.percentile(deltas, [2.5, 97.5])
        ma = self.score(a, metric, range(self.n), strata)
        mb = self.score(b, metric, range(self.n), strata)
        return {'metric_a': ma, 'metric_b': mb, 'delta': mb - ma, 'mean_delta': float(np.mean(deltas)),
                'delta_ci_low': float(low), 'delta_ci_high': float(high),
                'p_value': float(np.mean(np.asarray(deltas) <= 0)), 'n_clips': self.n,
                'n_resamples': n_resamples, 'seed': seed}
