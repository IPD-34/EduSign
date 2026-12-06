"""Numerical confidence reductions over generated-token natural log probabilities."""
import numpy as np


def sentence_confidence(token_logprobs, variant):
    if not isinstance(variant, str) or variant not in ('mean_prob', 'min_prob', 'mean_logprob'):
        raise ValueError('unknown confidence variant')
    try:
        values = np.asarray(token_logprobs, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('token_logprobs must be finite one-dimensional numbers') from None
    if values.ndim != 1 or values.size == 0:
        raise ValueError('token_logprobs must be a non-empty one-dimensional sequence')
    if not np.isfinite(values).all() or np.any(values > 1e-9):
        raise ValueError('token_logprobs must be finite and no greater than 1e-9')
    if variant == 'mean_logprob':
        scale = np.max(np.abs(values))
        return float(np.mean(values / scale) * scale) if scale else 0.0
    probabilities = np.exp(values)
    return float(np.mean(probabilities) if variant == 'mean_prob' else np.min(probabilities))
