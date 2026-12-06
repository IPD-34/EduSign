"""Ordered confidence gate. Payloads are opaque IDs; nothing is logged."""
import math
from numbers import Real


def gate(text, confidence, threshold, c1_match=None):
    for value in (confidence, threshold):
        if not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError('confidence and threshold must be finite numbers')
    if confidence >= threshold:
        return dict(action='accept', text=text, confidence=confidence, term=None)
    if c1_match is not None:
        term = c1_match()
        if isinstance(term, str) and term:
            return dict(action='c1_match', text=text, confidence=confidence, term=term)
    return dict(action='clarify', text=text, confidence=confidence, term=None)
