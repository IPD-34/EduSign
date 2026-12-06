"""Token-ID-only term bias for Transformers 4.40 generation."""
import math

from transformers import LogitsProcessor


class TermBiasProcessor(LogitsProcessor):
    def __init__(self, terms, bias, prompt_len):
        if not isinstance(terms, list) or not terms:
            raise ValueError("terms must be a non-empty list of non-empty token ID lists")
        if any(not isinstance(term, list) or not term or
               any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in term)
               for term in terms):
            raise ValueError("terms must contain non-empty lists of non-negative integer token IDs")
        if not isinstance(bias, float) or not math.isfinite(bias):
            raise ValueError("bias must be a finite float")
        if isinstance(prompt_len, bool) or not isinstance(prompt_len, int) or prompt_len < 0:
            raise ValueError("prompt_len must be a non-negative integer")
        self.terms = tuple(tuple(term) for term in terms)
        self.bias, self.prompt_len = bias, prompt_len

    def __call__(self, input_ids, scores):
        result = scores.clone()
        for row in range(input_ids.shape[0]):
            generated = tuple(input_ids[row, self.prompt_len:].tolist())
            hits = set()
            for term in self.terms:
                for k, token in enumerate(term):
                    if k == 0 or (len(generated) >= k and generated[-k:] == term[:k]):
                        hits.add(token)
            for token in hits:
                result[row, token] += self.bias
        return result
