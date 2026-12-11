"""In-memory normalized term embedding bank."""
import json
from pathlib import Path
import numpy as np


class TermBank:
    def __init__(self):
        self._ids = []
        self._vectors = []

    def _validate(self, embedding):
        try:
            v = np.asarray(embedding, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('invalid embedding') from exc
        if v.ndim != 1 or not v.size or not np.isfinite(v).all():
            raise ValueError('embedding must be finite and one-dimensional')
        if abs(float(np.linalg.norm(v)) - 1.0) > 1e-3:
            raise ValueError('embedding must be unit norm')
        if self._vectors and len(v) != len(self._vectors[0]):
            raise ValueError('embedding dimension mismatch')
        return v.copy()

    def add(self, term_id, embedding):
        if not isinstance(term_id, str) or not term_id.strip():
            raise ValueError('term_id must be nonempty')
        vector = self._validate(embedding)
        self._ids.append(term_id)
        self._vectors.append(vector)

    def scores(self, embedding):
        vector = self._validate(embedding)
        result = {}
        for term_id, item in zip(self._ids, self._vectors):
            score = float(np.dot(vector, item))
            result[term_id] = max(result.get(term_id, float('-inf')), score)
        return result

    def best(self, embedding):
        scores = self.scores(embedding)
        return min(scores.items(), key=lambda item: (-item[1], item[0])) if scores else None

    def match(self, embedding, threshold):
        if not isinstance(threshold, (float, np.floating)) or not np.isfinite(threshold):
            raise ValueError('threshold must be a finite float')
        best = self.best(embedding)
        return best if best is not None and best[1] >= threshold else None

    def with_shuffled_terms(self, seed):
        result = TermBank()
        ids = np.random.default_rng(seed).permutation(self._ids)
        for term_id, vector in zip(ids, self._vectors):
            result.add(str(term_id), vector)
        return result

    def save(self, prefix):
        matrix = np.stack(self._vectors) if self._vectors else np.empty((0, 0), dtype=np.float32)
        np.savez(str(prefix) + '.npz', embeddings=matrix)
        Path(str(prefix) + '.json').write_text(json.dumps({'term_ids': self._ids, 'dimension': matrix.shape[1],
                                                         'entry_count': len(self._ids)}), encoding='utf-8')

    @classmethod
    def load(cls, prefix):
        metadata = json.loads(Path(str(prefix) + '.json').read_text(encoding='utf-8'))
        with np.load(str(prefix) + '.npz', allow_pickle=False) as archive:
            matrix = archive['embeddings']
        if (matrix.dtype != np.float32 or matrix.ndim != 2 or
                matrix.shape != (metadata['entry_count'], metadata['dimension']) or
                len(metadata['term_ids']) != metadata['entry_count']):
            raise ValueError('invalid bank metadata')
        bank = cls()
        for term_id, vector in zip(metadata['term_ids'], matrix):
            bank.add(term_id, vector)
        return bank
