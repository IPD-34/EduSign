"""CPU fakes for raw-pose entry points and existing deterministic capping."""
from types import SimpleNamespace

import numpy as np
import torch

from core import embed, infer, runtime
from eval import subsample


def test_array_wrappers_delegate_raw(monkeypatch):
    arr = np.zeros((1, 69, 3), dtype=np.float32)
    seen = []
    def capture(raw, *args, **kwargs):
        seen.append(raw)
        return 'marker_a'
    monkeypatch.setattr(infer, 'translate_raw', capture)
    monkeypatch.setattr(infer, '_default', object())
    monkeypatch.setattr(embed, 'embed_raw', capture)
    assert infer.translate(arr) == 'marker_a'
    assert embed.embed(arr) == 'marker_a'
    expected = infer.retained_to_raw(arr)
    for raw in seen:
        for key in expected:
            assert np.array_equal(raw[key], expected[key])


def test_generation_preserves_bias_processor(monkeypatch):
    calls = []
    class MT5:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(sequences=torch.tensor([[0, 1]]), scores=[], beam_indices=None)
        def compute_transition_scores(self, *args, **kwargs):
            return torch.tensor([[0.0]])
    class Model:
        def __init__(self):
            self.mt5_model = MT5()
            self.mt5_tokenizer = SimpleNamespace(eos_token_id=1, batch_decode=lambda *a, **k: ['a1'])
        def eval(self):
            return self
        def __call__(self, src, tgt):
            return {'inputs_embeds': torch.zeros((1, 1, 1)), 'attention_mask': torch.ones((1, 1))}
    model = Model()
    loader = SimpleNamespace(collate_fn=lambda samples: ({}, {}))
    monkeypatch.setattr(runtime, 'pose_sample', lambda loader, raw: raw)
    monkeypatch.setattr(runtime, 'to_device', lambda src, device: src)
    def generate(m, src, tgt):
        m.mt5_model.generate()
        return torch.tensor([[0, 1]]), torch.tensor([[0.0]])
    monkeypatch.setattr(runtime, 'generate', generate)
    translator = infer.Translator(model, loader, 'cpu')
    raw = {'keypoints': [], 'scores': []}
    assert translator.translate_raw(raw) == ('a1', [0.0])
    assert translator.translate_raw(raw, bias_terms=[[7]], bias=0.5) == ('a1', [0.0])
    assert 'logits_processor' not in calls[0] and 'bias' not in calls[0]
    assert calls[1]['logits_processor'][0].bias == 0.5
    assert 'bias' not in calls[1]


def test_verified_pose_structure_subsampling():
    raw = {'keypoints': [np.full((1, 133, 2), i, dtype=np.float32) for i in range(300)],
           'scores': [np.full((1, 133), i, dtype=np.float32) for i in range(300)],
           'n_frames': 300}
    result = subsample.subsample_pose(raw)
    indices = np.linspace(0, 299, 256, dtype=np.int64)
    # 300 frames capped to 256, with numpy linspace retaining frame 0 and frame 299.
    assert len(result['scores']) == 256
    assert [int(x[0, 0]) for x in result['scores']] == indices.tolist()
    assert [int(x[0, 0, 0]) for x in result['keypoints']] == indices.tolist()
    assert 'n_frames' not in result
