"""Raw token IDs and config-built tiny mT5; no tokenizer/model downloads."""
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')
pytest.importorskip('peft')

from core.decode import TermBiasProcessor
from core import infer, runtime


@pytest.mark.parametrize('terms,bias,prompt', [
    ([], 1.0, 1), ([[]], 1.0, 1), (([1],), 1.0, 1), ([[1.5]], 1.0, 1),
    ([[-1]], 1.0, 1), ([[True]], 1.0, 1), ([[1]], 1, 1), ([[1]], float('nan'), 1),
    ([[1]], float('inf'), 1), ([[1]], -float('inf'), 1), ([[1]], 1.0, -1),
    ([[1]], 1.0, 1.0), ([[1]], 1.0, True), ([['1']], 1.0, 1)])
def test_constructor_validation(terms, bias, prompt):
    with pytest.raises(ValueError):
        TermBiasProcessor(terms, bias, prompt)


def test_k_zero_biases_first_tokens_in_every_row_once():
    ids = torch.tensor([[0], [0], [0], [0]])
    scores = torch.zeros(4, 10)
    out = TermBiasProcessor([[2, 3], [2, 4], [5]], 0.75, 1)(ids, scores)
    expected = torch.zeros_like(scores)
    expected[:, [2, 5]] = 0.75
    assert torch.equal(out, expected) and not scores.any()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_prefixes_are_per_beam_and_input_scores_are_not_modified(dtype):
    ids = torch.tensor([[0, 2], [0, 5]])
    scores = torch.randn(2, 10, dtype=dtype)
    old = scores.clone()
    out = TermBiasProcessor([[2, 3], [5, 6]], 0.5, 1)(ids, scores)
    expected = old.clone()
    expected[:, [2, 5]] += 0.5
    expected[0, 3] += 0.5
    expected[1, 6] += 0.5
    assert torch.equal(out, expected) and torch.equal(scores, old)
    assert out.shape == scores.shape and out.dtype == dtype and out.data_ptr() != scores.data_ptr()


def test_suffix_matching_all_k_deduplication_and_prompt_ignored():
    ids = torch.tensor([[2, 9, 2, 3], [2, 9, 9, 9]])
    scores = torch.zeros(2, 10)
    out = TermBiasProcessor([[2, 3, 4], [3, 4], [4], [2, 2]], 2.0, 1)(ids, scores)
    assert out[0, 4] == 2.0 and out[1, 4] == 2.0  # first-token term, never double add
    assert out[0, 3] == 2.0 and out[1, 3] == 2.0
    assert TermBiasProcessor([[2, 7]], 1.0, 1)(torch.tensor([[2]]), scores[:1])[0, 7] == 0
    assert TermBiasProcessor([[2, 7]], 1.0, 0)(torch.tensor([[2]]), scores[:1])[0, 7] == 1


def test_bias_changes_target_score_on_fake_logits():
    out = TermBiasProcessor([[4, 7]], -0.25, 1)(torch.tensor([[0, 4]]), torch.zeros(1, 10))
    assert out[0, 7] == -0.25 and out[0, 4] == -0.25


def test_longer_prefix_matches_generated_suffix_only():
    ids = torch.tensor([[0, 9, 2, 3], [0, 9, 9, 9]])
    out = TermBiasProcessor([[2, 3, 4]], 0.5, 1)(ids, torch.zeros(2, 10))
    assert out[0, 4] == 0.5 and out[1, 4] == 0


class FakeTokenizer:
    eos_token_id = 1

    def batch_decode(self, sequences, skip_special_tokens):
        return ['SYNTHETIC_PLACEHOLDER' for _ in sequences]


class TinyModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pose_proj = torch.nn.Linear(3, cfg.d_model)
        self.mt5_model = transformers.MT5ForConditionalGeneration(cfg)
        self.mt5_tokenizer = FakeTokenizer()

    def forward(self, src, tgt):
        return {'inputs_embeds': self.pose_proj(src['hidden']), 'attention_mask': src['attention_mask']}


class FakeLoader:
    def load_pose(self):
        assert len(self.pose_data['scores']) <= 256
        return {}, {}

    def collate_fn(self, samples):
        raw = np.concatenate((np.asarray(self.pose_data['keypoints']), np.asarray(self.pose_data['scores'])[..., None]), axis=-1)
        value = torch.from_numpy(raw[:, 0, infer.KEPT].mean(1))[None]
        return {'hidden': value, 'attention_mask': torch.ones(value.shape[:2], dtype=torch.long)}, {}


@pytest.fixture
def tiny(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(31)
    cfg = transformers.MT5Config(vocab_size=12, d_model=8, d_kv=4, d_ff=16,
                                num_layers=1, num_decoder_layers=1, num_heads=2,
                                dropout_rate=0.0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    api = infer.Translator(TinyModel(cfg), FakeLoader(), 'cpu')
    monkeypatch.setattr(infer, '_default', api)
    yield api, np.random.default_rng(2).random((3, 69, 3), dtype=np.float32)
    torch.set_num_threads(previous)


@torch.no_grad()
def previous_translate(api, pose):
    sample = runtime.pose_sample(api.loader, infer.retained_to_raw(pose))
    src, tgt = api.loader.collate_fn([sample])
    sequences, scores = runtime.generate(api.model, runtime.to_device(src, api.device), tgt)
    tokens = sequences[0, 1:1 + scores.shape[1]].tolist()
    length = len(tokens)
    if api.model.mt5_tokenizer.eos_token_id in tokens:
        length = tokens.index(api.model.mt5_tokenizer.eos_token_id) + 1
    return api.model.mt5_tokenizer.batch_decode(sequences, skip_special_tokens=True)[0], scores[0, :length].cpu().tolist()


@pytest.mark.parametrize('module_api', [False, True])
def test_no_bias_exactly_matches_previous_behavior_and_omits_processor(tiny, module_api):
    api, pose = tiny
    with patch.object(api.model.mt5_model, 'generate', wraps=api.model.mt5_model.generate) as generate:
        expected = previous_translate(api, pose)
        translate = infer.translate if module_api else api.translate
        assert translate(pose, bias_terms=None) == expected
        for call in generate.call_args_list:
            assert 'logits_processor' not in call.kwargs
            assert call.kwargs['num_beams'] == 4 and call.kwargs['max_new_tokens'] == 100
        for name in ('inputs_embeds', 'attention_mask'):
            assert torch.equal(generate.call_args_list[0].kwargs[name], generate.call_args_list[1].kwargs[name])


@pytest.mark.parametrize('args', [{'bias_terms': [[2]]}, {'bias': 1.0}])
@pytest.mark.parametrize('module_api', [False, True])
def test_bias_arguments_must_be_paired(tiny, args, module_api):
    api, pose = tiny
    with pytest.raises(ValueError, match='together'):
        (infer.translate if module_api else api.translate)(pose, **args)


def test_bias_is_forwarded_and_first_step_has_one_start_token(tiny, monkeypatch):
    from core import decode
    api, pose = tiny
    observed = []
    class RecordingProcessor(TermBiasProcessor):
        def __call__(self, input_ids, scores):
            observed.append(input_ids.clone())
            return super().__call__(input_ids, scores)
    monkeypatch.setattr(decode, 'TermBiasProcessor', RecordingProcessor)
    with patch.object(api.model.mt5_model, 'generate', wraps=api.model.mt5_model.generate) as generate:
        text, scores = infer.translate(pose, bias_terms=[[2, 3]], bias=0.5)
    kwargs = generate.call_args.kwargs
    assert isinstance(kwargs['logits_processor'][0], RecordingProcessor)
    assert kwargs['logits_processor'][0].prompt_len == 1
    assert kwargs['num_beams'] == 4 and kwargs['max_new_tokens'] == 100
    assert observed[0].shape == (4, 1) and torch.equal(observed[0], torch.zeros(4, 1, dtype=torch.long))
    assert text == 'SYNTHETIC_PLACEHOLDER' and np.isfinite(scores).all()
