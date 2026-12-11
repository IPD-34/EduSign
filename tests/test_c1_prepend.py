import csv
import json
from types import SimpleNamespace

import pytest
import torch

from core import infer, runtime
from eval.run_c1 import run
from scripts.run_c1_real import main


def test_prepend_embeddings_and_fixed_generation(monkeypatch):
    calls = []
    class MT5:
        def __init__(self):
            self.encoder = SimpleNamespace(embed_tokens=lambda ids: ids.unsqueeze(-1).float())
        def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(sequences=torch.tensor([[0, 1]]), scores=[], beam_indices=None)
        def compute_transition_scores(self, *args, **kwargs):
            return torch.tensor([[0.0]])
    class Model:
        def __init__(self):
            self.mt5_model = MT5()
            self.mt5_tokenizer = SimpleNamespace(model_max_length=4, eos_token_id=1,
                                                  batch_decode=lambda *a, **k: ['z1'])
        def eval(self):
            return self
        def __call__(self, src, tgt):
            return {'inputs_embeds': torch.tensor([[[10.0], [11.0], [100.0], [101.0]]]),
                    'attention_mask': torch.ones((1, 4), dtype=torch.long)}
    loader = SimpleNamespace(collate_fn=lambda samples: ({'attention_mask': torch.ones((1, 2))}, {}))
    monkeypatch.setattr(runtime, 'pose_sample', lambda loader, raw: raw)
    monkeypatch.setattr(runtime, 'to_device', lambda src, device: src)
    translator = infer.Translator(Model(), loader, 'cpu')
    assert translator.translate_prepend_raw({}, [7, 8]) == ('z1', [0.0])
    # Two prompt tokens + two term tokens + two pose tokens produce six positions.
    assert calls[0]['inputs_embeds'].flatten().tolist() == [10, 11, 7, 8, 100, 101]
    assert calls[0]['attention_mask'].tolist() == [[1, 1, 1, 1, 1, 1]]
    # Beam 4 and 100 generated tokens are fixed; no logit processor is supplied.
    assert calls[0]['num_beams'] == 4 and calls[0]['max_new_tokens'] == 100
    assert 'logits_processor' not in calls[0]


def test_prepend_refuses_token_limit_without_generation(monkeypatch):
    class MT5:
        def __init__(self):
            self.encoder = SimpleNamespace(embed_tokens=lambda ids: ids.unsqueeze(-1).float())
        def generate(self, **kwargs):
            raise AssertionError('generation reached')
    class Model:
        mt5_model = MT5()
        mt5_tokenizer = SimpleNamespace(model_max_length=4)
        def eval(self):
            return self
        def __call__(self, src, tgt):
            return {'inputs_embeds': torch.zeros((1, 4, 1)), 'attention_mask': torch.ones((1, 4))}
    loader = SimpleNamespace(collate_fn=lambda samples: ({'attention_mask': torch.ones((1, 2))}, {}))
    monkeypatch.setattr(runtime, 'pose_sample', lambda loader, raw: raw)
    monkeypatch.setattr(runtime, 'to_device', lambda src, device: src)
    translator = infer.Translator(Model(), loader, 'cpu')
    # Two existing prompt tokens plus three added tokens exceed the limit four by one.
    with pytest.raises(ValueError, match=r'^prompt_tokens=5 max_tokens=4$'):
        translator.translate_prepend_raw({}, [7, 8, 9])


def test_prepend_term_order_and_no_matching():
    class Bank:
        def __getattr__(self, name):
            raise AssertionError('bank accessed')
    seen, tokenized = [], []
    def tokenize(text):
        tokenized.append(text)
        return [7, 8]
    def translate(pose, terms, bias, *, prepend_ids=None):
        seen.append((pose, terms, bias, prepend_ids))
        return 'z1'
    rows = [{'clip_id': 'clip_1', 'term_id': 'term_a'}, {'clip_id': 'clip_1', 'term_id': 'term_b'}]
    result = run(rows, {'term_a': 'z1', 'term_b': 'z2'}, Bank(), None, None, 42,
                 ['term_b', 'term_a'], lambda c: c, lambda p: (_ for _ in ()).throw(AssertionError()),
                 translate, tokenize, conditions=('prepend',))
    # Two rows share one clip: one generation, two scores, and file-order tokens.
    assert tokenized == ['z2 z1'] and seen == [('clip_1', None, None, [7, 8])]
    assert len(result) == 2 and all(row['condition'] == 'prepend' for row in result)


def test_driver_default_and_saved_selection_opt_in(tmp_path):
    def write(path, fields, rows):
        with path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    fields = ('clip_id', 'signer_id', 'article_id', 'term_id', 'role')
    for name, start, first, second in (('dev', 1, 'dev_a', 'dev_b'), ('test', 5, 'term_a', 'term_b')):
        rows = [dict(clip_id='clip_' + str(i), signer_id='signer_' + name, article_id='article_' + name,
                     term_id=first if i % 2 else second, role='confirmation' if i < start + 2 else 'test')
                for i in range(start, start + 4)]
        write(tmp_path / (name + '.csv'), fields, rows)
        write(tmp_path / (name + '_terms.csv'), ('term_id', 'term'),
              [{'term_id': second, 'term': 'z2' if name == 'test' else 'd2'},
               {'term_id': first, 'term': 'z1' if name == 'test' else 'd1'}])
    write(tmp_path / 'refs.csv', ('clip_id', 'reference'),
          [{'clip_id': 'clip_' + str(i), 'reference': 'z1'} for i in (3, 4, 7, 8)])
    (tmp_path / 'config.yaml').write_text('seed: 42\n')
    (tmp_path / 'adapter').write_bytes(b'fake')
    (tmp_path / 'grids.json').write_text('{"biases":[1.0],"thresholds":[0.5]}')
    names = ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest', 'dev-terms', 'test-terms', 'grids', 'references', 'out')
    paths = ('config.yaml', 'adapter', 'pose', 'dev.csv', 'test.csv', 'dev_terms.csv', 'test_terms.csv', 'grids.json', 'refs.csv', 'out')
    args = [x for name, path in zip(names, paths) for x in ('--' + name, str(tmp_path / path))]
    observed, ordinary = [], []
    def translate(pose, terms, bias, *, prepend_ids=None):
        if prepend_ids is not None:
            observed.append((pose, terms, bias, prepend_ids))
        elif pose in ('clip_7', 'clip_8'):
            ordinary.append((pose, terms, bias))
        return 'z1'
    tokenized = []
    def tokenize(text):
        tokenized.append(text)
        return [7, 8]
    wiring = (lambda clip: clip, lambda pose: [1.0, 0.0], translate, tokenize, lambda pose, token_ids: None)
    # The default run retains exactly five condition names and no prepend calls.
    assert main(args, wiring) == 0 and not observed
    baseline_calls = list(ordinary)
    ordinary.clear()
    with (tmp_path / 'out/gate_hits.csv').open(newline='') as fh:
        assert {r['condition'] for r in csv.DictReader(fh)} == {'c1', 'all_terms', 'oracle', 'random_bank', 'adapter_only'}
    other = list(args)
    other[other.index('--out') + 1] = str(tmp_path / 'out_2')
    assert main(other + ['--stop-after-selection'], wiring) == 0
    assert main(other + ['--selection', str(tmp_path / 'out_2/selection.json'), '--include-prepend'], wiring) == 0
    with (tmp_path / 'out_2/gate_hits.csv').open(newline='') as fh:
        assert {r['condition'] for r in csv.DictReader(fh)} == {'c1', 'all_terms', 'oracle', 'random_bank', 'adapter_only', 'prepend'}
    # Two test clips produce two unbiased prepend calls; the split file orders z2 before z1.
    assert len(observed) == 2 and all(item[1:] == (None, None, [7, 8]) for item in observed)
    assert 'z2 z1' in tokenized
    # The ten calls to the original five conditions retain identical inputs.
    assert len(baseline_calls) == 2 * 5 and ordinary == baseline_calls
    # Existing condition output files remain byte-identical across the two passes.
    for name in ('c1_rows.csv', 'all_terms_rows.csv', 'controls_rows.csv', 'adapter_only_rows.csv'):
        assert (tmp_path / 'out' / name).read_bytes() == (tmp_path / 'out_2' / name).read_bytes()


def test_prepend_flag_requires_selection():
    # One flag without selection is rejected by the argument parser.
    names = ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest', 'dev-terms', 'test-terms', 'grids', 'references', 'out')
    args = [item for name in names for item in ('--' + name, 'unused')]
    with pytest.raises(SystemExit) as error:
        main(args + ['--include-prepend'], ())
    assert error.value.code == 2


def test_driver_preflight_over_limit_preserves_output_and_skips_generation(tmp_path, monkeypatch, capsys):
    def write(path, fields, rows):
        with path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    fields = ('clip_id', 'signer_id', 'article_id', 'term_id', 'role')
    for name, start, first, second in (('dev', 1, 'dev_a', 'dev_b'), ('test', 5, 'term_a', 'term_b')):
        rows = [dict(clip_id='clip_' + str(i), signer_id='signer_' + name, article_id='article_' + name,
                     term_id=first if i % 2 else second, role='confirmation' if i < start + 2 else 'test')
                for i in range(start, start + 4)]
        write(tmp_path / (name + '.csv'), fields, rows)
        write(tmp_path / (name + '_terms.csv'), ('term_id', 'term'),
              [{'term_id': first, 'term': 'z1' if name == 'test' else 'd1'},
               {'term_id': second, 'term': 'z2' if name == 'test' else 'd2'}])
    write(tmp_path / 'refs.csv', ('clip_id', 'reference'),
          [{'clip_id': 'clip_' + str(i), 'reference': 'z1'} for i in (3, 4, 7, 8)])
    (tmp_path / 'config.yaml').write_text('seed: 42\n')
    (tmp_path / 'adapter').write_bytes(b'fake')
    (tmp_path / 'grids.json').write_text('{"biases":[1.0],"thresholds":[0.5]}')
    names = ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest', 'dev-terms', 'test-terms', 'grids', 'references', 'out')
    paths = ('config.yaml', 'adapter', 'pose', 'dev.csv', 'test.csv', 'dev_terms.csv', 'test_terms.csv', 'grids.json', 'refs.csv', 'out')
    args = [item for name, path in zip(names, paths) for item in ('--' + name, str(tmp_path / path))]
    generated = []
    class Model:
        mt5_tokenizer = SimpleNamespace(model_max_length=4)
        mt5_model = SimpleNamespace(generate=lambda **kwargs: generated.append(kwargs))
        def eval(self):
            return self
        def __call__(self, src, tgt):
            return {'inputs_embeds': torch.zeros((1, 4, 1)), 'attention_mask': torch.ones((1, 4))}
    loader = SimpleNamespace(collate_fn=lambda samples: ({'attention_mask': torch.ones((1, 2))}, {}))
    monkeypatch.setattr(runtime, 'pose_sample', lambda loader, raw: raw)
    monkeypatch.setattr(runtime, 'to_device', lambda src, device: src)
    translator = infer.Translator(Model(), loader, 'cpu')
    calls = []
    def translate(pose, terms, bias, *, prepend_ids=None):
        calls.append(pose)
        return 'z1'
    wiring = (lambda clip: clip, lambda pose: [1.0, 0.0], translate, lambda text: [7, 8, 9],
              translator.prepare_prepend_raw)
    assert main(args + ['--stop-after-selection'], wiring) == 0
    calls.clear()
    out = tmp_path / 'out'
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert main(args + ['--selection', str(out / 'selection.json'), '--include-prepend'], wiring) == 1
    # Two original prompt tokens plus three term tokens exceed the four-token limit by one.
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert calls == [] and generated == []
    assert 'exception=ValueError stage=prepend_preflight' in (output := capsys.readouterr().out) and 'prompt_tokens=5 max_tokens=4' not in output


def test_error_report_excludes_exception_message(tmp_path, monkeypatch, capsys):
    import scripts.run_c1_real as driver
    (tmp_path / 'grids.json').write_text('{"biases":[1.0],"thresholds":[0.5]}')
    names = ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest', 'dev-terms', 'test-terms', 'grids', 'references', 'out')
    paths = ('config', 'adapter', 'pose', 'dev', 'test', 'dev_terms', 'test_terms', 'grids.json', 'refs', 'out')
    args = [item for name, path in zip(names, paths) for item in ('--' + name, str(tmp_path / path))]
    def fail(*args, **kwargs):
        raise ValueError('sentinel_private_message')
    monkeypatch.setattr(driver, '_read_csv', fail)
    assert driver.main(args, ()) == 1
    output = capsys.readouterr().out
    # One caught ValueError reports its stage and frames without its message.
    assert 'sentinel_private_message' not in output
    assert 'exception=ValueError stage=input_validation' in output
    assert 'test_c1_prepend.py:' in output and ':fail' in output
