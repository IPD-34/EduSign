from core.c1_match import TermBank
from eval.run_c1 import run, write_csv


def test_conditions(tmp_path):
    bank = TermBank()
    bank.add('term_a', [1, 0])
    calls = []
    def translate(pose, terms, bias):
        calls.append((terms, bias))
        return 'a1'
    rows = run([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'},
               bank, 0.5, 2.0, 42, ['term_a'], lambda c: c, lambda p: [1, 0],
               translate, lambda text: [7])
    # One entry matches itself: dot = 1; five translated rows hit a1.
    assert calls == [(None, None), ([[7]], 2.0), ([[7]], 2.0), ([[7]], 2.0), ([[7]], 2.0)]
    assert [r['hit'] for r in rows] == [1, 1, 1, 1, 1, '']
    assert rows[-1]['matched_term_id'] == 'term_a'
    path = tmp_path / 'out.csv'
    write_csv(rows, path)
    assert 'a1' not in path.read_text()


def test_unmatched_condition():
    bank = TermBank()
    bank.add('term_a', [1, 0])
    calls = []
    def translate(pose, terms, bias):
        calls.append((terms, bias))
        return 'a1'
    run([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'},
        bank, 1.1, 2.0, 42, ['term_a'], lambda c: c, lambda p: [1, 0],
        translate, lambda text: [7])
    # Dot 1 is below 1.1; C1 and random-bank pass no bias.
    assert calls[1] == calls[4] == (None, None)


def test_multi_term_generation_is_per_condition_unit():
    bank = TermBank()
    bank.add('term_a', [1, 0])
    bank.add('term_b', [0, 1])
    calls = []
    def translate(pose, terms, bias):
        calls.append((terms, bias))
        return 'term_a'
    rows = [{'clip_id': 'clip_1', 'term_id': term} for term in ('term_a', 'term_b')]
    output = run(rows, {'term_a': 'term_a', 'term_b': 'term_b'}, bank, 0.5, 2.0, 42,
                 ['term_a', 'term_b'], lambda clip: clip, lambda pose: [1, 0],
                 translate, lambda term: [1] if term == 'term_a' else [2])
    # Two rows produce two C1 and two oracle calls; the other three conditions use one each.
    assert len(calls) == 2 + 2 + 1 + 1 + 1
    # Two target rows each produce one output for all six conditions.
    assert len(output) == 2 * 6
    # Only adapter-only has no terms for either row; it runs once for the clip.
    assert calls.count((None, None)) == 1
    # C1 matches term_a twice; oracle uses term_a then term_b once each.
    assert [calls[i][0] for i in (1, 5)] == [[[1]], [[1]]]
    assert [calls[i][0] for i in (3, 6)] == [[[1]], [[2]]]


def test_real_wiring_delegation(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from core import infer, embed
    from eval import run_eval, subsample
    from eval.run_c1 import make_real_wiring
    marker = {'keypoints': [np.full((1, 133, 2), i, dtype=np.float32) for i in range(300)],
              'scores': [np.full((1, 133), i, dtype=np.float32) for i in range(300)],
              'n_frames': 300}
    observed = []
    def fake_loader(path):
        assert path == 'path_a'
        return lambda clip: marker
    def fake_embed(pose):
        assert pose is marker
        return 'vector_a'
    def fake_translate(pose, **kwargs):
        assert pose is marker
        observed.append(kwargs)
        return 'a1', []
    def fake_tokenizer(text, **kwargs):
        assert text == 'a1' and kwargs == {'add_special_tokens': False}
        return {'input_ids': [7]}
    monkeypatch.setattr(run_eval, 'make_pose_loader', fake_loader)
    monkeypatch.setattr(embed, 'embed_raw', fake_embed)
    monkeypatch.setattr(infer, 'translate_raw', fake_translate)
    translator = SimpleNamespace(model=SimpleNamespace(mt5_tokenizer=fake_tokenizer))
    load, embed_fn, translate, tokenize = make_real_wiring('path_a', translator)
    capped = load('clip_1')
    expected = subsample.subsample_pose(marker)
    # min(300, 256) = 256; linspace retains endpoints 0 and 299.
    assert len(capped['keypoints']) == len(capped['scores']) == 256
    assert capped['scores'][0][0, 0] == 0 and capped['scores'][-1][0, 0] == 299
    assert [int(x[0, 0]) for x in capped['scores']] == [int(x[0, 0]) for x in expected['scores']]
    assert [int(x[0, 0, 0]) for x in capped['keypoints']] == [int(x[0, 0, 0]) for x in expected['keypoints']]
    assert embed_fn(marker) == 'vector_a'
    assert translate(marker, None, None) == 'a1'
    assert translate(marker, [[7]], 2.0) == 'a1'
    # The first call has no keywords; the second carries the supplied bias of 2.0.
    assert observed == [{}, {'bias_terms': [[7]], 'bias': 2.0}]
    # The fake tokenizer returns the one explicit token id, 7.
    assert tokenize('a1') == [7]


def test_summary_scores_target_and_false_positives(tmp_path):
    import json
    bank = TermBank()
    bank.add('term_a', [1, 0])
    bank.add('term_b', [0, 1])
    bank.add('term_c', [-1, 0])
    refs = tmp_path / 'references.csv'
    refs.write_text('clip_id,reference\nclip_1,term_a\nclip_2,term_b\nclip_3,term_c\n')
    summary_path = tmp_path / 'summary.json'
    rows = [{'clip_id': 'clip_1', 'term_id': 'term_a'},
            {'clip_id': 'clip_2', 'term_id': 'term_b'},
            {'clip_id': 'clip_3', 'term_id': 'term_c'}]
    predictions = {'clip_1': 'term_a term_b', 'clip_2': 'term_b term_c', 'clip_3': 'term_c'}
    output = run(rows, {t: t for t in ('term_a', 'term_b', 'term_c')}, bank, 0.5, 2.0, 42,
                 ['term_a', 'term_b', 'term_c'], lambda c: c, lambda p: [1, 0],
                 lambda pose, terms, bias: predictions[pose], lambda term: [1],
                 references_path=refs, summary_path=summary_path,
                 test_term_ids=['term_a', 'term_b', 'term_c'])
    data = json.loads(summary_path.read_text())
    # Three targets hit; two other-term hits / (three rows * two non-target terms) = 1/3.
    assert [r['hit'] for r in output if r['condition'] == 'adapter_only'] == [1, 1, 1]
    assert data['adapter_only']['rows'] == 3
    assert data['adapter_only']['false_positive_count'] == 2
    assert data['adapter_only']['false_positive_rate'] == 1 / 3
    assert set(data['adapter_only']) == {'rows', 'false_positive_count', 'false_positive_rate', 'bleu', 'chrf'}


def test_selected_conditions_and_default_equivalence():
    import pytest
    bank = TermBank()
    bank.add('term_a', [1, 0])
    calls = []
    def translate(pose, terms, bias):
        calls.append((pose, terms, bias))
        return 'a1'
    args = ([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'}, bank, 0.5, 2.0,
            42, ['term_a'], lambda c: c, lambda p: [1, 0], translate, lambda text: [7])
    original = run(*args)
    calls.clear()
    explicit = run(*args, conditions=None)
    # Five generating conditions and one dev scan give six unchanged rows.
    assert explicit == original and len(explicit) == 6 and len(calls) == 5
    calls.clear()
    selected = run(*args, conditions=('c1',))
    # One C1 condition gives one row and one translation.
    assert [r['condition'] for r in selected] == ['c1'] and len(calls) == 1
    with pytest.raises(ValueError):
        run(*args, conditions=('unknown',))


def test_all_terms_without_threshold_skips_matches():
    class Bank:
        def __init__(self):
            self.calls = 0
        def with_shuffled_terms(self, seed):
            return self
        def match(self, vector, threshold):
            self.calls += 1
            raise AssertionError('match called')
        def best(self, vector):
            return None
    bank = Bank()
    rows = run([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'}, bank,
               None, 2.0, 42, ['term_a'], lambda c: c, lambda p: [1, 0],
               lambda p, terms, bias: 'a1', lambda term: [7], conditions=('all_terms',))
    # One all-terms row is produced and zero match calls are made.
    assert len(rows) == 1 and rows[0]['hit'] == 1 and bank.calls == 0


def test_c1_none_threshold_still_raises():
    import pytest
    bank = TermBank()
    bank.add('term_a', [1, 0])
    with pytest.raises(ValueError):
        run([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'}, bank,
            None, 2.0, 42, ['term_a'], lambda c: c, lambda p: [1, 0],
            lambda p, terms, bias: 'a1', lambda term: [7], conditions=('c1',))


def test_default_conditions_still_equal_explicit_six():
    bank = TermBank()
    bank.add('term_a', [1, 0])
    args = ([{'clip_id': 'clip_1', 'term_id': 'term_a'}], {'term_a': 'a1'}, bank,
            0.5, 2.0, 42, ['term_a'], lambda c: c, lambda p: [1, 0],
            lambda p, terms, bias: 'a1', lambda term: [7])
    # The same six named conditions produce the same six rows.
    assert run(*args) == run(*args, conditions=('adapter_only', 'c1', 'all_terms', 'oracle', 'random_bank', 'dev_scan'))


def test_reference_free_summary_counts(tmp_path):
    import json
    bank = TermBank()
    bank.add('term_a', [1, 0])
    terms = {t: t for t in ('term_a', 'term_b', 'term_c')}
    rows = [{'clip_id': 'clip_1', 'term_id': 'term_a'}, {'clip_id': 'clip_2', 'term_id': 'term_b'},
            {'clip_id': 'clip_3', 'term_id': 'term_c'}]
    predictions = {'clip_1': 'term_a term_b', 'clip_2': 'term_b term_c', 'clip_3': 'term_c'}
    path = tmp_path / 'summary.json'
    run(rows, terms, bank, None, None, 42, list(terms), lambda c: c, lambda p: [1, 0],
        lambda p, t, b: predictions[p], lambda t: [1], summary_path=path,
        test_term_ids=list(terms), conditions=('adapter_only',))
    # Two non-target hits / (three rows * two other terms) = 1/3.
    assert json.loads(path.read_text()) == {'adapter_only': {'rows': 3, 'false_positive_count': 2,
                                                               'false_positive_rate': 1 / 3}}


def test_reference_backed_summary_full_dict(tmp_path):
    import json
    from eval.metrics import corpus_bleu, chrf
    bank = TermBank()
    bank.add('term_a', [1, 0])
    terms = {t: t for t in ('term_a', 'term_b', 'term_c')}
    rows = [{'clip_id': 'clip_1', 'term_id': 'term_a'}, {'clip_id': 'clip_2', 'term_id': 'term_b'},
            {'clip_id': 'clip_3', 'term_id': 'term_c'}]
    predictions = ['term_a term_b', 'term_b term_c', 'term_c']
    refs = ['term_a', 'term_b', 'term_c']
    path, reference = tmp_path / 'summary.json', tmp_path / 'references.csv'
    reference.write_text('clip_id,reference\nclip_1,term_a\nclip_2,term_b\nclip_3,term_c\n')
    lookup = dict(zip(('clip_1', 'clip_2', 'clip_3'), predictions))
    run(rows, terms, bank, None, None, 42, list(terms), lambda c: c, lambda p: [1, 0],
        lambda p, t, b: lookup[p], lambda t: [1], references_path=reference, summary_path=path,
        test_term_ids=list(terms), conditions=('adapter_only',))
    # Three rows and two non-target hits yield 2/(3*2); corpus scores use the existing helpers.
    expected = {'adapter_only': {'rows': 3, 'false_positive_count': 2,
        'false_positive_rate': 1 / 3, 'bleu': corpus_bleu(predictions, refs), 'chrf': chrf(predictions, refs)}}
    assert json.loads(path.read_text()) == expected
    assert path.read_text() == json.dumps(expected, allow_nan=False, indent=2) + '\n'


def test_references_without_summary_still_rejected():
    import pytest
    bank = TermBank()
    bank.add('term_a', [1, 0])
    with pytest.raises(ValueError):
        run([], {}, bank, 0.5, 1.0, 42, [], lambda c: c, lambda p: [1, 0],
            lambda p, t, b: 'a1', lambda t: [1], references_path='unused')
