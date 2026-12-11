import csv
import json
from pathlib import Path

import pytest
from scripts.run_c1_real import main


@pytest.fixture
def case(tmp_path):
    def write_rows(path, fields, rows):
        with path.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    fields = ('clip_id', 'signer_id', 'article_id', 'term_id', 'role')
    dev = [dict(clip_id='clip_' + str(i), signer_id='signer_1', article_id='article_1',
                term_id=('dev_a' if i % 2 else 'dev_b'), role=('confirmation' if i < 3 else 'test')) for i in range(1, 5)]
    test = [dict(clip_id='clip_' + str(i), signer_id='signer_2', article_id='article_2',
                 term_id=('term_a' if i % 2 else 'term_b'), role=('confirmation' if i < 7 else 'test')) for i in range(5, 9)]
    write_rows(tmp_path / 'dev.csv', fields, dev)
    write_rows(tmp_path / 'test.csv', fields, test)
    write_rows(tmp_path / 'dev_terms.csv', ('term_id', 'term'), [dict(term_id='dev_a', term='zzqaa'), dict(term_id='dev_b', term='zzqbb')])
    write_rows(tmp_path / 'test_terms.csv', ('term_id', 'term'), [dict(term_id='term_a', term='zzqcc'), dict(term_id='term_b', term='zzqdd')])
    write_rows(tmp_path / 'references.csv', ('clip_id', 'reference'), [dict(clip_id='clip_' + str(i), reference='hyp_a') for i in (3, 4, 7, 8)])
    (tmp_path / 'config.yaml').write_text('seed: 42\n')
    (tmp_path / 'grids.json').write_text('{"biases":[1.0,2.0],"thresholds":[0.5,0.8]}')
    names = ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest', 'dev-terms', 'test-terms', 'grids', 'references', 'out')
    paths = ('config.yaml', 'adapter', 'pose_dir', 'dev.csv', 'test.csv', 'dev_terms.csv', 'test_terms.csv', 'grids.json', 'references.csv', 'out')
    args = [item for name, path in zip(names, paths) for item in ('--' + name, str(tmp_path / path))]
    wiring = (lambda clip: clip, lambda pose: [1.0, 0.0], lambda pose, terms, bias: 'hyp_a', lambda term: [1])
    return tmp_path, args, wiring, write_rows, fields, dev, test


def test_nonempty_out_refused(case):
    root, args, wiring, *_ = case
    out = root / 'out'
    out.mkdir()
    (out / 'existing').write_text('1')
    # One existing entry remains the sole entry after refusal.
    assert main(args, wiring) == 1 and len(list(out.iterdir())) == 1


def test_empty_grid_refused(case):
    root, args, wiring, *_ = case
    (root / 'grids.json').write_text('{"biases":[],"thresholds":[0.5]}')
    # Zero biases cannot form a grid.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_missing_term_refused(case):
    root, args, wiring, write, fields, dev, test = case
    dev[0]['term_id'] = 'missing'
    write(root / 'dev.csv', fields, dev)
    # One unknown ID causes refusal before output creation.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_term_overlap_refused(case):
    root, args, wiring, write, *_ = case
    write(root / 'test_terms.csv', ('term_id', 'term'), [dict(term_id='dev_a', term='zzqcc'), dict(term_id='term_b', term='zzqdd')])
    # One shared term ID is rejected.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_confirmation_test_clip_overlap_refused(case):
    root, args, wiring, write, fields, dev, test = case
    dev[2]['clip_id'] = dev[0]['clip_id']
    write(root / 'dev.csv', fields, dev)
    # One clip in both roles is rejected.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_grids_precede_selection(case):
    root, args, wiring, *_ = case
    def loader(clip):
        assert (root / 'out/grids_used.json').is_file()
        assert (root / 'out/grids.sha256').is_file()
        if clip in ('clip_1', 'clip_2'):
            assert not (root / 'out/selection.json').exists()
        return clip
    # Two grid artifacts exist at every pose load; selection follows the dev bank.
    assert main(args, (loader, *wiring[1:])) == 0


def test_no_test_pose_or_translation_before_selection(case):
    root, args, wiring, *_ = case
    def loader(clip):
        if clip in ('clip_5', 'clip_6', 'clip_7', 'clip_8'):
            assert (root / 'out/selection.json').is_file()
        return clip
    def translate(pose, terms, bias):
        if pose in ('clip_7', 'clip_8'):
            assert (root / 'out/selection.json').is_file()
        return 'hyp_a'
    # Four test-set clips are never loaded before the selection file exists.
    assert main(args, (loader, wiring[1], translate, wiring[3])) == 0


def test_banks_use_only_confirmation_rows(case, monkeypatch):
    root, args, wiring, *_ = case
    from core.c1_match import TermBank
    original = TermBank.add
    added = []
    def record(bank, term, embedding):
        added.append((term, (root / 'out/selection.json').exists()))
        return original(bank, term, embedding)
    monkeypatch.setattr(TermBank, 'add', record)
    # The first two additions are the two dev confirmation terms.
    assert main(args, wiring) == 0
    assert added[:2] == [('dev_a', False), ('dev_b', False)]
    # Both test confirmation terms are added only after selection.
    assert ('term_a', True) in added and ('term_b', True) in added


def test_separate_selected_biases(case, monkeypatch):
    root, args, wiring, *_ = case
    import eval.run_c1 as c1
    original = c1.select_settings
    def select(*args):
        choices, rows = original(*args)
        choices['c1']['bias'], choices['all_terms']['bias'] = 1.0, 2.0
        Path(args[5]).write_text(json.dumps(choices))
        return choices, rows
    monkeypatch.setattr(c1, 'select_settings', select)
    # Two selected conditions both retain their independently stored grid choice.
    assert main(args, wiring) == 0
    choice = json.loads((root / 'out/selection.json').read_text())
    # The two grid values differ: C1 uses 1.0 and all-terms uses 2.0.
    assert choice['c1']['bias'] == 1.0 and choice['all_terms']['bias'] == 2.0
    for name in ('c1', 'all_terms'):
        with (root / ('out/' + name + '_rows.csv')).open(newline='') as fh:
            rows = list(csv.DictReader(fh))
        assert all(float(row['bias']) == choice[name]['bias'] for row in rows)


def test_second_run_refused(case):
    root, args, wiring, *_ = case
    # The first invocation succeeds and the second finds a nonempty directory.
    assert main(args, wiring) == 0
    assert main(args, wiring) == 1


def test_outputs_contain_no_term_values(case):
    root, args, wiring, *_ = case
    # Four synthetic term values appear in no output file.
    assert main(args, wiring) == 0
    for path in (root / 'out').iterdir():
        contents = path.read_text()
        assert not any(term in contents for term in ('zzqaa', 'zzqbb', 'zzqcc', 'zzqdd'))


def test_summary_has_each_scored_condition(case):
    root, args, wiring, *_ = case
    # Four summaries contain five scored condition entries in total.
    assert main(args, wiring) == 0
    names = set()
    for path in (root / 'out').glob('*_summary.json'):
        names.update(json.loads(path.read_text()))
    assert names == {'c1', 'all_terms', 'oracle', 'random_bank', 'adapter_only'}


def test_final_calls_use_selected_settings(case, monkeypatch):
    root, args, wiring, *_ = case
    import eval.run_c1 as c1
    original = c1.run
    original_select = c1.select_settings
    recorded = []
    def select(*args):
        choices, rows = original_select(*args)
        choices['c1']['bias'], choices['all_terms']['bias'] = 1.0, 2.0
        Path(args[5]).write_text(json.dumps(choices))
        return choices, rows
    def record(*args, **kwargs):
        if (root / 'out/selection.json').exists():
            recorded.append((kwargs['conditions'], args[3], args[4]))
        return original(*args, **kwargs)
    monkeypatch.setattr(c1, 'run', record)
    monkeypatch.setattr(c1, 'select_settings', select)
    # Four calls use C1 settings for C1 and controls, independent all-terms bias, and no adapter bias.
    assert main(args, wiring) == 0
    choice = json.loads((root / 'out/selection.json').read_text())
    assert recorded == [(('c1',), choice['c1']['threshold'], choice['c1']['bias']),
                        (('all_terms',), None, choice['all_terms']['bias']),
                        (('oracle', 'random_bank'), choice['c1']['threshold'], choice['c1']['bias']),
                        (('adapter_only',), None, None)]


def test_gate_hits_have_only_ids_condition_and_hit(case):
    root, args, wiring, *_ = case
    # Four columns carry only the two IDs, condition and hit.
    assert main(args, wiring) == 0
    with (root / 'out/gate_hits.csv').open(newline='') as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ['clip_id', 'term_id', 'condition', 'hit']
        assert sum(row['condition'] == 'all_terms' for row in reader) == 2


def test_cache_repeats_same_generation_once():
    from scripts.run_c1_real import _dev_cache
    calls = []
    load, translate, counts = _dev_cache(lambda clip: object(), lambda p, t, b: calls.append((p, t, b)) or 'hyp_a')
    pose = load('clip_1')
    # Two equal requests have one miss, one hit, and one underlying call.
    assert translate(pose, [[1]], 1.0) == translate(load('clip_1'), [[1]], 1.0)
    assert len(calls) == 1 and counts == {'hits': 1, 'misses': 1}


def test_cache_keeps_biases_distinct():
    from scripts.run_c1_real import _dev_cache
    calls = []
    load, translate, counts = _dev_cache(lambda clip: object(), lambda p, t, b: calls.append(b) or 'hyp_a')
    pose = load('clip_1')
    translate(pose, [[1]], 1.0)
    translate(pose, [[1]], 2.0)
    # Two different biases require two underlying calls and two misses.
    assert calls == [1.0, 2.0] and counts == {'hits': 0, 'misses': 2}


def test_cache_shares_unbiased_generations():
    from scripts.run_c1_real import _dev_cache
    calls = []
    load, translate, counts = _dev_cache(lambda clip: object(), lambda p, t, b: calls.append(b) or 'hyp_a')
    pose = load('clip_1')
    translate(pose, None, 1.0)
    translate(pose, None, 2.0)
    # Two unbiased requests have one miss and one hit despite their bias arguments.
    assert calls == [1.0] and counts == {'hits': 1, 'misses': 1}


def test_cached_and_uncached_selection_equal(case, monkeypatch):
    import scripts.run_c1_real as driver
    root, args, wiring, write, fields, dev, test = case
    dev.append(dict(clip_id='clip_9', signer_id='signer_1', article_id='article_1', term_id='dev_a', role='test'))
    write(root / 'dev.csv', fields, dev)
    with (root / 'references.csv').open('a', encoding='utf-8') as fh:
        fh.write('clip_9,hyp_a\n')
    with monkeypatch.context() as m:
        m.setattr(driver, '_dev_cache', lambda load, trans: (load, trans, {'hits': 0, 'misses': 0}))
        assert main(args, wiring) == 0
    baseline = json.loads((root / 'out/selection.json').read_text())
    other = list(args)
    other[other.index('--out') + 1] = str(root / 'out_2')
    assert main(other, wiring) == 0
    # Three dev clips, two biases and two thresholds yield identical complete choices.
    assert json.loads((root / 'out_2/selection.json').read_text()) == baseline


def test_final_generation_uses_uncached_translate(case):
    root, args, wiring, *_ = case
    calls = []
    def translate(pose, terms, bias):
        if (root / 'out/selection.json').exists():
            calls.append(pose)
        return 'hyp_a'
    assert main(args, (wiring[0], wiring[1], translate, wiring[3])) == 0
    # Two test clips times five generating conditions yield ten uncached calls.
    assert len(calls) == 2 * 5


def test_cache_is_fresh_for_each_driver_run(case):
    root, args, wiring, *_ = case
    calls = []
    def translate(pose, terms, bias):
        if pose in ('clip_3', 'clip_4'):
            calls.append(pose)
        return 'hyp_a'
    wrapped = (wiring[0], wiring[1], translate, wiring[3])
    assert main(args, wrapped) == 0
    first = len(calls)
    calls.clear()
    other = list(args)
    other[other.index('--out') + 1] = str(root / 'out_2')
    assert main(other, wrapped) == 0
    # Two fresh driver runs each perform the same positive number of dev misses.
    assert first > 0 and len(calls) == first


def test_integer_grid_bias_reaches_translate_as_float(case):
    root, args, wiring, *_ = case
    (root / 'grids.json').write_text('{"biases":[1],"thresholds":[0.5]}')
    biases = []
    def translate(pose, terms, bias):
        if terms is not None:
            biases.append(bias)
        return 'hyp_a'
    assert main(args, (wiring[0], wiring[1], translate, wiring[3])) == 0
    # One integer grid value is delivered as float 1.0 to each biased call.
    assert biases and all(isinstance(value, float) and value == 1.0 for value in biases)


def test_grid_hash_uses_original_bytes_and_values_are_converted(case):
    import hashlib
    root, args, wiring, *_ = case
    original = b'{"biases":[1,2],"thresholds":[0.5]}'
    (root / 'grids.json').write_bytes(original)
    assert main(args, wiring) == 0
    # Two integer biases are stored as floats, while the digest uses the original bytes.
    assert (root / 'out/grids.sha256').read_text().strip() == hashlib.sha256(original).hexdigest()
    used = json.loads((root / 'out/grids_used.json').read_text())
    assert used['biases'] == [1.0, 2.0] and all(isinstance(value, float) for value in used['biases'])
    assert (root / 'grids.json').read_bytes() == original


@pytest.mark.parametrize('bias', [True, '1'])
def test_invalid_bias_refused_before_output(case, bias):
    root, args, wiring, *_ = case
    (root / 'grids.json').write_text(json.dumps({'biases': [bias], 'thresholds': [0.5]}))
    # One boolean or string bias causes refusal before output creation.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_nested_token_lists_produce_distinct_cache_keys():
    from scripts.run_c1_real import _dev_cache
    calls = []
    load, translate, counts = _dev_cache(lambda clip: object(), lambda p, t, b: calls.append(t) or 'hyp_a')
    pose = load('clip_1')
    first, second = [[1, 2], [3]], [[1, 2], [4]]
    translate(pose, first, 1.0)
    translate(pose, second, 1.0)
    translate(pose, first, 1.0)
    # Two distinct nested token lists cause two misses; the repeated list is one hit.
    assert calls == [first, second] and counts == {'hits': 1, 'misses': 2}


@pytest.mark.parametrize('threshold', [1, True, '0.5'])
def test_non_float_threshold_refused_before_output(case, threshold):
    root, args, wiring, *_ = case
    (root / 'grids.json').write_text(json.dumps({'biases': [1], 'thresholds': [threshold]}))
    # One non-float threshold prevents output creation.
    assert main(args, wiring) == 1 and not (root / 'out').exists()


def test_stop_mode_records_selection_without_test_work(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    calls, translations = [], []
    def loader(clip):
        calls.append(clip)
        return clip
    def translate(pose, terms, bias):
        translations.append(pose)
        return 'hyp_a'
    assert main(args + ['--stop-after-selection'], (loader, wiring[1], translate, wiring[3])) == 0
    # Two selection files exist; zero test clips are loaded and zero test outputs exist.
    assert (root / 'out/selection.json').is_file() and (root / 'out/selection_inputs.json').is_file()
    assert not set(calls) & {'clip_5', 'clip_6', 'clip_7', 'clip_8'}
    assert not set(translations) & {'clip_7', 'clip_8'}
    assert not list((root / 'out').glob('*_rows.csv')) and not (root / 'out/gate_hits.csv').exists()


def test_stop_mode_needs_no_references(case, monkeypatch):
    root, args, wiring, *_ = case
    import eval.run_c1 as c1
    original = c1.run
    seen = []
    def record(*a, **kw):
        seen.append(kw['references_path'])
        return original(*a, **kw)
    monkeypatch.setattr(c1, 'run', record)
    (root / 'adapter').write_bytes(b'fake')
    idx = args.index('--references')
    del args[idx:idx + 2]
    # Six candidate evaluations all receive no references path.
    assert main(args + ['--stop-after-selection'], wiring) == 0
    assert len(seen) == 2 * (2 + 1) and all(value is None for value in seen)


def test_selection_mode_requires_references(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    idx = args.index('--references')
    del args[idx:idx + 2]
    # One missing required reference argument is refused before test output.
    assert main(args + ['--selection', str(root / 'out/selection.json')], wiring) == 1
    assert not (root / 'out/gate_hits.csv').exists()


def test_selection_mode_rejects_changed_grid_bytes(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    with (root / 'grids.json').open('a') as fh:
        fh.write(' ')
    # One added byte changes the recorded grid hash.
    assert main(args + ['--selection', str(root / 'out/selection.json')], wiring) == 1
    assert not (root / 'out/gate_hits.csv').exists()


@pytest.mark.parametrize('name', ['dev.csv', 'dev_terms.csv'])
def test_selection_mode_rejects_changed_inputs(case, name):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    with (root / name).open('a') as fh:
        fh.write('\n')
    # One added byte changes one of the seven recorded input hashes.
    assert main(args + ['--selection', str(root / 'out/selection.json')], wiring) == 1
    assert not (root / 'out/gate_hits.csv').exists()


def test_selection_mode_skips_tuning_and_uses_settings(case, monkeypatch):
    import eval.run_c1 as c1
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    choice = json.loads((root / 'out/selection.json').read_text())
    original = c1.run
    recorded = []
    def fail(*a, **kw):
        raise AssertionError('selection repeated')
    def record(*a, **kw):
        recorded.append((kw['conditions'], a[3], a[4]))
        return original(*a, **kw)
    monkeypatch.setattr(c1, 'select_settings', fail)
    monkeypatch.setattr(c1, 'run', record)
    assert main(args + ['--selection', str(root / 'out/selection.json')], wiring) == 0
    # Four test calls use the saved settings, with no tuning call.
    assert recorded == [(('c1',), choice['c1']['threshold'], choice['c1']['bias']),
                        (('all_terms',), None, choice['all_terms']['bias']),
                        (('oracle', 'random_bank'), choice['c1']['threshold'], choice['c1']['bias']),
                        (('adapter_only',), None, None)]


def test_selection_mode_refuses_existing_test_outputs(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    (root / 'out/gate_hits.csv').write_text('existing')
    # One existing test output prevents the test pass.
    assert main(args + ['--selection', str(root / 'out/selection.json')], wiring) == 1


def test_interrupted_tune_reuse_and_selection_refusal(case):
    import hashlib
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    out = root / 'out'
    out.mkdir()
    (out / 'grids_used.json').write_text((root / 'grids.json').read_text())
    (out / 'grids.sha256').write_text(hashlib.sha256((root / 'grids.json').read_bytes()).hexdigest() + '\n')
    # Exactly two matching grid artifacts are reusable; a completed selection is not.
    assert main(args + ['--stop-after-selection'], wiring) == 0
    assert main(args + ['--stop-after-selection'], wiring) == 1


def test_default_and_split_modes_produce_same_test_outputs(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args, wiring) == 0
    other = list(args)
    other[other.index('--out') + 1] = str(root / 'out_2')
    assert main(other + ['--stop-after-selection'], wiring) == 0
    assert main(other + ['--selection', str(root / 'out_2/selection.json')], wiring) == 0
    # Four row files, four summaries, and one gate file match byte-for-byte.
    for name in ('c1_rows.csv', 'all_terms_rows.csv', 'controls_rows.csv', 'adapter_only_rows.csv',
                 'c1_summary.json', 'all_terms_summary.json', 'controls_summary.json',
                 'adapter_only_summary.json', 'gate_hits.csv'):
        assert (root / 'out' / name).read_bytes() == (root / 'out_2' / name).read_bytes()


def test_tuning_progress_is_counts_only(case, capsys):
    import re
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    lines = capsys.readouterr().out.splitlines()
    progress = [line for line in lines if line.startswith('setting ')]
    # Two biases times (two thresholds plus all-terms) yield six progress lines.
    assert len(progress) == 2 * (2 + 1)
    assert all(re.fullmatch(r'setting \d+ total \d+ hits \d+ misses \d+', line) for line in progress)
    assert all(not any(term in line for term in ('zzqaa', 'zzqbb', 'zzqcc', 'zzqdd')) for line in lines)


def test_dev_accuracy_and_fp_equal_with_and_without_references(case, monkeypatch):
    import eval.run_c1 as c1
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    original = c1.run
    observed = []
    def record(*a, **kw):
        rows = original(*a, **kw)
        if kw['conditions'] in (('c1',), ('all_terms',)) and a[0][0]['clip_id'] == 'clip_3':
            stats = json.loads(Path(kw['summary_path']).read_text())[kw['conditions'][0]]
            reference_kwargs = dict(kw, references_path=root / 'references.csv', summary_path=root / 'comparison.json')
            reference_rows = original(*a, **reference_kwargs)
            reference_stats = json.loads((root / 'comparison.json').read_text())[kw['conditions'][0]]
            assert (sum(row['hit'] for row in rows) / len(rows), stats['false_positive_rate']) == (
                sum(row['hit'] for row in reference_rows) / len(reference_rows), reference_stats['false_positive_rate'])
            observed.append((sum(row['hit'] for row in rows) / len(rows), stats['false_positive_rate']))
        return rows
    monkeypatch.setattr(c1, 'run', record)
    assert main(args, wiring) == 0
    with_refs = list(observed)
    observed.clear()
    other = list(args)
    other[other.index('--out') + 1] = str(root / 'out_2')
    assert main(other + ['--stop-after-selection'], wiring) == 0
    # Six dev settings yield the same accuracy and false-positive rate in both paths.
    assert len(with_refs) == 6 and observed == with_refs


def test_selection_mode_rejects_settings_outside_grid(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    selection = root / 'out/selection.json'
    data = json.loads(selection.read_text())
    data['c1']['bias'] = 99.0
    selection.write_text(json.dumps(data))
    # One bias outside the two-value grid is refused before any test output.
    assert main(args + ['--selection', str(selection)], wiring) == 1
    assert not (root / 'out/gate_hits.csv').exists()


def test_selection_mode_rejects_file_outside_output(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    outside = root / 'outside.json'
    outside.write_bytes((root / 'out/selection.json').read_bytes())
    # One selection outside the output directory is refused.
    assert main(args + ['--selection', str(outside)], wiring) == 1
    assert not (root / 'out/gate_hits.csv').exists()


def test_default_mode_missing_references_keeps_parser_exit(case):
    root, args, wiring, *_ = case
    idx = args.index('--references')
    del args[idx:idx + 2]
    # The original required-argument parser exits with status 2 and creates no output.
    with pytest.raises(SystemExit) as exc:
        main(args, wiring)
    assert exc.value.code == 2 and not (root / 'out').exists()


def test_dev_scores_record_every_setting(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    scores = json.loads((root / 'out/dev_scores.json').read_text())
    # Two biases * two thresholds + two all-terms biases = six settings; all scores are 0 - 0.
    assert [(r['condition'], r['bias'], r['threshold']) for r in scores] == [
        ('c1', 1.0, 0.5), ('c1', 1.0, 0.8), ('c1', 2.0, 0.5), ('c1', 2.0, 0.8),
        ('all_terms', 1.0, None), ('all_terms', 2.0, None)]
    assert all(r['dev_accuracy'] == 0 and r['dev_false_positive_rate'] == 0 and r['objective'] == 0 for r in scores)


def test_dev_scores_choose_saved_winner(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    scores = json.loads((root / 'out/dev_scores.json').read_text())
    selection = json.loads((root / 'out/selection.json').read_text())
    for condition in ('c1', 'all_terms'):
        group = [row for row in scores if row['condition'] == condition]
        winner = min(group, key=lambda row: (-row['objective'], row['bias'], row['threshold'] if row['threshold'] is not None else 0))
        # All six scores are zero; the minimum bias and then threshold win.
        assert selection[condition]['bias'] == winner['bias'] == 1.0
        if condition == 'c1':
            assert selection[condition]['threshold'] == winner['threshold'] == 0.5


def test_dev_scores_detect_degenerate_tie(case, capsys):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    summary = json.loads((root / 'out/dev_scores_summary.json').read_text())
    selection = json.loads((root / 'out/selection.json').read_text())
    # Four equal C1 objectives and two equal all-terms objectives are degenerate ties.
    assert summary['c1']['n_settings'] == 4 and summary['all_terms']['n_settings'] == 2
    assert summary['c1']['degenerate_tie'] is True and summary['all_terms']['degenerate_tie'] is True
    assert selection['c1']['bias'] == 1.0 and selection['c1']['threshold'] == 0.5
    assert 'degenerate_tie condition=c1' in capsys.readouterr().out


def test_dev_scores_interior_optimum(case, monkeypatch):
    import eval.run_c1 as c1
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    (root / 'grids.json').write_text('{"biases":[1.0,2.0,3.0],"thresholds":[0.4,0.6,0.8]}')
    def fake_run(*a, **kw):
        condition = kw['conditions'][0]
        good = a[4] == 2.0 and (condition == 'all_terms' or a[3] == 0.6)
        Path(kw['summary_path']).write_text(json.dumps({condition: {'false_positive_rate': 0.0}}))
        return [{'hit': int(good)}, {'hit': int(good)}]
    monkeypatch.setattr(c1, 'run', fake_run)
    assert main(args + ['--stop-after-selection'], wiring) == 0
    result = json.loads((root / 'out/dev_scores_summary.json').read_text())
    # One interior setting scores 2/2 = 1; all other C1 settings score 0.
    assert result['c1'] == {'n_settings': 9, 'best_objective': 1.0, 'min_objective': 0.0,
                            'degenerate_tie': False, 'bias_at_edge': False, 'threshold_at_edge': False}


@pytest.mark.parametrize('bias,threshold', [(1.0, 0.4), (3.0, 0.8)])
def test_dev_scores_edge_flags(case, monkeypatch, bias, threshold):
    import eval.run_c1 as c1
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    (root / 'grids.json').write_text('{"biases":[1.0,2.0,3.0],"thresholds":[0.4,0.6,0.8]}')
    def fake_run(*a, **kw):
        condition = kw['conditions'][0]
        good = a[4] == bias and (condition == 'all_terms' or a[3] == threshold)
        Path(kw['summary_path']).write_text(json.dumps({condition: {'false_positive_rate': 0.0}}))
        return [{'hit': int(good)}]
    monkeypatch.setattr(c1, 'run', fake_run)
    assert main(args + ['--stop-after-selection'], wiring) == 0
    result = json.loads((root / 'out/dev_scores_summary.json').read_text())
    # Each chosen bias and threshold is the first or last of three grid values.
    assert result['c1']['bias_at_edge'] is True and result['c1']['threshold_at_edge'] is True
    assert result['all_terms']['bias_at_edge'] is True and result['all_terms']['threshold_at_edge'] is None


def test_dev_scores_interrupted_tune_guard(case):
    import hashlib
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    out = root / 'out'
    out.mkdir()
    (out / 'grids_used.json').write_text((root / 'grids.json').read_text())
    (out / 'grids.sha256').write_text(hashlib.sha256((root / 'grids.json').read_bytes()).hexdigest() + '\n')
    (out / 'dev_scores.json').write_text('[]\n')
    # Three matching tune artifacts can be reused; a completed selection cannot.
    assert main(args + ['--stop-after-selection'], wiring) == 0
    assert main(args + ['--stop-after-selection'], wiring) == 1


def test_dev_scores_exclude_term_and_sentence_values(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    scores = (root / 'out/dev_scores.json').read_text()
    # Four synthetic term values and the one fake output occur zero times.
    assert not any(value in scores for value in ('zzqaa', 'zzqbb', 'zzqcc', 'zzqdd', 'hyp_a'))


def test_dev_scores_preserve_previous_selection_bytes(case):
    root, args, wiring, *_ = case
    (root / 'adapter').write_bytes(b'fake')
    assert main(args + ['--stop-after-selection'], wiring) == 0
    # All objectives are 0, so the previous selector chooses bias 1 and C1 threshold 0.5.
    expected = {'c1': {'condition': 'c1', 'bias': 1.0, 'threshold': 0.5},
                'all_terms': {'condition': 'all_terms', 'bias': 1.0}}
    assert (root / 'out/selection.json').read_text() == json.dumps(expected, indent=2) + '\n'
