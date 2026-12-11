import csv
import sys
from types import ModuleType

import pytest
from scripts import check_c1_wiring as check


@pytest.fixture
def setup_case(tmp_path, monkeypatch):
    predictions = tmp_path / 'input.csv'
    config = tmp_path / 'config.yaml'
    data = tmp_path / 'data'
    config.write_text('')
    data.mkdir()
    def write(rows, columns=('id', 'condition', 'hypothesis')):
        with predictions.open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    def argv(n=2, condition='real'):
        return ['--config', str(config), '--adapter', 'adapter_a', '--pose-dir', str(data),
                '--predictions', str(predictions), '--n', str(n), '--condition', condition]
    def fake(translator):
        infer = ModuleType('core.infer')
        c1 = ModuleType('eval.run_c1')
        infer.load_model = lambda adapter, config_path: 'model_a'
        c1.make_real_wiring = lambda directory, model: (lambda cid: cid, None, translator, None)
        monkeypatch.setitem(sys.modules, 'core.infer', infer)
        monkeypatch.setitem(sys.modules, 'eval.run_c1', c1)
    return tmp_path, write, argv, fake


def test_matches_and_filter_without_files(setup_case, capsys):
    folder, write, argv, fake = setup_case
    write([{'id': 'clip_0', 'condition': 'zeroed', 'hypothesis': 'hyp_z'},
           {'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_a'},
           {'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_unused'},
           {'id': 'clip_2', 'condition': 'real', 'hypothesis': 'hyp_b'}])
    fake(lambda raw, terms, bias: {'clip_1': 'hyp_a', 'clip_2': 'hyp_b'}[raw])
    before = set(folder.rglob('*'))
    assert check.main(argv()) == 0
    # Two selected ids both match and repeat identically: 2/2 and 2/2.
    assert capsys.readouterr().out == 'n=2\nmatched_saved=2\ndeterministic=2\n'
    assert set(folder.rglob('*')) == before


def test_mismatch_does_not_print_text(setup_case, capsys):
    _, write, argv, fake = setup_case
    write([{'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_a hyp_b'}])
    fake(lambda raw, terms, bias: 'hyp_c')
    assert check.main(argv(1)) == 1
    captured = capsys.readouterr()
    # One distinct clip, no match, stable output; saved has two tokens, new one.
    assert captured.out == 'n=1\nmatched_saved=0\ndeterministic=1\nclip_1 2 1\n'
    assert all(value not in captured.out + captured.err for value in ('hyp_a', 'hyp_b', 'hyp_c'))


def test_nondeterministic(setup_case, capsys):
    _, write, argv, fake = setup_case
    write([{'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_a'}])
    values = iter(['hyp_a', 'hyp_b'])
    fake(lambda raw, terms, bias: next(values))
    assert check.main(argv(1)) == 1
    # One saved match, zero deterministic outputs.
    assert capsys.readouterr().out == 'n=1\nmatched_saved=1\ndeterministic=0\n'


def test_insufficient_and_missing_columns(setup_case):
    _, write, argv, _ = setup_case
    write([{'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_a'}])
    with pytest.raises(SystemExit) as exc:
        check.main(argv())
    # Fewer than the requested two ids fails with code 2.
    assert exc.value.code == 2
    write([{'id': 'clip_1', 'condition': 'real'}], ('id', 'condition'))
    with pytest.raises(SystemExit) as exc:
        check.main(argv(1))
    # A missing column fails with code 2.
    assert exc.value.code == 2


@pytest.mark.parametrize('arg', ['--config', '--pose-dir', '--predictions'])
def test_missing_path_fails_before_loading(setup_case, arg):
    folder, write, argv, fake = setup_case
    write([{'id': 'clip_1', 'condition': 'real', 'hypothesis': 'hyp_a'}])
    fake(lambda *args: pytest.fail('must not translate'))
    args = argv(1)
    args[args.index(arg) + 1] = str(folder / 'missing')
    with pytest.raises(SystemExit) as exc:
        check.main(args)
    # Each missing required path fails with code 2.
    assert exc.value.code == 2
