"""Run C1 using caller-supplied inputs and grids."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import traceback


def _read_csv(path, columns, *, only_columns=False):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if not set(columns) <= set(reader.fieldnames or []):
            raise ValueError('missing columns')
        return [{key: row[key] for key in columns} for row in reader] if only_columns else list(reader)


def _dev_cache(pose_loader, translate_fn):
    poses, generations = {}, {}
    counts = {'hits': 0, 'misses': 0}
    def load(clip_id):
        if clip_id not in poses:
            poses[clip_id] = pose_loader(clip_id)
        return poses[clip_id]
    def translate(pose, bias_terms, bias):
        key = (id(pose), tuple(tuple(term) for term in bias_terms), bias) if bias_terms is not None else (id(pose), None, None)
        if key in generations:
            counts['hits'] += 1
        else:
            counts['misses'] += 1
            generations[key] = translate_fn(pose, bias_terms, bias)
        return generations[key]
    return load, translate, counts


def main(argv, wiring=None):
    parser = argparse.ArgumentParser()
    for name in ('config', 'adapter', 'pose-dir', 'dev-manifest', 'test-manifest',
                 'dev-terms', 'test-terms', 'grids', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--references')
    parser.add_argument('--include-prepend', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stop-after-selection', action='store_true')
    mode.add_argument('--selection')
    args = parser.parse_args(argv)
    if args.include_prepend and not args.selection:
        parser.error('--include-prepend requires --selection')
    if not args.stop_after_selection and not args.selection and args.references is None:
        parser.error('the following arguments are required: --references')
    stage = 'output_guard'
    try:
        out = Path(args.out)
        if out.exists() and not out.is_dir():
            raise ValueError('output unavailable')
        existing = {p.name for p in out.iterdir()} if out.exists() else set()
        if args.selection:
            selection_path = Path(args.selection).resolve()
            if selection_path.parent != out.resolve():
                raise ValueError('selection outside output')
            required = {'grids_used.json', 'grids.sha256', 'selection_inputs.json', selection_path.name}
            if existing not in (required, required | {'dev_scores.json', 'dev_scores_summary.json'}):
                raise ValueError('output unavailable')
        elif args.stop_after_selection:
            if existing not in (set(), {'grids_used.json', 'grids.sha256'},
                                {'grids_used.json', 'grids.sha256', 'dev_scores.json'}):
                raise ValueError('output unavailable')
        elif existing:
            raise ValueError('output unavailable')
        stage = 'grid_validation'
        grids_bytes = Path(args.grids).read_bytes()
        grids = json.loads(grids_bytes)
        if not isinstance(grids.get('biases'), list) or not grids['biases'] or not isinstance(grids.get('thresholds'), list) or not grids['thresholds']:
            raise ValueError('empty grid')
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in grids['biases']):
            raise ValueError('invalid bias')
        grids['biases'] = [float(value) for value in grids['biases']]
        if any(not isinstance(value, float) or not math.isfinite(value) for value in grids['thresholds']):
            raise ValueError('invalid threshold')
        stage = 'input_validation'
        columns = ('clip_id', 'signer_id', 'article_id', 'term_id', 'role')
        dev = _read_csv(args.dev_manifest, columns)
        test_metadata = _read_csv(args.test_manifest, ('clip_id', 'term_id', 'role') if args.stop_after_selection else columns,
                                  only_columns=args.stop_after_selection)
        dev_terms_rows = _read_csv(args.dev_terms, ('term_id', 'term'))
        test_terms_rows = _read_csv(args.test_terms, ('term_id', 'term'))
        dev_terms = {r['term_id']: r['term'] for r in dev_terms_rows}
        test_terms = {r['term_id']: r['term'] for r in test_terms_rows}
        if len(dev_terms) != len(dev_terms_rows) or len(test_terms) != len(test_terms_rows):
            raise ValueError('duplicate term')
        if any(r['term_id'] not in dev_terms for r in dev) or any(r['term_id'] not in test_terms for r in test_metadata):
            raise ValueError('missing term')
        if set(dev_terms) & set(test_terms) or set(dev_terms.values()) & set(test_terms.values()):
            raise ValueError('term overlap')
        for rows in (dev, test_metadata):
            if any(r['role'] not in ('test', 'confirmation') for r in rows):
                raise ValueError('invalid role')
            if {r['clip_id'] for r in rows if r['role'] == 'test'} & {r['clip_id'] for r in rows if r['role'] == 'confirmation'}:
                raise ValueError('role overlap')
        if {r['clip_id'] for r in dev} & {r['clip_id'] for r in test_metadata}:
            raise ValueError('clip overlap')
        from core.runtime import read_config
        seed = read_config(args.config)['seed']
        if not args.stop_after_selection and (not args.references or not Path(args.references).is_file()):
            raise ValueError('missing references')
        stage = 'selection_validation'
        checksum = hashlib.sha256(grids_bytes).hexdigest()
        input_paths = {'dev_manifest': args.dev_manifest, 'test_manifest': args.test_manifest,
                       'dev_terms': args.dev_terms, 'test_terms': args.test_terms, 'grids': args.grids,
                       'adapter': args.adapter, 'config': args.config}
        hashes = {key: hashlib.sha256(Path(path).read_bytes()).hexdigest() for key, path in input_paths.items()} if (args.stop_after_selection or args.selection) else None
        if args.selection:
            if (out / 'grids.sha256').read_text(encoding='utf-8').strip() != checksum:
                raise ValueError('grid hash mismatch')
            if json.loads((out / 'grids_used.json').read_text(encoding='utf-8')) != grids:
                raise ValueError('grid values mismatch')
            if json.loads((out / 'selection_inputs.json').read_text(encoding='utf-8')) != hashes:
                raise ValueError('input hash mismatch')
            selection = json.loads(selection_path.read_text(encoding='utf-8'))
            if (selection['c1']['condition'] != 'c1' or selection['all_terms']['condition'] != 'all_terms'
                    or not isinstance(selection['c1']['bias'], float) or not isinstance(selection['all_terms']['bias'], float)
                    or not isinstance(selection['c1']['threshold'], float)
                    or selection['c1']['bias'] not in grids['biases'] or selection['all_terms']['bias'] not in grids['biases']
                    or selection['c1']['threshold'] not in grids['thresholds']):
                raise ValueError('selection outside grid')
        else:
            if existing and ((out / 'grids.sha256').read_text(encoding='utf-8').strip() != checksum or
                             json.loads((out / 'grids_used.json').read_text(encoding='utf-8')) != grids):
                raise ValueError('interrupted grid mismatch')
            out.mkdir(parents=True, exist_ok=True)
            if not existing:
                (out / 'grids_used.json').write_text(json.dumps(grids, allow_nan=False, indent=2) + '\n', encoding='utf-8')
                (out / 'grids.sha256').write_text(checksum + '\n', encoding='utf-8')
        stage = 'model_wiring'
        from core.c1_match import TermBank
        from eval.run_c1 import make_real_wiring, run, select_settings, write_csv
        if wiring is None:
            from core.infer import load_model, preflight_prepend_raw
            wiring = make_real_wiring(args.pose_dir, load_model(args.adapter, config_path=args.config))
            prepend_preflight = preflight_prepend_raw
        else:
            prepend_preflight = wiring[4] if len(wiring) == 5 else None
        pose_loader, embed_fn, translate_fn, tokenize_fn = wiring[:4]
        def make_bank(rows):
            bank = TermBank()
            for row in rows:
                if row['role'] == 'confirmation':
                    bank.add(row['term_id'], embed_fn(pose_loader(row['clip_id'])))
            return bank
        stage = 'tuning'
        dev_rows = [r for r in dev if r['role'] == 'test']
        if args.selection:
            test = _read_csv(args.test_manifest, columns)
        else:
            dev_bank = make_bank(dev)
            dev_ids = sorted({r['term_id'] for r in dev_rows})
            cached_pose_loader, cached_translate_fn, cache_counts = _dev_cache(pose_loader, translate_fn)
            from core.session import atomic_json
            dev_scores = []
            progress = [0]
            total = len(grids['biases']) * (len(grids['thresholds']) + 1)
            with tempfile.TemporaryDirectory() as temp:
                summary = Path(temp) / 'summary.json'
                def evaluate(setting):
                    result = run(dev_rows, dev_terms, dev_bank, setting.get('threshold'), setting['bias'], seed,
                                 dev_ids, cached_pose_loader, embed_fn, cached_translate_fn, tokenize_fn,
                                 references_path=None,
                                 summary_path=summary, test_term_ids=dev_ids, conditions=(setting['condition'],))
                    stats = json.loads(summary.read_text(encoding='utf-8'))[setting['condition']]
                    accuracy = sum(row['hit'] for row in result) / len(result)
                    fp_rate = stats['false_positive_rate']
                    dev_scores.append({'condition': setting['condition'], 'bias': setting['bias'],
                                       'threshold': setting.get('threshold'), 'dev_accuracy': accuracy,
                                       'dev_false_positive_rate': fp_rate, 'objective': accuracy - fp_rate})
                    atomic_json(out / 'dev_scores.json', dev_scores)
                    progress[0] += 1
                    print(f"setting {progress[0]} total {total} hits {cache_counts['hits']} misses {cache_counts['misses']}", flush=True)
                    return accuracy, fp_rate
                selection_path = out / 'selection.json'
                _, test = select_settings(args.dev_manifest, dev_ids, grids['biases'], grids['thresholds'],
                                          evaluate, selection_path, (lambda: None) if args.stop_after_selection else lambda: _read_csv(args.test_manifest, columns))
            selected = json.loads(selection_path.read_text(encoding='utf-8'))
            score_summary = {}
            for condition in ('c1', 'all_terms'):
                objectives = [row['objective'] for row in dev_scores if row['condition'] == condition]
                tie = len(set(objectives)) == 1
                chosen = selected[condition]
                score_summary[condition] = {'n_settings': len(objectives), 'best_objective': max(objectives),
                                            'min_objective': min(objectives), 'degenerate_tie': tie,
                                            'bias_at_edge': chosen['bias'] in (grids['biases'][0], grids['biases'][-1]),
                                            'threshold_at_edge': (chosen['threshold'] in (grids['thresholds'][0], grids['thresholds'][-1])) if condition == 'c1' else None}
                if tie:
                    print(f'degenerate_tie condition={condition}')
            atomic_json(out / 'dev_scores_summary.json', score_summary)
            print(f"cache_hits={cache_counts['hits']} cache_misses={cache_counts['misses']}")
            del evaluate, cached_pose_loader, cached_translate_fn, cache_counts
            if args.stop_after_selection:
                (out / 'selection_inputs.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
                return 0
            selection = json.loads(selection_path.read_text(encoding='utf-8'))
        c1 = selection['c1']
        all_terms = selection['all_terms']
        test_rows = [r for r in test if r['role'] == 'test']
        test_ids = sorted({r['term_id'] for r in test_rows})
        if args.include_prepend:
            stage = 'prepend_preflight'
            if prepend_preflight is None or not test_rows:
                raise ValueError('preflight_missing=1')
            prepend_ids = tokenize_fn(' '.join(test_terms[term_id] for term_id in test_terms))
            prepend_preflight(pose_loader(test_rows[0]['clip_id']), prepend_ids)
        stage = 'test_bank'
        test_bank = make_bank(test)
        specifications = ((('c1',), c1['threshold'], c1['bias'], 'c1'),
                          (('all_terms',), None, all_terms['bias'], 'all_terms'),
                          (('oracle', 'random_bank'), c1['threshold'], c1['bias'], 'controls'),
                          (('adapter_only',), None, None, 'adapter_only'))
        if args.include_prepend:
            specifications += ((('prepend',), None, None, 'prepend'),)
        gate_rows = []
        for conditions, threshold, bias, name in specifications:
            stage = 'test_run'
            summary_path = out / (name + '_summary.json')
            term_ids = list(test_terms) if conditions == ('prepend',) else test_ids
            active_tokenize = (lambda text: prepend_ids) if conditions == ('prepend',) else tokenize_fn
            rows = run(test_rows, test_terms, test_bank, threshold, bias, seed, term_ids,
                       pose_loader, embed_fn, translate_fn, active_tokenize,
                       references_path=args.references, summary_path=summary_path,
                       test_term_ids=test_ids, conditions=conditions)
            stage = 'output_write'
            write_csv(rows, out / (name + '_rows.csv'))
            gate_rows.extend({key: row[key] for key in ('clip_id', 'term_id', 'condition', 'hit')} for row in rows)
            if name == 'all_terms':
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                summary['all_terms']['note'] = 'threshold, matched_term_id and cosine columns are not meaningful for this condition'
                summary_path.write_text(json.dumps(summary, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        with (out / 'gate_hits.csv').open('w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=('clip_id', 'term_id', 'condition', 'hit'))
            writer.writeheader()
            writer.writerows(gate_rows)
        print(f'dev_rows={len(dev_rows)} test_rows={len(test_rows)}')
        print(f'grids.sha256={checksum}')
        return 0
    except (OSError, ValueError, KeyError, TypeError, csv.Error, ZeroDivisionError) as exc:
        print('errors=1')
        print(f'exception={type(exc).__name__} stage={stage}')
        for frame in traceback.extract_tb(exc.__traceback__):
            print(f'{Path(frame.filename).name}:{frame.lineno}:{frame.name}')
        return 1


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main(None))
