"""Metrics-only strict/edge reports; consumes existing local predictions.

No model construction in this module. Resume/model runs use run_eval.py with
external progress paths. Frozen CSV schema is validated, never guessed. Stats
table count-column names must be explicitly configured after inspecting P1's
files. Signer-balanced CIs use within-signer paired clip bootstrap (1000/42).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import bootstrap, metrics, reporting
from eval.frozen import verify_hashes
from eval.gate_g1 import thresholds, verdict, validate_metadata
from eval.run_eval import read_references
from eval.local_progress import outside_repo
from eval.views import excluded_ids
from core.provenance import git_hash


def balanced_metric(tagged_hypotheses, references, metric):
    groups = {}
    for (hypothesis, signer), reference in zip(tagged_hypotheses, references):
        h, r = groups.setdefault(signer, ([], []))
        h.append(hypothesis)
        r.append(reference)
    if not groups:
        raise ValueError('empty signer-balanced population')
    return sum(metric(h, r) for h, r in groups.values()) / len(groups)


def balanced_summary(rows, references, systems, cached=None):
    signers = [r['signer_id'] for r in rows]
    refs = [references[r['clip_id']] for r in rows]
    aligned = {name: list(zip(reporting.align_predictions(rows, predictions), signers)) for name, predictions in systems.items()}
    result = {'systems': {}, 'comparisons': {}, 'n_signers': len(set(signers)),
              'bootstrap': 'paired clips within signer; equal mean of signer corpus scores', 'seed': 42, 'n_resamples': 1000}
    for name, hyps in aligned.items():
        result['systems'][name] = {key: (cached.interval(name, key, seed=42, strata=signers) if cached is not None else
            bootstrap.bootstrap_ci(hyps, refs, lambda h, r, fn=fn: balanced_metric(h, r, fn), seed=42, strata=signers))
            for key, fn in metrics.METRICS.items()}
    for control in ('real', 'zeroed', 'shuffled'):
        a, b = 'zero_shot_' + control, 'adapter_' + control
        result['comparisons'][control] = {key: (cached.paired(a, b, key, seed=42, strata=signers) if cached is not None else
            bootstrap.paired_bootstrap(aligned[a], aligned[b], refs, lambda h, r, fn=fn: balanced_metric(h, r, fn), seed=42, strata=signers))
            for key, fn in metrics.METRICS.items()}
    return result


def length_statistics(hyps, refs):
    h, r = [len(s.split()) for s in hyps], [len(s.split()) for s in refs]
    return {'mean_hypothesis_words': sum(h) / len(h), 'mean_reference_words': sum(r) / len(r),
            'length_ratio': sum(h) / sum(r) if sum(r) else None}


def frame_statistics(progress, rows):
    records = progress['completed']['real']
    capped = unknown = at_limit = 0
    for row in rows:
        record = records[row['clip_id']]
        original, observed = record['source_frames'], record['observed_frames']
        at_limit += observed >= 256
        if original is None and observed == 256:
            unknown += 1  # already-capped source without original n_frames
        else:
            capped += (original if original is not None else observed) > 256
    return {'n_clips': len(rows), 'clips_at_limit': at_limit, 'unknown_original_frames': unknown,
            'capped_clips': capped if not unknown else None,
            'capped_fraction': capped / len(rows) if not unknown else None}


def group_scores(rows, references, systems, columns):
    result = []
    for key in sorted({tuple(row[c] for c in columns) for row in rows}):
        selected = [r for r in rows if tuple(r[c] for c in columns) == key]
        ids = [r['clip_id'] for r in selected]
        values = {name: {m: fn([pred[c] for c in ids], [references[c] for c in ids])
                         for m, fn in metrics.METRICS.items()} for name, pred in systems.items()}
        deltas = {control: {m: values['adapter_' + control][m] - values['zero_shot_' + control][m]
                           for m in metrics.METRICS} for control in ('real', 'zeroed', 'shuffled')}
        result.append({**dict(zip(columns, key)), 'n_clips': len(ids), 'systems': values, 'deltas': deltas})
    return result


STAT_KEYS = {'signer': ['signer_id'], 'article': ['article_id'], 'signer_article': ['signer_id', 'article_id']}


def stats_sources(specs, rows):
    if not specs or set(specs) != set(STAT_KEYS):
        raise ValueError('UNKNOWN strict_stats_by_* schema: configure signer/article/signer_article mappings')
    result = {}
    for name, columns in STAT_KEYS.items():
        spec = specs[name]
        if not spec.get('count_column'):
            raise ValueError('UNKNOWN stats count column; inspect frozen source first')
        with open(spec['path'], newline='', encoding='utf-8-sig') as fh:
            source = list(csv.DictReader(fh))
        keyed = {tuple(r[c] for c in columns): r for r in source}
        if len(keyed) != len(source):
            raise ValueError('duplicate keys in frozen strict stats table')
        if set(keyed) != {tuple(row[c] for c in columns) for row in rows}:
            raise ValueError('frozen strict stats groups do not match selected population')
        table = {}
        for key, source_row in keyed.items():
            n = sum(tuple(r[c] for c in columns) == key for r in rows)
            if int(source_row[spec['count_column']]) != n:
                raise ValueError('frozen strict stats counts do not match selected clips')
            values = {spec['count_column']: n}
            for column in spec.get('numeric_columns', []):
                values[column] = float(source_row[column])
            for column in spec.get('id_columns', []):
                if column not in ('signer_id', 'article_id'):
                    raise ValueError('stats ID fields must be signer_id/article_id')
                values[column] = source_row[column]
            table[key] = values
        result[name] = table
    return result


def stats_tables(specs, rows, references, systems):
    sources = stats_sources(specs, rows)
    result = {}
    for name, columns in STAT_KEYS.items():
        result[name] = group_scores(rows, references, systems, columns)
        for row in result[name]:
            row['frozen_stats'] = sources[name][tuple(row[c] for c in columns)]
    return result


def flag_sources(path, columns=None):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if 'clip_id' not in (reader.fieldnames or []):
            raise ValueError('UNKNOWN clip_id column in frozen pose flags')
        flags = reporting.unique_rows(list(reader), 'clip_id')
    boolean = {'true', 'false', '0', '1'}
    selected_columns = []
    for column in columns if columns is not None else next(iter(flags.values()), {}):
        if column in ('clip_id', 'signer_id', 'article_id', 'split', 'group'):
            continue
        if not all(column in r and str(r[column]).lower() in boolean for r in flags.values()):
            if columns is not None:
                raise ValueError(f'configured Boolean flag column missing or invalid: {column}')
            continue  # numerical/text metadata is never copied into output
        selected_columns.append(column)
    if not selected_columns:
        raise ValueError('UNKNOWN boolean flag columns in frozen flags source')
    return flags, selected_columns


def flag_breakdowns(path, rows, references, systems, columns=None):
    flags, selected_columns = flag_sources(path, columns)
    selected = [row for row in rows if row['clip_id'] in flags]
    result = {'covered_clips': len(selected), 'missing_clips': len(rows) - len(selected), 'flags': {}}
    for column in selected_columns:
        subset = [row for row in selected if flags[row['clip_id']][column].lower() in ('true', '1')]
        ids = [r['clip_id'] for r in subset]
        result['flags'][column] = {'n_clips': len(ids), 'systems': {
            name: {m: fn([pred[c] for c in ids], [references[c] for c in ids]) for m, fn in metrics.METRICS.items()}
            for name, pred in systems.items()} if ids else {}}
    if not result['flags']:
        raise ValueError('UNKNOWN boolean flag columns in frozen flags source')
    return result


def markdown(result):
    lines = ['# Strict evaluation', '', '1000 resamples; seed 42; beam 4; 100 new tokens.',
             'Both corpus and signer-balanced verdicts are retained. No view is selected.', '']
    for name, view in result['views'].items():
        lines += [f'## {name}', '', f"Corpus: **{view['g1_full']['verdict']}**; "
                  f"signer-balanced: **{view['g1_signer_balanced']['verdict']}**; "
                  f"disagree: {view['verdicts_disagree']}", '', reporting.markdown(view['metrics'])]
        lines += ['### Signer-balanced scores', '', '| System | Metric | Mean | 95% CI |', '|---|---|---:|---|']
        for system, values in view['signer_balanced']['systems'].items():
            for metric, value in values.items():
                lines.append(f"| {system} | {metric} | {value['estimate']} | [{value['ci_low']}, {value['ci_high']}] |")
        lines += ['', '### Signer-balanced paired comparisons', '',
                  '| Control | Metric | Mean delta | 95% CI | p |', '|---|---|---:|---|---:|']
        for control, values in view['signer_balanced']['comparisons'].items():
            for metric, value in values.items():
                lines.append(f"| {control} | {metric} | {value['mean_delta']} | "
                             f"[{value['delta_ci_low']}, {value['delta_ci_high']}] | {value['p_value']} |")
        lines += ['', '### Per-signer deltas (adapter minus zero-shot)', '',
                  '| Signer | Clips | Control | BLEU | chrF | ROUGE-L |', '|---|---:|---|---:|---:|---:|']
        for row in view['per_signer']:
            for control, values in row['deltas'].items():
                lines.append(f"| {row['signer_id']} | {row['n_clips']} | {control} | "
                             f"{values['bleu']} | {values['chrf']} | {values['rouge_l']} |")
        lines += ['', '### Word counts', '', '| System | Mean hypothesis words | Mean reference words | Ratio |', '|---|---:|---:|---:|']
        for system, values in view['lengths'].items():
            lines.append(f"| {system} | {values['mean_hypothesis_words']} | {values['mean_reference_words']} | {values['length_ratio']} |")
    for role, table in result['stats_tables'].items():
        lines += ['', f'## Frozen stats: {role} (all strict clips)', '',
                  '| Article | Signer | Clips | System | BLEU | chrF | ROUGE-L |', '|---|---|---:|---|---:|---:|---:|']
        for row in table:
            for system, values in row['systems'].items():
                lines.append(f"| {row.get('article_id', 'all')} | {row.get('signer_id', 'all')} | {row['n_clips']} | {system} | "
                             f"{values['bleu']} | {values['chrf']} | {values['rouge_l']} |")
    lines += ['', '## Frame caps', '', 'null means UNKNOWN original frame count.', '',
              '| Run | Clips | Capped clips | Fraction | At observed limit | Unknown originals |', '|---|---:|---:|---:|---:|---:|']
    for role, values in result['frames'].items():
        lines.append(f"| {role} | {values['n_clips']} | {values['capped_clips']} | {values['capped_fraction']} | "
                     f"{values['clips_at_limit']} | {values['unknown_original_frames']} |")
    flags = result['flags']
    lines += ['', '## Pose flags', '', f"Covered clips: {flags['covered_clips']}; missing clips: {flags['missing_clips']}", '',
              '| Flag | Clips | System | BLEU | chrF | ROUGE-L |', '|---|---:|---|---:|---:|---:|']
    for flag, row in flags['flags'].items():
        if not row['systems']:
            lines.append(f"| {flag} | {row['n_clips']} | unavailable | | | |")
        for system, values in row['systems'].items():
            lines.append(f"| {flag} | {row['n_clips']} | {system} | {values['bleu']} | {values['chrf']} | {values['rouge_l']} |")
    return '\n'.join(lines) + '\n'


def build_report(rows, references, systems, *, limits, exclude_clips=None):
    expected = {role + '_' + control for role in ('zero_shot', 'adapter') for control in ('real', 'zeroed', 'shuffled')}
    if set(systems) != expected:
        raise ValueError('require zero-shot and adapter predictions for all three controls')
    for predictions in systems.values():
        reporting.align_predictions(rows, predictions)
    from eval.fast_bootstrap import CachedScores
    cached_all = CachedScores({name: reporting.align_predictions(rows, predictions)
                               for name, predictions in systems.items()},
                              [references[row['clip_id']] for row in rows])
    row_indices = {row['clip_id']: i for i, row in enumerate(rows)}
    views = {'all': rows}
    if exclude_clips:
        banned = excluded_ids(exclude_clips)
        views['without_duplicates'] = [r for r in rows if r['clip_id'] not in banned]
    result = {}
    for label, selected in views.items():
        if not selected:
            raise ValueError('duplicate exclusion leaves no strict clips')
        ids = {r['clip_id'] for r in selected}
        predictions = {name: {c: p[c] for c in ids} for name, p in systems.items()}
        cached = cached_all.subset([row_indices[row['clip_id']] for row in selected])
        summary = reporting.summarize(selected, references, predictions, 42, label=label, cached=cached)
        summary.pop('clip_ids', None)
        balanced = balanced_summary(selected, references, predictions, cached=cached)
        full_verdict = verdict(summary['comparisons']['adapter_real-minus-zero_shot_real']['metrics'], limits)
        balanced_verdict = verdict(balanced['comparisons']['real'], limits)
        result[label] = {'metrics': summary, 'signer_balanced': balanced,
                         'per_signer': group_scores(selected, references, predictions, ['signer_id']),
                         'g1_full': full_verdict, 'g1_signer_balanced': balanced_verdict,
                         'verdicts_disagree': full_verdict['verdict'] != balanced_verdict['verdict'],
                         'decision': 'No view selected; report both verdicts',
                         'lengths': {name: length_statistics([pred[r['clip_id']] for r in selected],
                                              [references[r['clip_id']] for r in selected]) for name, pred in predictions.items()}}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    from notebooks.kaggle_run import load_config
    cfg = load_config(args.config)
    if cfg.get('seed') != 42 or cfg.get('n_resamples') != 1000:
        raise ValueError('strict reporting requires seed 42 and 1000 resamples')
    required = [cfg['manifest'], cfg['exclude_clips'], cfg['flags']]
    if not cfg.get('stats_tables'):
        raise ValueError('UNKNOWN strict_stats_by_* schema; supply inspected stats_tables mappings')
    required += [s['path'] for s in cfg['stats_tables'].values()]
    hashes = verify_hashes(cfg['manifest_hashes'], required)
    from eval.week6_preflight import preflight, dry_run
    inventory = preflight(cfg)
    rows = inventory['rows'][cfg['group']]
    if args.dry_run:
        tables = stats_sources(cfg['stats_tables'], rows)
        _, columns = flag_sources(cfg['flags'], cfg.get('flag_columns'))
        result = dry_run(cfg, inventory)
        result['stats_groups'] = {name: len(table) for name, table in tables.items()}
        result['flag_columns'] = columns
        print(json.dumps(result))
        return result
    if cfg['group'] == 'strict' and len(rows) != 561:
        raise ValueError('frozen strict group must contain 561 clips')
    if cfg['group'] == 'strict' and {r['signer_id'] for r in rows} != {'P1', 'P27', 'P31'}:
        raise ValueError('frozen strict signer set differs from P1/P27/P31')
    refs = inventory['references']
    systems = {}
    bindings = []
    for role in ('zero_shot', 'adapter'):
        run = cfg['runs'][role]
        metadata = json.loads(Path(run['summary']).read_text())
        bindings.append(validate_metadata(metadata, rows, fine_tuned=role == 'adapter'))
        if set(metadata.get('systems', {})) != {'real', 'zeroed', 'shuffled'}:
            raise ValueError('strict run metadata must attest all three controls')
        if metadata.get('seed') != 42:
            raise ValueError('strict bootstrap/eval seed is fixed at 42')
        for control in ('real', 'zeroed', 'shuffled'):
            systems[role + '_' + control] = reporting.read_predictions(outside_repo(run['predictions'][control]), control)
    if any(bindings[0][key] != bindings[1][key] for key in ('checkpoint', 'seed', 'max_frames')):
        raise ValueError('strict baseline and adapter base/seed/frame cap differ')
    limits = thresholds(cfg['min_bleu_delta'], cfg['min_chrf_delta'], cfg['alpha'])
    if limits != thresholds():
        raise ValueError('strict G1 thresholds must remain +2 BLEU / +3 chrF / p<0.05')
    result = {'views': build_report(rows, refs, systems, limits=limits, exclude_clips=cfg['exclude_clips']),
              'stats_tables': stats_tables(cfg['stats_tables'], rows, refs, systems),
              'flags': flag_breakdowns(cfg['flags'], rows, refs, systems, cfg.get('flag_columns')),
              'frames': {role: frame_statistics(json.loads(outside_repo(cfg['runs'][role]['progress']).read_text()), rows)
                         for role in ('zero_shot', 'adapter')},
              'hashes': hashes, 'config': cfg, 'git_hash': git_hash(), 'seed': 42, 'thresholds': limits}
    path = Path(cfg['out'])
    if path.suffix != '.json':
        raise ValueError('strict output must be JSON with a Markdown companion')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    path.with_suffix('.md').write_text(markdown(result), encoding='utf-8')
    print(json.dumps({name: {'full': view['g1_full'], 'signer_balanced': view['g1_signer_balanced'],
                            'verdicts_disagree': view['verdicts_disagree']} for name, view in result['views'].items()}))
    return result


if __name__ == '__main__':
    main()
