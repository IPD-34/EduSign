"""Produce numeric and explicitly allowed metadata tables from supplied results."""
import argparse
import csv
import json
import math
from pathlib import Path

import yaml

ROLES = ('final_summary', 'baseline_summary', 'gate_g1', 'gate_g2', 'gate_g3',
         'c4', 'latency', 'ablation', 'scaling_csv')
ALLOWED = {'label', 'profile', 'system', 'condition', 'signer_id', 'article_id',
           'term_id', 'verdict', 'metric', 'name', 'split', 'status'}
CAP = 2000


def number(value):
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def guard(value):
    if isinstance(value, str) and (len(value) > 80 or len(value.split()) > 6):
        raise ValueError('kept string exceeds text limit')


def flatten(value, path='', final_key=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f'{path}.{key}' if path else str(key), str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from flatten(child, f'{path}[{index}]', final_key)
    else:
        keep = number(value) or (isinstance(value, str) and final_key in ALLOWED)
        if keep:
            guard(value)
        yield path, value, keep


def json_rows(path):
    entries = list(flatten(json.loads(path.read_text(encoding='utf-8'))))
    return [(key, value) for key, value, keep in entries if keep], sum(not keep for _, _, keep in entries)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        rows = list(reader)
    def numeric_column(field):
        if not rows:
            return False
        try:
            return all(math.isfinite(float(row[field])) for row in rows)
        except (ValueError, TypeError):
            return False
    kept = [field for field in fields if field == 'label' or numeric_column(field)]
    result = []
    for index, row in enumerate(rows):
        for field in kept:
            value = row[field] if field == 'label' else float(row[field])
            guard(value)
            result.append((f'[{index}].{field}', value))
    return result, len(fields) - len(kept)


def build(config):
    data = yaml.safe_load(config.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('roles'), dict):
        raise ValueError('config requires roles mapping')
    roles = data['roles']
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise ValueError('unknown role: ' + ', '.join(sorted(unknown)))
    paths = {}
    for role, source in roles.items():
        path = Path(source)
        paths[role] = path if path.is_absolute() else config.parent / path
    if any(not path.is_file() for path in paths.values()):
        raise ValueError('listed file missing')
    result = {}
    for role, path in paths.items():
        rows, dropped = csv_rows(path) if role == 'scaling_csv' else json_rows(path)
        result[role] = {'rows': rows[:CAP], 'dropped': dropped, 'omitted': max(0, len(rows) - CAP)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = build(args.config)
        lines = ['# Paper assets']
        for role, info in result.items():
            lines += ['', '## ' + role, '', '| field | value |', '|---|---|']
            for field, value in info['rows']:
                escape = lambda v: str(v).replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')
                lines.append(f'| {escape(field)} | {escape(value)} |')
            lines += ['', f"Dropped: {info['dropped']}"]
            if info['omitted']:
                lines.append(f"TRUNCATED, {info['omitted']} rows omitted")
        missing = [role for role in ROLES if role not in result]
        lines += ['', '## NOT PROVIDED', ''] + [f'- {role}' for role in missing]
        payload = {'roles': result, 'not_provided': missing}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / 'paper_assets.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        (args.out_dir / 'paper_assets.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for role, info in result.items():
            print(f"{role}: dropped {info['dropped']}")
            if info['omitted']:
                print(f"TRUNCATED, {info['omitted']} rows omitted")
    except (ValueError, OSError, yaml.YAMLError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
