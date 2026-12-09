"""Generate an index of experiment YAML files and documented Kaggle commands."""
import argparse
from pathlib import Path

import yaml

SMOKE = 'experiments/kaggle_smoke.yaml'


def commands(document):
    candidates = [line for line in document.splitlines()
                  if line.lstrip().startswith('"$EDUSIGN_TRAIN_VENV/bin/python" -B') and SMOKE in line]
    groups = [
        [line for line in candidates if 'scripts/kaggle_preflight.py' in line],
        [line for line in candidates if 'notebooks/kaggle_run.py' in line and '--dry-run' in line],
        [line for line in candidates if 'notebooks/kaggle_run.py' in line and '--dry-run' not in line and '--finalize' not in line],
        [line for line in candidates if 'notebooks/kaggle_run.py' in line and '--finalize' in line],
    ]
    if any(len(group) != 1 for group in groups):
        return None
    return [group[0] for group in groups]


def render(files, document):
    selected = commands(document)
    lines = ['# Experiments', '', '| file | profile | mode | train manifest | eval manifest | adapter variable | extraction_gpus |',
             '|---|---|---|---|---|---|---|']
    details = []
    for path in sorted(files, key=lambda p: p.name):
        source = path.read_text(encoding='utf-8')
        try:
            config = yaml.safe_load(source)
        except yaml.YAMLError as exc:
            raise ValueError(f'{path.name}: YAML parse error') from exc
        if not isinstance(config, dict):
            raise ValueError(f'{path.name}: YAML must be a mapping')
        run = config.get('run')
        run = run if isinstance(run, dict) else {}
        values = [path.name, config.get('profile', 'none'), config.get('mode', 'none'),
                  run.get('train_manifest', 'none'), run.get('eval_manifest', run.get('manifest', 'none')),
                  'EDUSIGN_EVAL_ADAPTER' if 'EDUSIGN_EVAL_ADAPTER' in source else 'none',
                  config.get('extraction_gpus', 'default 1')]
        lines.append('| ' + ' | '.join(str(v).replace('|', '\\|') for v in values) + ' |')
        details += ['', '## ' + path.name, '']
        if 'kaggle_inputs' not in config:
            details.append('not a kaggle_run.py config')
        elif selected is None:
            details.append('DECISION NEEDED: Which documented preflight, dry-run, real-run and finalize commands should be used? Options: resolve duplicate or missing examples, or provide exact commands.')
        else:
            details += ['```bash'] + [line.replace(SMOKE, 'experiments/' + path.name) for line in selected] + ['```']
    return '\n'.join(lines + details) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        output = render(Path('experiments').glob('*.yaml'), Path('docs/kaggle_setup.md').read_text(encoding='utf-8'))
        Path('experiments/README_GENERATED.md').write_text(output, encoding='utf-8')
        if 'DECISION NEEDED:' in output:
            print('DECISION NEEDED: resolve duplicate or missing command examples.')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
