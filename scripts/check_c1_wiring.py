"""Check saved and repeated C1 outputs without printing their text."""
import argparse
import contextlib
import csv
import io
from pathlib import Path
import sys


def read_selected(path, condition, n):
    if n < 1:
        raise ValueError('n must be positive')
    selected = {}
    with path.open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if not {'id', 'condition', 'hypothesis'} <= set(reader.fieldnames or []):
            raise ValueError('predictions CSV missing required columns')
        for row in reader:
            if row['condition'] == condition and row['id'] not in selected:
                selected[row['id']] = row['hypothesis']
                if len(selected) == n:
                    break
    if len(selected) != n:
        raise ValueError('predictions CSV has fewer than n distinct ids')
    return selected


def check(selected, config, adapter, pose_dir):
    # Imports and model startup are deferred until all input guards have passed.
    from core.infer import load_model
    from eval.run_c1 import make_real_wiring
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        translator = load_model(adapter, config_path=config)
        pose_loader, _, translate_fn, _ = make_real_wiring(pose_dir, translator)
        matched = deterministic = 0
        mismatches = []
        for clip_id, saved in selected.items():
            raw = pose_loader(clip_id)
            first = translate_fn(raw, None, None)
            second = translate_fn(raw, None, None)
            matched += first == saved
            deterministic += first == second
            if first != saved:
                mismatches.append((clip_id, len(saved.split()), len(first.split())))
    return matched, deterministic, mismatches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'adapter', 'pose-dir', 'predictions'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--condition', default='real')
    parser.add_argument('--n', type=int, default=10)
    args = parser.parse_args(argv)
    if not Path(args.predictions).is_file() or not Path(args.pose_dir).is_dir() or not Path(args.config).is_file():
        parser.exit(2, 'missing predictions, pose directory or config\n')
    try:
        selected = read_selected(Path(args.predictions), args.condition, args.n)
    except (OSError, ValueError, csv.Error):
        parser.exit(2, 'invalid predictions CSV or insufficient distinct ids\n')
    matched, deterministic, mismatches = check(selected, args.config, args.adapter, args.pose_dir)
    print(f'n={args.n}')
    print(f'matched_saved={matched}')
    print(f'deterministic={deterministic}')
    for clip_id, saved_count, new_count in mismatches:
        print(f'{clip_id} {saved_count} {new_count}')
    return 0 if matched == args.n and deterministic == args.n else 1


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
