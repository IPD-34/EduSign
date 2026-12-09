"""Copy scaling results and, when available, plot confidence intervals."""
import argparse
import csv
import math
from pathlib import Path

COLUMNS = ('label', 'n_train_clips', 'bleu', 'bleu_ci_low', 'bleu_ci_high',
           'chrf', 'chrf_ci_low', 'chrf_ci_high')


def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        if not set(COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError('missing scaling columns')
        rows = list(reader)
        if not rows:
            raise ValueError('empty scaling table')
        for row in rows:
            for key in COLUMNS[1:]:
                if not math.isfinite(float(row[key])):
                    raise ValueError('scaling values must be finite')
            for metric in ('bleu', 'chrf'):
                if not float(row[metric + '_ci_low']) <= float(row[metric]) <= float(row[metric + '_ci_high']):
                    raise ValueError('estimate outside confidence interval')
        return reader.fieldnames, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--zero-shot-bleu', type=float)
    parser.add_argument('--zero-shot-chrf', type=float)
    args = parser.parse_args(argv)
    fields, rows = read_table(args.csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'scaling.csv').open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available')
        print('DECISION NEEDED: Install matplotlib? Options: install it or retain CSV only.')
        return 0
    rows.sort(key=lambda row: float(row['n_train_clips']))
    for metric in ('bleu', 'chrf'):
        x = [float(row['n_train_clips']) for row in rows]
        y = [float(row[metric]) for row in rows]
        low = [v - float(row[metric + '_ci_low']) for row, v in zip(rows, y)]
        high = [float(row[metric + '_ci_high']) - v for row, v in zip(rows, y)]
        fig, ax = plt.subplots()
        ax.errorbar(x, y, yerr=[low, high], marker='o')
        baseline = getattr(args, 'zero_shot_' + metric)
        if baseline is not None:
            ax.axhline(baseline, label='zero-shot')
            ax.legend()
        ax.set_xlabel('n_train_clips')
        ax.set_ylabel(metric)
        fig.savefig(args.output_dir / (metric + '.png'))
        plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
