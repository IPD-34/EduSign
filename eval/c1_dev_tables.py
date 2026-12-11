"""Descriptive dev tables; no parameter selection."""
import argparse
import csv
import json


def threshold_table(rows, thresholds):
    if not rows:
        raise ValueError('empty rows')
    result = []
    for threshold in thresholds:
        matched = [r for r in rows if r['cosine'] != '' and float(r['cosine']) >= threshold]
        correct = sum(r['term_id'] == r['matched_term_id'] for r in matched)
        result.append({'threshold': threshold, 'n_matched': len(matched), 'match_rate': len(matched) / len(rows),
                       'precision': correct / len(matched) if matched else None, 'recall': correct / len(rows)})
    return result


def bias_table(rows):
    groups = {}
    for row in rows:
        if row['bias'] != '' and row['hit'] != '':
            groups.setdefault(row['bias'], []).append(int(row['hit']))
    return [{'bias': bias, 'accuracy': sum(values) / len(values)} for bias, values in sorted(groups.items())]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('csv')
    parser.add_argument('--threshold', type=float, action='append', default=[])
    args = parser.parse_args(argv)
    with open(args.csv, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    print(json.dumps({'thresholds': threshold_table(rows, args.threshold) if args.threshold else [],
                      'biases': bias_table(rows)}))


if __name__ == '__main__':
    main()
