"""Score full and duplicate-excluded subsets from the SAME in-memory predictions."""
import csv
from eval import reporting


def excluded_ids(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        key = next((key for key in ('clip_id', 'id', 'video filename') if key in fields), None)
        if key is None:
            raise ValueError('UNKNOWN duplicate ID column; need clip_id, id or video filename')
        return {reporting.clip_id(row[key]) for row in reader}


def summarize(rows, references, systems, seed, *, exclude_clips=None, **kwargs):
    result = reporting.summarize(rows, references, systems, seed, **kwargs)
    if exclude_clips:
        excluded = excluded_ids(exclude_clips)
        kept = [r for r in rows if r['clip_id'] not in excluded]
        if not kept:
            raise ValueError('duplicate exclusion leaves no evaluation clips')
        retained_ids = {r['clip_id'] for r in kept}
        filtered = {name: {cid: text for cid, text in pred.items() if cid in retained_ids} for name, pred in systems.items()}
        result['duplicate_views'] = {
            'all': {key: result[key] for key in ('n_clips', 'systems', 'comparisons')},
            'without_duplicates': reporting.summarize(kept, references, filtered, seed, **kwargs),
            'excluded_clips': len(rows) - len(kept)}
    return result
