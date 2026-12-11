"""Run injectable C1 conditions without retaining translated text."""
import csv
import json
from pathlib import Path
from eval.term_accuracy import hit, false_positive_count

FIELDS = ('clip_id', 'term_id', 'condition', 'bias', 'threshold', 'hit', 'matched_term_id', 'cosine')


def run(rows, term_texts, bank, threshold, bias, seed, all_term_ids, pose_loader, embed_fn, translate_fn, tokenize_fn, *, references_path=None, summary_path=None, test_term_ids=None, conditions=None):
    valid_conditions = ('adapter_only', 'c1', 'all_terms', 'oracle', 'random_bank', 'dev_scan')
    if conditions is None:
        conditions = valid_conditions
    elif not isinstance(conditions, tuple) or any(condition not in valid_conditions + ('prepend',) for condition in conditions):
        raise ValueError('invalid conditions')
    if references_path is not None and summary_path is None:
        raise ValueError('references_path and summary_path must be provided together')
    if references_path is not None:
        from eval.run_eval import read_references
        from eval.metrics import corpus_bleu, chrf
        references = read_references(references_path)
    if summary_path is not None:
        scored = {}
        if test_term_ids is None:
            raise ValueError('test_term_ids required for summary')
        test_terms = {term_id: term_texts[term_id] for term_id in test_term_ids}
        if len(test_terms) < 2:
            raise ValueError('at least two test terms required for false-positive rate')
    prepend_only = conditions == ('prepend',)
    prepend_ids = tokenize_fn(' '.join(term_texts[term_id] for term_id in all_term_ids)) if 'prepend' in conditions else None
    shuffled = None if prepend_only else bank.with_shuffled_terms(seed)
    output = []
    clip_predictions = {}
    for row in rows:
        clip, term = row['clip_id'], row['term_id']
        if summary_path is not None and term not in test_terms:
            raise ValueError('row term is not a test term')
        pose = pose_loader(clip)
        vector = None if prepend_only else embed_fn(pose)
        if all(condition in ('adapter_only', 'all_terms', 'prepend') for condition in conditions):
            normal = random = None
        else:
            normal = bank.match(vector, threshold)
            random = shuffled.match(vector, threshold)
        best = None if prepend_only else bank.best(vector)
        for condition in conditions:
            matched = normal if condition == 'c1' else random if condition == 'random_bank' else best if condition == 'dev_scan' else None
            terms = ([tokenize_fn(term_texts[matched[0]])] if matched and condition in ('c1', 'random_bank') else
                     [tokenize_fn(term_texts[t]) for t in all_term_ids] if condition == 'all_terms' else
                     [tokenize_fn(term_texts[term])] if condition == 'oracle' else None)
            actual_bias = bias if terms is not None else None
            if condition == 'dev_scan':
                prediction = None
            elif condition == 'prepend':
                key = (clip, condition)
                if key not in clip_predictions:
                    clip_predictions[key] = translate_fn(pose, None, None, prepend_ids=prepend_ids)
                prediction = clip_predictions[key]
            elif condition in ('adapter_only', 'all_terms', 'random_bank'):
                key = (clip, condition)
                if key not in clip_predictions:
                    clip_predictions[key] = translate_fn(pose, terms, actual_bias)
                prediction = clip_predictions[key]
            else:
                prediction = translate_fn(pose, terms, actual_bias)
            if summary_path is not None and prediction is not None:
                group = scored.setdefault(condition, {'hyps': [], 'refs': [], 'false_positive_count': 0})
                group['hyps'].append(prediction)
                if references_path is not None:
                    group['refs'].append(references[clip])
                group['false_positive_count'] += false_positive_count(prediction, term, test_terms)
            output.append(dict(clip_id=clip, term_id=term, condition=condition,
                               bias=actual_bias if actual_bias is not None else '',
                               threshold=threshold if condition in ('c1', 'random_bank') else '',
                               hit=int(hit(prediction, term_texts[term])) if prediction is not None else '',
                               matched_term_id=matched[0] if matched else '',
                               cosine=matched[1] if matched else ''))
    if summary_path is not None:
        summary = {}
        for condition, group in scored.items():
            count = len(group['hyps'])
            # False-positive rate = non-target term hits / (rows * (number of terms - 1)).
            rate = group['false_positive_count'] / (count * (len(test_terms) - 1))
            summary[condition] = {'rows': count, 'false_positive_count': group['false_positive_count'],
                                  'false_positive_rate': rate}
            if references_path is not None:
                summary[condition].update(bleu=corpus_bleu(group['hyps'], group['refs']),
                                          chrf=chrf(group['hyps'], group['refs']))
        Path(summary_path).write_text(json.dumps(summary, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    return output


def select_settings(dev_manifest_path, term_ids, biases, thresholds, evaluate, selection_path, test_reader):
    with open(dev_manifest_path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if 'term_id' not in (reader.fieldnames or []):
            raise ValueError('dev manifest requires term_id')
        dev_ids = {row['term_id'] for row in reader}
    if not set(term_ids) <= dev_ids:
        raise ValueError('non-dev term id')
    if not biases or not thresholds:
        raise ValueError('bias and threshold grids must be nonempty')
    choices = {}
    for condition in ('c1', 'all_terms'):
        candidates = []
        for bias_value in biases:
            for threshold_value in thresholds if condition == 'c1' else (None,):
                setting = {'condition': condition, 'bias': bias_value}
                if threshold_value is not None:
                    setting['threshold'] = threshold_value
                accuracy, false_positive_rate = evaluate(setting)
                candidates.append((accuracy - false_positive_rate, bias_value, threshold_value, setting))
        choices[condition] = min(candidates, key=lambda v: (-v[0], v[1], v[2] if v[2] is not None else 0))[3]
    Path(selection_path).write_text(json.dumps(choices, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    return choices, test_reader()


def write_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def make_real_wiring(pose_dir, translator):
    """Not exercised against a real model by tests; first real use is the real C1 run."""
    from core import infer, embed
    from eval import run_eval

    load_pose = run_eval.make_pose_loader(pose_dir)
    def pose_loader(clip_id):
        return run_eval.subsample.subsample_pose(load_pose(clip_id))

    def translate_fn(pose, bias_terms, bias, *, prepend_ids=None):
        if prepend_ids is not None:
            return infer.translate_prepend_raw(pose, prepend_ids)[0]
        if bias_terms is None:
            return infer.translate_raw(pose)[0]
        return infer.translate_raw(pose, bias_terms=bias_terms, bias=bias)[0]

    def tokenize_fn(term_text):
        return translator.model.mt5_tokenizer(term_text, add_special_tokens=False)['input_ids']

    return pose_loader, embed.embed_raw, translate_fn, tokenize_fn
