"""Corpus-level translation metrics for EduSign.

BLEU and chrF replicate the calls in eval_translation.py (cmd_score), which the
baseline numbers were produced with:

    sacrebleu.corpus_bleu(hyps, [refs]).score
    sacrebleu.corpus_chrf(hyps, [refs]).score

Settings: sacrebleu defaults only. BLEU uses the "13a" tokenizer, exponential
smoothing, case-sensitive, no lowercasing. chrF uses character n-gram order 6,
word order 0, beta 2, case-sensitive. No preprocessing is applied to hyps or
refs: the caller passes the strings as they are (eval_translation.py only
strips whitespace when reading its input files, which is the caller's job).
Scores are on a 0-100 scale. One reference per hypothesis.

ROUGE-L: rouge-score RougeScorer(['rougeL'], use_stemmer=False). Mean per-clip
LCS F1, multiplied by 100. Its default tokenizer LOWERCASES and splits on
non-ASCII-alphanumeric characters ([^a-z0-9]+); no stemming or sentence splitting.
Empty predictions score zero. This replaces the historical `rouge` package;
old ROUGE-L results must be recomputed before comparison. BLEU/chrF retain case.
"""
import sacrebleu


def _check(hyps, refs):
    if len(hyps) != len(refs):
        raise ValueError(f"hyps and refs differ in length: {len(hyps)} vs {len(refs)}")
    if len(hyps) == 0:
        raise ValueError("empty input")


def corpus_bleu(hyps, refs):
    """Corpus BLEU (0-100), identical to sacrebleu.corpus_bleu(hyps, [refs]).score."""
    _check(hyps, refs)
    return sacrebleu.corpus_bleu(list(hyps), [list(refs)], tokenize="13a", lowercase=False,
                                smooth_method="exp", use_effective_order=False).score


def chrf(hyps, refs):
    """chrF (0-100), identical to sacrebleu.corpus_chrf(hyps, [refs]).score."""
    _check(hyps, refs)
    return sacrebleu.corpus_chrf(list(hyps), [list(refs)], char_order=6, word_order=0,
                                beta=2, remove_whitespace=True, eps_smoothing=False).score


def rouge_l(hyps, refs):
    """Mean rouge-score ROUGE-L F1 (0-100); lowercase, no stemming."""
    _check(hyps, refs)
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    return sum(scorer.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)) / len(hyps) * 100


METRICS = {"bleu": corpus_bleu, "chrf": chrf, "rouge_l": rouge_l}
SETTINGS = {
    "bleu": "sacrebleu corpus BLEU; 13a; exp smoothing; case-sensitive; effective_order=False",
    "chrf": "sacrebleu corpus chrF; char_order=6; word_order=0; beta=2; case-sensitive",
    "rouge_l": "rouge-score rougeL; mean clip F1 x100; lowercase ASCII alphanumeric; no stemming",
}
