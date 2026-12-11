"""Token runs match case-insensitively; only the last term token may gain s or es.

Non-ASCII letters are dropped.
"""
import re


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def hit(hypothesis, term):
    wanted = tokens(term)
    if not wanted:
        raise ValueError('term tokens must be nonempty')
    actual = tokens(hypothesis)
    for i in range(len(actual) - len(wanted) + 1):
        run = actual[i:i + len(wanted)]
        if run[:-1] == wanted[:-1] and run[-1] in (wanted[-1], wanted[-1] + 's', wanted[-1] + 'es'):
            return True
    return False


def false_positive_count(hypothesis, target_id, term_texts):
    return sum(hit(hypothesis, text) for term_id, text in term_texts.items()
               if term_id != target_id)
