import os
import random
import time
from pathlib import Path

import pytest

from lookup import load_index, normalise, text_to_sign


@pytest.fixture(scope="module")
def index():
    path = os.environ.get("SIGN_INDEX_CSV")
    if not path or not Path(path).is_file():
        pytest.skip("SIGN_INDEX_CSV is unset or does not point to an existing file")
    return load_index(path)


def test_each_gloss(index):
    for gloss, variants in index.items():
        for row in variants:
            result = text_to_sign(row["gloss"], index)
            assert result["clip_path"] == row["clip_path"]


def test_case_and_spaces(index):
    for gloss in index:
        expected = text_to_sign(gloss, index)
        for value in (gloss.upper(), gloss.lower(), gloss.swapcase(), "  " + gloss + "  "):
            assert text_to_sign(value, index) == expected


def test_unknown_and_suggestions(index):
    word = "unlikelyunknownwordxyz"
    while normalise(word) in index:
        word += "z"
    result = text_to_sign(word, index)
    assert result["status"] == "not_available"
    assert result["message"] == "no sign stored for this word"
    assert len(result["suggestions"]) <= 3
    assert all(s.startswith("did you mean ") and normalise(s.removeprefix("did you mean ")) != normalise(word)
               for s in result["suggestions"])


@pytest.mark.parametrize("value", ["", " ", "!!!", "x" * 500, "12345"])
def test_invalid(index, value):
    result = text_to_sign(value, index)
    assert result["status"] == "invalid_input"
    assert result["message"]


def test_two_words(index):
    assert text_to_sign("two words", index)["status"] == "single_word_only"


def test_lookup_speed(index):
    words = list(index)
    if not words:
        pytest.skip("the configured sign index has no glosses")
    rng = random.Random(0)
    queries = [rng.choice(words) for _ in range(1000)]
    start = time.perf_counter()
    for word in queries:
        text_to_sign(word, index)
    assert time.perf_counter() - start < 1.0
