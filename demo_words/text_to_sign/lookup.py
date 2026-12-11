"""Look up single-word signs in an explicitly supplied CSV index."""

import csv
import difflib
from pathlib import Path


COLUMNS = ("gloss", "clip_path", "landmark_path", "signer_id", "n_frames", "hand_visibility")


def normalise(text):
    return " ".join(text.strip().casefold().split())


def load_index(path):
    index = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or len(reader.fieldnames) != len(COLUMNS) or set(reader.fieldnames) != set(COLUMNS):
            raise ValueError(f"CSV columns must be exactly {', '.join(COLUMNS)}; got {reader.fieldnames!r}")
        for row in reader:
            index.setdefault(normalise(row["gloss"]), []).append(row)
    return index


def text_to_sign(word, index):
    result = {"status": "invalid_input", "clip_path": None, "landmark_path": None,
              "variants": [], "message": "enter a valid word of at most 100 characters", "suggestions": []}
    if not isinstance(word, str) or len(word) > 100:
        return result
    query = normalise(word)
    if not query or not any(character.isalpha() for character in query):
        return result
    if len(query.split()) > 1:
        result.update(status="single_word_only", message="enter one word only")
        return result
    matches = index.get(query, [])
    if matches:
        result.update(status="ok", clip_path=matches[0]["clip_path"],
                      landmark_path=matches[0]["landmark_path"], variants=matches,
                      message="sign found")
        return result
    suggestions = difflib.get_close_matches(query, (key for key in index if key != query), n=3)
    result.update(status="not_available", message="no sign stored for this word",
                  suggestions=[f"did you mean {item}" for item in suggestions])
    return result
