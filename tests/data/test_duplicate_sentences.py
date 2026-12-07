"""data/find_duplicate_sentences.py on a tiny made-up fixture. Run: pytest tests/data/test_duplicate_sentences.py"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import find_duplicate_sentences as fd  # noqa: E402

# clip, article, split, made-up sentence
CLIPS = [
    ("a1", "1", "train", "The cat sat."),
    ("a2", "2", "val", "the CAT, sat!"),
    ("a3", "3", "test", "The   cat sat"),
    ("b1", "1", "train", "A bird flew"),
    ("b2", "1", "train", "a bird flew."),                 # same article only: not a group
    ("c1", "1", "train", "Hello world"),
    ("c2", "1", "train", "hello world!"),
    ("c3", "4", "strict", "Hello, world"),               # group of 3 spanning 2 articles
    ("d1", "2", "val", "Only here"),
    ("e1", "5", "test", "..."),                          # normalises to nothing: ignored
    ("e2", "6", "test", "?!"),
    ("f1", "7", "test", "well-known fact"),
    ("f2", "8", "val", "Well known fact"),               # punctuation becomes a space
]
SECRET_WORDS = ("cat", "bird", "hello", "world", "fact", "known")


def build_world(tmp_path):
    man = tmp_path / "manifests"
    man.mkdir()
    for split in fd.SPLITS:
        with open(man / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "article_id", "signer_id", "split"])
            w.writerows((c, a, "P1", s) for c, a, s, _ in CLIPS if s == split)
    with open(man / "eval300.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "article_id", "signer_id", "split"])
        w.writerow(["a3", "3", "P1", "test"])
    videos = tmp_path / "videos.csv"
    with open(videos, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant", "article", "section index", "sentence index", "video filename", "video length", "sentence text"])
        for c, a, _, t in CLIPS + [("outside", "9", "none", "The cat sat.")]:        # a clip in no split is ignored
            w.writerow(["P1", a, "0", "0", f"{c}.mp4", "1.0", t])
    return videos, man, tmp_path / "dups.csv"


def run(world):
    videos, man, out = world
    return fd.main(["--videos", str(videos), "--manifests", str(man), "--out", str(out)])


def rows_of(out):
    with open(out, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_groups_across_articles_are_found_and_same_article_repeats_are_not(tmp_path):
    world = build_world(tmp_path)
    assert run(world) == 0
    rows = rows_of(world[2])
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group_id"], []).append(r)
    members = sorted(sorted(r["clip_id"] for r in g) for g in by_group.values())
    assert members == [["a1", "a2", "a3"], ["c1", "c2", "c3"], ["f1", "f2"]]
    assert not {"b1", "b2", "d1", "e1", "e2", "outside"} & {r["clip_id"] for r in rows}
    assert all(int(r["group_size"]) == len(by_group[r["group_id"]]) for r in rows)
    assert list(rows[0]) == fd.FIELDS


def test_group_ids_are_integers_numbered_by_smallest_clip_id(tmp_path):
    world = build_world(tmp_path)
    run(world)
    rows = rows_of(world[2])
    assert [r["group_id"] for r in rows] == ["1", "1", "1", "2", "2", "2", "3", "3"]
    assert [r["clip_id"] for r in rows] == ["a1", "a2", "a3", "c1", "c2", "c3", "f1", "f2"]
    assert {(r["clip_id"], r["split"]) for r in rows if r["clip_id"] in ("a2", "c3")} == {("a2", "val"), ("c3", "strict")}


def test_no_sentence_text_in_the_output_or_printout(tmp_path, capsys):
    world = build_world(tmp_path)
    run(world)
    text = world[2].read_text(encoding="utf-8").lower() + capsys.readouterr().out.lower()
    assert not any(w in text for w in SECRET_WORDS)


def test_deterministic_lf_bytes(tmp_path):
    world = build_world(tmp_path)
    run(world)
    first = world[2].read_bytes()
    world[2].unlink()
    run(world)
    assert world[2].read_bytes() == first and b"\r" not in first and first.endswith(b"\n")


def test_counts_and_train_overlap_are_printed(tmp_path, capsys):
    world = build_world(tmp_path)
    run(world)
    out = capsys.readouterr().out
    assert "groups spanning >= 2 articles=3 clips in groups=8" in out
    assert "val=1, test=1, strict=1, eval300=1" in out          # a2 (val), a3 (test and eval300), c3 (strict) repeat a train sentence


def test_normalise():
    assert fd.normalise("  The CAT, sat!  ") == "the cat sat"
    assert fd.normalise("well-known") == fd.normalise("Well known")
    assert fd.normalise("...") == ""
