"""data/make_c1_terms.py on a synthetic videos.csv and manifests with made-up text. Run: pytest tests/data/test_c1_terms.py"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_c1_terms as m  # noqa: E402

MAN_COLS = ["clip_id", "article_id", "signer_id", "split"]
VIDEO_COLS = ["participant", "article", "section index", "sentence index", "video filename", "video length", "sentence text"]
VOCAB = ["quantum", "orbit", "photon", "magnet", "dipole", "nucleus", "enzyme", "lensing", "common"]


def _words(*groups):
    return " ".join(w for g in groups for w in g)


def build_world(tmp_path):
    """Returns (videos_csv, manifests_dir, local_dir). Clip ids are digits and dashes only (no words)."""
    rows = {"train": [], "val": [], "test": [], "train_3k": []}
    text = {}
    # train: 6 articles x 4 clips; the first 8 clips (articles 101, 102) are the train_3k subset
    train = []
    for i in range(24):
        cid = f"{1000 + i}-{101 + i // 4}_1_{i}"
        train.append((cid, str(101 + i // 4), f"S{i % 4 + 1}"))
    rows["train"] = train
    rows["train_3k"] = train[:8]
    pool = train[8:]                                   # 16 clips, articles 103..106, signers S1..S4 by position
    pool_words = {"quantum": {0, 1, 2, 3, 4}, "magnet": {4, 8, 12}, "orbit": {5, 9, 13}, "photon": {6, 10, 14},
                  "dipole": {7, 11}, "nucleus": {0, 1, 2, 3}, "enzyme": {0, 4, 8, 12}, "lensing": {1, 5, 9}}
    for i, (cid, _, _) in enumerate(train):
        ws = ["Common"]
        if i == 0:                                      # in train_3k only: must never count towards the pool
            ws += [w.capitalize() for w in ("quantum", "magnet", "enzyme", "dipole", "orbit", "photon", "nucleus", "lensing")]
        if i >= 8:
            ws += [w for w, idx in pool_words.items() if (i - 8) in idx]
        text[cid] = _words(ws) + "! The ion, dna 2x."
    # test: 20 clips, 4 articles x 5, signers S1..S3 by position
    test_words = {"quantum": set(range(8)), "orbit": {0, 3, 6, 9, 12, 15}, "photon": {10, 11, 12, 13},
                  "magnet": {0, 5, 10, 15, 19}, "dipole": {1, 2, 6, 7, 11}, "nucleus": set(range(12)),
                  "lensing": set(range(15, 20))}
    for i in range(20):
        cid = f"{2000 + i}-{301 + i // 5}_2_{i}"
        rows["test"].append((cid, str(301 + i // 5), f"S{i % 3 + 1}"))
        text[cid] = _words(["common"] + [w for w, idx in test_words.items() if i in idx]) + ". ion"
    # val (dev): 10 clips, articles 201 and 202, signers S1..S3
    val_words = {"quantum": set(range(7)), "enzyme": set(range(6))}
    for i in range(10):
        cid = f"{3000 + i}-{201 + i // 5}_3_{i}"
        rows["val"].append((cid, str(201 + i // 5), f"S{i % 3 + 1}"))
        text[cid] = _words(["common"] + [w for w, idx in val_words.items() if i in idx])
    man = tmp_path / "manifests"
    man.mkdir()
    for name, rs in rows.items():
        with open(man / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(MAN_COLS)
            split = "train" if name == "train_3k" else name
            w.writerows((c, a, s, split) for c, a, s in rs)
    videos = tmp_path / "videos.csv"
    with open(videos, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(VIDEO_COLS)
        for cid, t in text.items():
            w.writerow(["P", "A", "1", "1", f"{cid}.mp4", "1.0", t])
    local = tmp_path / "local"
    local.mkdir()
    return videos, man, local


def run(world, *args):
    videos, man, local = world
    return m.main(["--videos", str(videos), "--manifests", str(man), "--local", str(local), *args])


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture()
def world(tmp_path):
    return build_world(tmp_path)


def candidates(world, set_name="test", *extra):
    assert run(world, "candidates", "--set", set_name, "--top-n", "1", *extra) == 0
    return read(world[2] / f"c1_candidates_{set_name}.csv")


def test_candidate_thresholds_and_exclusions(world):
    rows = candidates(world)
    got = {r["term"]: r for r in rows}
    assert set(got) == {"magnet", "nucleus", "quantum"}
    # excluded: orbit (1 signer), photon (4 clips), dipole (pool < 3: its third clip is only in train_3k),
    # lensing (1 article), common (top-1 frequent), ion/dna/2x (short tokens)
    assert (got["quantum"]["eval_clips"], got["quantum"]["eval_signers"], got["quantum"]["eval_articles"],
            got["quantum"]["pool_clips"]) == ("8", "3", "2", "5")
    assert list(rows[0]) == m.CAND_FIELDS
    assert [r["term"] for r in rows] == ["magnet", "nucleus", "quantum"]   # eval_articles desc, then eval_clips desc


def test_thresholds_are_options(world):
    assert {r["term"] for r in candidates(world, "test", "--min-clips", "6")} == {"nucleus", "quantum"}
    assert {r["term"] for r in candidates(world, "test", "--min-articles", "3")} == {"magnet", "nucleus"}


def test_dev_candidates_come_from_val(world):
    got = {r["term"] for r in candidates(world, "dev")}
    assert got == {"quantum", "enzyme"}


def build_test(world, terms=("quantum", "magnet", "nucleus")):
    candidates(world)
    tf = world[2] / "c1_terms_test.txt"
    tf.write_text("\n".join(terms) + "\n", encoding="utf-8")
    assert run(world, "build", "--set", "test", "--terms", str(tf)) == 0
    return read(world[1] / "c1_terms_test.csv"), tf


def test_term_ids_columns_and_stats(world):
    rows, _ = build_test(world)
    assert list(rows[0]) == m.MAN_FIELDS == ["clip_id", "signer_id", "article_id", "term_id", "role"]
    ids = {r["term_id"] for r in rows}
    assert ids == {"T001", "T002", "T003"}
    mapping = {r["term_id"]: r["term"] for r in read(world[2] / "c1_terms_test_ids.csv")}
    assert mapping == {"T001": "magnet", "T002": "nucleus", "T003": "quantum"}        # sorted terms
    stats = read(world[1] / "c1_term_stats_test.csv")
    assert list(stats[0]) == m.STAT_FIELDS
    for s in stats:
        mine = [r for r in rows if r["term_id"] == s["term_id"]]
        ev = [r for r in mine if r["role"] == "test"]
        assert int(s["eval_clips"]) == len(ev) and int(s["confirm_clips"]) == len(mine) - len(ev)
        assert int(s["eval_signers"]) == len({r["signer_id"] for r in ev})
        assert int(s["eval_articles"]) == len({r["article_id"] for r in ev})


def test_deterministic(world):
    rows1, tf = build_test(world)
    first = [(world[1] / n).read_bytes() for n in ("c1_terms_test.csv", "c1_term_stats_test.csv")]
    for n in ("c1_terms_test.csv", "c1_term_stats_test.csv"):
        (world[1] / n).unlink()
    assert run(world, "build", "--set", "test", "--terms", str(tf)) == 0
    assert first == [(world[1] / n).read_bytes() for n in ("c1_terms_test.csv", "c1_term_stats_test.csv")]


def test_caps_respected(world):
    rows, _ = build_test(world)
    per = {}
    for r in rows:
        per.setdefault(r["term_id"], {"test": 0, "confirmation": 0})[r["role"]] += 1
    assert per["T002"]["test"] == 10                       # nucleus has 12 eval clips, capped at 10
    assert per["T003"]["test"] == 8                        # quantum has 8, all kept
    assert all(d["test"] <= 10 and 1 <= d["confirmation"] <= 3 for d in per.values())
    assert per["T003"]["confirmation"] == 3


def test_confirmation_and_test_disjoint_by_clip_and_article(world):
    rows, _ = build_test(world)
    for tid in {r["term_id"] for r in rows}:
        ev = [r for r in rows if r["term_id"] == tid and r["role"] == "test"]
        cf = [r for r in rows if r["term_id"] == tid and r["role"] == "confirmation"]
        assert not {r["clip_id"] for r in ev} & {r["clip_id"] for r in cf}
        assert not {r["article_id"] for r in ev} & {r["article_id"] for r in cf}


def test_confirmation_never_in_train_3k_and_test_clips_only_from_test(world):
    rows, _ = build_test(world)
    in_3k = {r["clip_id"] for r in read(world[1] / "train_3k.csv")}
    train = {r["clip_id"] for r in read(world[1] / "train.csv")}
    test = {r["clip_id"] for r in read(world[1] / "test.csv")}
    cf = [r["clip_id"] for r in rows if r["role"] == "confirmation"]
    assert cf and set(cf) <= train and not set(cf) & in_3k
    ev = [r["clip_id"] for r in rows if r["role"] == "test"]
    assert ev and set(ev) <= test


def test_confirmation_prefers_signers_not_in_eval_clips(world):
    rows, _ = build_test(world)
    ev_signers = {r["signer_id"] for r in rows if r["term_id"] == "T003" and r["role"] == "test"}
    assert ev_signers == {"S1", "S2", "S3"}
    assert "S4" in {r["signer_id"] for r in rows if r["term_id"] == "T003" and r["role"] == "confirmation"}


def test_dev_uses_val_only_and_dev_terms_are_disjoint_from_test_terms(world):
    build_test(world, ("magnet", "nucleus", "quantum"))
    candidates(world, "dev")
    tf = world[2] / "c1_terms_dev.txt"
    tf.write_text("enzyme\nquantum\n", encoding="utf-8")                 # quantum is a test term
    with pytest.raises(SystemExit):
        run(world, "build", "--set", "dev", "--terms", str(tf), "--test-terms", str(world[2] / "c1_terms_test.txt"))
    tf.write_text("enzyme\n", encoding="utf-8")
    assert run(world, "build", "--set", "dev", "--terms", str(tf), "--test-terms", str(world[2] / "c1_terms_test.txt")) == 0
    rows = read(world[1] / "c1_terms_dev.csv")
    assert {r["term_id"] for r in rows} == {"D001"}
    val = {r["clip_id"] for r in read(world[1] / "val.csv")}
    assert {r["clip_id"] for r in rows if r["role"] == "test"} <= val


def test_non_candidate_term_stops(world):
    candidates(world)
    tf = world[2] / "t.txt"
    tf.write_text("orbit\n", encoding="utf-8")                           # one signer only
    with pytest.raises(SystemExit):
        run(world, "build", "--set", "test", "--terms", str(tf))


def test_term_without_confirmation_clip_stops(world):
    candidates(world)
    with open(world[2] / "c1_candidates_test.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["lensing", 5, 3, 1, 3])                  # forced into the candidates file
    # make the pool empty: train.csv shrinks to exactly the train_3k clips
    in_3k = {r["clip_id"] for r in read(world[1] / "train_3k.csv")}
    rows = [r for r in read(world[1] / "train.csv") if r["clip_id"] in in_3k]
    with open(world[1] / "train.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MAN_COLS)
        w.writerows([r[c] for c in MAN_COLS] for r in rows)
    tf = world[2] / "t.txt"
    tf.write_text("lensing\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(world, "build", "--set", "test", "--terms", str(tf))


def test_no_word_in_anything_written_under_manifests(world):
    build_test(world)
    candidates(world, "dev")
    (world[2] / "c1_terms_dev.txt").write_text("enzyme\n", encoding="utf-8")
    assert run(world, "build", "--set", "dev", "--terms", str(world[2] / "c1_terms_dev.txt"),
               "--test-terms", str(world[2] / "c1_terms_test.txt")) == 0
    written = [world[1] / n for n in ("c1_terms_test.csv", "c1_term_stats_test.csv", "c1_terms_dev.csv", "c1_term_stats_dev.csv")]
    for p in written:
        content = p.read_text(encoding="utf-8").lower()
        for w in VOCAB:
            assert w not in content, f"{p.name} contains a word from the sentences"
    # the id <-> term file stays under local/
    assert "quantum" in (world[2] / "c1_terms_test_ids.csv").read_text(encoding="utf-8")


def test_out_manifests_writes_elsewhere_and_leaves_the_input_folder_alone(world, tmp_path):
    build_test(world)                                                    # default location: next to the inputs
    default = {n: (world[1] / n).read_bytes() for n in ("c1_terms_test.csv", "c1_term_stats_test.csv")}
    for n in default:
        (world[1] / n).unlink()
    other = tmp_path / "rebuilt"
    tf = world[2] / "c1_terms_test.txt"
    assert run(world, "--out-manifests", str(other), "build", "--set", "test", "--terms", str(tf)) == 0
    assert not (world[1] / "c1_terms_test.csv").exists() and not (world[1] / "c1_term_stats_test.csv").exists()
    assert {n: (other / n).read_bytes() for n in default} == default      # same bytes as the default location
    assert (world[2] / "c1_terms_test_ids.csv").exists()                  # the local ids file still goes to --local
