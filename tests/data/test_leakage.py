"""Leakage checks across manifests/{train,val,test}.csv and manifests/eval300.csv.
Run: pytest tests/data/test_leakage.py -s   (or: python tests/data/test_leakage.py)
Generate the manifests first with: python data/make_manifests.py
"""
import csv
from itertools import combinations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "manifests"
SPLITS = ("train", "val", "test", "strict")


def load(name):
    p = MAN / f"{name}.csv"
    assert p.exists(), f"{p} missing - run python data/make_manifests.py"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values(split, column):
    return {r[column] for r in load(split)}


def test_no_clip_id_in_more_than_one_split():
    for a, b in combinations(SPLITS, 2):
        shared = values(a, "clip_id") & values(b, "clip_id")
        assert not shared, f"{a}/{b} share {len(shared)} clip_ids, e.g. {sorted(shared)[:3]}"


def test_no_article_id_in_more_than_one_split():
    for a, b in combinations(SPLITS, 2):
        shared = values(a, "article_id") & values(b, "article_id")
        assert not shared, f"{a}/{b} share {len(shared)} article_ids, e.g. {sorted(shared)[:3]}"


def test_strict_is_disjoint_by_clip_article_and_signer():
    strict = load("strict")
    assert strict and {r["signer_id"] for r in strict} <= {"P1", "P27", "P31"}
    for other in ("train", "val", "test"):
        rows = load(other)
        for column in ("clip_id", "article_id", "signer_id"):
            assert not values("strict", column) & {r[column] for r in rows}, f"strict/{other} share {column}"


def test_signer_overlap_report():
    """Informational only: signers may appear in several splits, so this never fails."""
    signers = {s: values(s, "signer_id") for s in SPLITS}
    print()
    for a, b in combinations(SPLITS, 2):
        print(f"signer overlap {a}/{b}: {len(signers[a] & signers[b])} "
              f"(of {len(signers[a])} and {len(signers[b])})")
    print(f"signers in all three splits: {len(signers['train'] & signers['val'] & signers['test'])}")


def test_eval300_is_subset_of_test():
    test_ids = values("test", "clip_id")
    eval_ids = {r["clip_id"] for r in load("eval300")}
    extra = eval_ids - test_ids
    assert not extra, f"eval300 has {len(extra)} clips not in test, e.g. {sorted(extra)[:3]}"


# ---- derived manifests: every clip must exist in the split manifests, with the same split ------------------------
def split_of_clip():
    """{clip_id: split} over manifests/{train,val,test}.csv."""
    return {r["clip_id"]: s for s in SPLITS for r in load(s)}


def load_derived(name, script):
    p = MAN / f"{name}.csv"
    assert p.exists(), f"{p} missing - run python data/{script}"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_text_flags_clips_exist_in_manifests_with_same_split():
    want = split_of_clip()
    rows = load_derived("edge_text_flags", "make_edge_flags.py")
    assert rows, "edge_text_flags.csv is empty"
    unknown = [r["clip_id"] for r in rows if r["clip_id"] not in want]
    assert not unknown, f"{len(unknown)} clips are not in any manifest, e.g. {unknown[:3]}"
    wrong = [r["clip_id"] for r in rows if r["split"] != want[r["clip_id"]]]
    assert not wrong, f"{len(wrong)} clips have a different split than in the manifests, e.g. {wrong[:3]}"


def test_pose_flags_clips_exist_in_manifests_with_same_split():
    want = split_of_clip()
    rows = load_derived("edge_eval300_pose_flags", "make_pose_flags.py local/clip_stats.csv")
    assert rows, "edge_eval300_pose_flags.csv is empty"
    unknown = [r["clip_id"] for r in rows if r["clip_id"] not in want]
    assert not unknown, f"{len(unknown)} clips are not in any manifest, e.g. {unknown[:3]}"
    wrong = [r["clip_id"] for r in rows if r["split"] != want[r["clip_id"]]]
    assert not wrong, f"{len(wrong)} clips have a different split than in the manifests, e.g. {wrong[:3]}"


def test_edge_candidates_are_inside_test_and_disjoint_from_train_and_val():
    want = split_of_clip()
    rows = load_derived("edge_candidates_test", "make_edge_flags.py")
    assert rows, "edge_candidates_test.csv is empty"
    ids = {r["clip_id"] for r in rows}
    unknown = sorted(i for i in ids if i not in want)
    assert not unknown, f"{len(unknown)} candidates are not in any manifest, e.g. {unknown[:3]}"
    assert all(r["split"] == "test" for r in rows), "candidate rows must carry split == test"
    not_test = sorted(i for i in ids if want[i] != "test")
    assert not not_test, f"{len(not_test)} candidates are outside the test split, e.g. {not_test[:3]}"
    for other in ("train", "val", "strict"):
        shared = ids & values(other, "clip_id")
        assert not shared, f"{len(shared)} candidates also appear in {other}, e.g. {sorted(shared)[:3]}"
    assert ids <= values("test", "clip_id")


def test_c1_isolated_subset_unique_ids_and_roles_disjoint_by_signer():
    """Only runs when manifests/c1_isolated_subset.csv exists (python data/make_c1_subset.py --wlasl-root <folder>)."""
    p = MAN / "c1_isolated_subset.csv"
    if not p.exists():
        return
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["video_id"] for r in rows]
    assert len(ids) == len(set(ids)), "c1_isolated_subset.csv repeats a video_id"
    roles = {}
    for r in rows:
        roles.setdefault(r["gloss"], {"confirm": set(), "test": set()})[r["role"]].add(r["signer_id"])
    both = [g for g, d in roles.items() if d["confirm"] & d["test"]]
    assert not both, f"{len(both)} word(s) have a signer in both roles"


def test_c1_terms_clips_come_from_the_right_splits_and_roles_are_disjoint():
    """Only runs for the sets whose manifests/c1_terms_<set>.csv exists (python data/make_c1_terms.py build ...)."""
    for set_name, eval_split in (("test", "test"), ("dev", "val")):
        p = MAN / f"c1_terms_{set_name}.csv"
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows, f"{p.name} is empty"
        ev = [r for r in rows if r["role"] == "test"]
        cf = [r for r in rows if r["role"] == "confirmation"]
        assert ev and cf and len(ev) + len(cf) == len(rows), f"{p.name}: unknown role"
        bad = {r["clip_id"] for r in ev} - values(eval_split, "clip_id")
        assert not bad, f"{p.name}: {len(bad)} test clips are not in {eval_split}.csv"
        cf_ids = {r["clip_id"] for r in cf}
        assert cf_ids <= values("train", "clip_id"), f"{p.name}: confirmation clips outside train.csv"
        for other in ("train_3k", "strict"):
            shared = cf_ids & values(other, "clip_id")
            assert not shared, f"{p.name}: {len(shared)} confirmation clips are in {other}.csv"
        assert not {r["clip_id"] for r in ev} & cf_ids, f"{p.name}: roles share a clip"
        assert not {r["article_id"] for r in ev} & {r["article_id"] for r in cf}, f"{p.name}: roles share an article"


def test_strict_stats_cover_exactly_the_strict_set():
    """Only runs when manifests/strict_stats_*.csv exist (python data/make_strict_stats.py)."""
    strict = load("strict")
    signers, articles = {r["signer_id"] for r in strict}, {r["article_id"] for r in strict}
    for name in ("by_signer", "by_article", "by_signer_article"):
        p = MAN / f"strict_stats_{name}.csv"
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert sum(int(r["clips"]) for r in rows) == len(strict), f"{p.name}: clip counts do not sum to strict.csv"
        assert {r["signer_id"] for r in rows} <= signers, f"{p.name}: signer outside strict.csv"
        if "article_id" in rows[0]:
            assert {r["article_id"] for r in rows} <= articles, f"{p.name}: article outside strict.csv"


def _rows_or_skip(name):
    p = MAN / f"{name}.csv"
    if not p.exists():
        pytest.skip(f"manifests/{name}.csv not present")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_week6_pose_clips_are_strict_plus_unique_edge_candidates():
    rows = _rows_or_skip("week6_pose_clips")
    strict = [r["clip_id"] for r in _rows_or_skip("strict")]
    edge = {r["clip_id"] for r in _rows_or_skip("edge_candidates_test")}
    ids = [r["clip_id"] for r in rows]
    assert len(ids) == len(set(ids)), "week6_pose_clips.csv repeats a clip_id"
    assert set(ids) == set(strict) | edge and len(ids) == len(set(strict) | edge)
    want = {c: ("strict" if c in set(strict) else "edge") for c in ids}      # a clip in both groups counts as strict
    wrong = [r["clip_id"] for r in rows if r["group"] != want[r["clip_id"]]]
    assert not wrong, f"{len(wrong)} clips have the wrong group"
    assert {r["group"] for r in rows} <= {"strict", "edge"}


def test_week6_pose_flags_cover_exactly_the_week6_clips():
    flags = [r["clip_id"] for r in _rows_or_skip("edge_week6_pose_flags")]
    clips = [r["clip_id"] for r in _rows_or_skip("week6_pose_clips")]
    assert len(flags) == len(set(flags)), "edge_week6_pose_flags.csv repeats a clip_id"
    assert set(flags) == set(clips) and len(flags) == len(clips)


@pytest.mark.parametrize("set_name", ["test", "dev"])
def test_c1_term_stats_match_the_term_manifest(set_name):
    rows = _rows_or_skip(f"c1_terms_{set_name}")
    stats = _rows_or_skip(f"c1_term_stats_{set_name}")
    assert [r["term_id"] for r in stats] == sorted({r["term_id"] for r in rows}), "stats and manifest list different terms"
    for st in stats:
        mine = [r for r in rows if r["term_id"] == st["term_id"]]
        assert int(st["eval_clips"]) == sum(r["role"] == "test" for r in mine), st["term_id"]
        assert int(st["confirm_clips"]) == sum(r["role"] == "confirmation" for r in mine), st["term_id"]


def test_small_train_subsets_have_no_eval_clips_and_are_nested():
    subsets = {n: {r["clip_id"] for r in _rows_or_skip(n)} for n in ("train_500", "train_1k", "train_2k", "train_3k")}
    forbidden = {n: {r["clip_id"] for r in _rows_or_skip(n)} for n in ("val", "test", "strict", "eval300")}
    for name in ("train_500", "train_1k", "train_2k"):
        for other, ids in forbidden.items():
            shared = subsets[name] & ids
            assert not shared, f"{name} shares {len(shared)} clips with {other}"
    assert subsets["train_500"] <= subsets["train_1k"] <= subsets["train_2k"] <= subsets["train_3k"]


def test_stress_eval_sources_are_eval300_test_clips_only():
    """Only runs when manifests/stress_eval.csv exists (python data/make_stress_set.py ...)."""
    p = MAN / "stress_eval.csv"
    if not p.exists():
        return
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows, "stress_eval.csv is empty"
    sources = {r["source_clip_id"] for r in rows}
    eval_ids = values("eval300", "clip_id")
    assert sources <= eval_ids, f"{len(sources - eval_ids)} source clips are not in eval300"
    assert all(r["split"] == "test" for r in rows), "every stress row must have split == test"
    for other in ("train", "val", "strict"):
        shared = sources & values(other, "clip_id")
        assert not shared, f"{len(shared)} stress sources also appear in {other}, e.g. {sorted(shared)[:3]}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
