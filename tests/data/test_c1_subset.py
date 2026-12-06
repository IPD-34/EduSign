"""Tests for data/make_c1_subset.py on a tiny synthetic WLASL-like fixture (no real data)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data"))
import make_c1_subset as m  # noqa: E402


def _entry(gloss, signers):
    """One word; signers is a list of signer ids, one clip each; video ids are unique across the fixture."""
    return {"gloss": gloss, "instances": [{"video_id": f"{gloss}{i:02d}", "signer_id": s} for i, s in enumerate(signers)]}


GOOD = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def fixture_root(tmp_path, entries, missing=()):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "videos").mkdir()
    (tmp_path / "metadata" / "WLASL_v0.3.json").write_text(json.dumps(entries), encoding="utf-8")
    for e in entries:
        for i in e["instances"]:
            if i["video_id"] not in missing:
                (tmp_path / "videos" / f"{i['video_id']}.mp4").write_bytes(b"x")
    return tmp_path


def entries(n_good=8):
    es = [_entry(f"w{k:02d}", GOOD) for k in range(n_good)]
    es.append(_entry("few", [1, 2, 3]))                       # too few videos
    es.append(_entry("onesigner", [7] * 12))                  # too few signers
    es.append(_entry("twosigners", [1] * 6 + [2] * 6))        # 2 signers: never eligible
    es.append(_entry("skewed", [1] * 9 + [2, 3]))             # eligible but 2 clips outside signer 1 -> cannot fill 7 test
    return es


def build(tmp_path, n_words=5, **kw):
    words = m.load_instances(fixture_root(tmp_path, entries(), **kw))
    return m.build_subset(words, n_words=n_words)


def test_deterministic(tmp_path):
    a, _, _ = build(tmp_path)
    b, _, _ = m.build_subset(m.load_instances(tmp_path), n_words=5)
    assert a == b and len(a) == 50


def test_ten_clips_per_word_with_3_confirm_7_test(tmp_path):
    rows, _, _ = build(tmp_path)
    per = defaultdict(list)
    for vid, gloss, sid, role in rows:
        per[gloss].append(role)
    assert len(per) == 5
    for gloss, roles in per.items():
        assert len(roles) == 10 and roles.count("confirm") == 3 and roles.count("test") == 7, gloss


def test_roles_disjoint_by_signer_per_word(tmp_path):
    rows, _, _ = build(tmp_path)
    sig = defaultdict(lambda: defaultdict(set))
    for vid, gloss, sid, role in rows:
        sig[gloss][role].add(sid)
    for gloss, d in sig.items():
        assert not d["confirm"] & d["test"], gloss


def test_no_duplicate_video_id(tmp_path):
    rows, _, _ = build(tmp_path)
    ids = [r[0] for r in rows]
    assert len(ids) == len(set(ids))


def test_ineligible_words_never_used(tmp_path):
    rows, _, _ = build(tmp_path, n_words=8)
    assert not {"few", "onesigner", "twosigners"} & {r[1] for r in rows}


def test_unfillable_word_is_skipped_and_replaced(tmp_path):
    words = m.load_instances(fixture_root(tmp_path, entries()))
    assert "skewed" in m.eligible_words(words) and m.pick_word("skewed", words["skewed"]) is None
    rows, skipped, n_eligible = m.build_subset(words, n_words=8)
    assert "skewed" not in {r[1] for r in rows}
    assert len({r[1] for r in rows}) == 8                      # replaced by another eligible word
    assert n_eligible == 9


def test_missing_mp4_is_dropped(tmp_path):
    es = entries()
    drop = {i["video_id"] for i in es[0]["instances"]}         # all of w00's videos missing
    words = m.load_instances(fixture_root(tmp_path, es, missing=drop))
    assert words["w00"] == [] and "w00" not in m.eligible_words(words)


def test_too_few_fillable_words_stops(tmp_path):
    words = m.load_instances(fixture_root(tmp_path, entries()))
    with pytest.raises(SystemExit):
        m.build_subset(words, n_words=50)


def test_cli_writes_only_the_four_columns(tmp_path):
    root = fixture_root(tmp_path / "root", entries()) if (tmp_path / "root").mkdir() is None else None
    out = tmp_path / "c1.csv"
    assert m.main(["--wlasl-root", str(root), "--out", str(out), "--n-words", "5"]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "video_id,gloss,signer_id,role" and len(text.splitlines()) == 51
    assert str(tmp_path) not in text


def test_wlasl_root_is_required():
    with pytest.raises(SystemExit):
        m.main([])
