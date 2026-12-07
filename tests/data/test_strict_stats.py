"""data/make_strict_stats.py on a tiny synthetic fixture (made-up sentences). Run: pytest tests/data/test_strict_stats.py"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_strict_stats as ss  # noqa: E402

# clip_id, article_id, signer_id, duration (s)
STRICT = [("c01", "10", "P1", 10.0), ("c02", "10", "P1", 20.0), ("c03", "9", "P1", 30.0),
          ("c04", "20", "P27", 5.5), ("c05", "20", "P27", 4.5), ("c06", "30", "P31", 12.0)]
OUTS = ("strict_stats_by_signer.csv", "strict_stats_by_article.csv", "strict_stats_by_signer_article.csv")
SECRET_WORDS = ("zebra", "quartz")


@pytest.fixture()
def paths(tmp_path):
    strict, cands, videos = tmp_path / "strict.csv", tmp_path / "cands.csv", tmp_path / "videos.csv"
    with open(strict, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "article_id", "signer_id", "split"])
        w.writerows((c, a, s, "strict") for c, a, s, _ in STRICT)
    with open(cands, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "article_id", "signer_id", "split", "flag"])
        w.writerows([["t1", "1", "P2", "test", "has_digit"], ["t1", "1", "P2", "test", "long_sentence"],
                     ["t2", "1", "P3", "test", "has_digit"]])
    with open(videos, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant", "article", "section index", "sentence index", "video filename", "video length", "sentence text"])
        for c, a, s, d in STRICT + [("other", "99", "P5", 7.0)]:
            w.writerow([s, a, "0", "0", f"{c}.mp4", d, f"zebra and quartz sentence for {c}"])
    return strict, cands, videos, tmp_path / "out"


def run(paths):
    strict, cands, videos, out = paths
    return ss.main(["--strict", str(strict), "--candidates", str(cands), "--videos", str(videos), "--out-dir", str(out)])


def read(out, name):
    with open(out / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_counts_sum_to_strict_total_and_columns(paths, capsys):
    assert run(paths) == 0
    out = paths[3]
    by_signer, by_article, by_pair = (read(out, n) for n in OUTS)
    assert list(by_signer[0]) == ss.BY_SIGNER and list(by_article[0]) == ss.BY_ARTICLE and list(by_pair[0]) == ss.BY_SIGNER_ARTICLE
    for rows in (by_signer, by_article, by_pair):
        assert sum(int(r["clips"]) for r in rows) == len(STRICT)
    sig = {r["signer_id"]: r for r in by_signer}
    assert (sig["P1"]["clips"], sig["P1"]["articles"], sig["P1"]["total_duration_s"], sig["P1"]["mean_duration_s"]) == ("3", "2", "60.000", "20.000")
    assert (sig["P27"]["total_duration_s"], sig["P27"]["mean_duration_s"]) == ("10.000", "5.000")
    art = {(r["article_id"], r["signer_id"]): r for r in by_article}
    assert art[("10", "P1")]["total_duration_s"] == "30.000" and art[("30", "P31")]["clips"] == "1"
    assert [r["article_id"] for r in by_article] == ["9", "10", "20", "30"]            # numeric article order
    printed = capsys.readouterr().out
    assert "strict clips=6 signers=3 articles=4" in printed
    assert "has_digit=2" in printed and "long_sentence=1" in printed and "rows=3 unique clips=2" in printed


def test_no_signer_or_article_outside_strict(paths):
    run(paths)
    out = paths[3]
    signers, articles = {s for _, _, s, _ in STRICT}, {a for _, a, _, _ in STRICT}
    for name in OUTS:
        for r in read(out, name):
            assert r["signer_id"] in signers
            if "article_id" in r:
                assert r["article_id"] in articles


def test_deterministic_bytes(paths):
    run(paths)
    first = [(paths[3] / n).read_bytes() for n in OUTS]
    for n in OUTS:
        (paths[3] / n).unlink()
    run(paths)
    assert first == [(paths[3] / n).read_bytes() for n in OUTS]


def test_no_sentence_text_in_outputs(paths):
    run(paths)
    for n in OUTS:
        text = (paths[3] / n).read_text(encoding="utf-8").lower()
        assert not any(w in text for w in SECRET_WORDS + ("sentence",))


def test_missing_duration_stops(paths):
    strict, cands, videos, out = paths
    lines = videos.read_text(encoding="utf-8").splitlines()
    videos.write_text("\n".join(l for l in lines if "c06.mp4" not in l) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run(paths)
    assert not out.exists() or not any(out.iterdir())
