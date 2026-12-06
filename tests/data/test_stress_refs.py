"""data/make_stress_refs.py on a tiny synthetic fixture. Run: pytest tests/data/test_stress_refs.py"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import make_stress_refs as sr  # noqa: E402

STRESS_COLS = ["clip_id", "source_clip_id", "degradation", "article_id", "signer_id", "split"]


def _fixture(tmp_path, sources=("a1", "b2"), ref_ids=("a1", "b2", "c3")):
    man = tmp_path / "stress_eval.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(STRESS_COLS)
        for s in sources:
            for d in ("fps15", "blur"):
                w.writerow([f"{s}__{d}", s, d, "7", "P1", "test"])
    refs = tmp_path / "references.csv"
    with open(refs, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "reference"])
        for r in ref_ids:
            w.writerow([r, f"made up reference for {r}"])
    return man, refs, tmp_path / "out" / "stress_references.csv"


def _run(man, refs, out):
    return sr.main(["--manifest", str(man), "--references", str(refs), "--out", str(out)])


@pytest.fixture(autouse=True)
def _pretend_ignored(monkeypatch):
    monkeypatch.setattr(sr, "is_gitignored", lambda p: True)


def test_each_stress_clip_gets_its_source_reference(tmp_path, capsys):
    man, refs, out = _fixture(tmp_path)
    assert _run(man, refs, out) == 0
    with open(out, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == ["clip_id", "reference"]
        rows = list(rd)
    assert [r["clip_id"] for r in rows] == ["a1__blur", "a1__fps15", "b2__blur", "b2__fps15"]
    assert {r["clip_id"]: r["reference"] for r in rows} == {
        "a1__fps15": "made up reference for a1", "a1__blur": "made up reference for a1",
        "b2__fps15": "made up reference for b2", "b2__blur": "made up reference for b2"}
    assert "made up reference" not in capsys.readouterr().out          # counts only


def test_missing_source_reference_fails_and_writes_nothing(tmp_path):
    man, refs, out = _fixture(tmp_path, ref_ids=("a1",))
    with pytest.raises(SystemExit):
        _run(man, refs, out)
    assert not out.exists()


def test_refuses_an_output_path_that_is_not_git_ignored(tmp_path, monkeypatch):
    man, refs, out = _fixture(tmp_path)
    monkeypatch.setattr(sr, "is_gitignored", lambda p: False)
    with pytest.raises(SystemExit):
        _run(man, refs, out)
    assert not out.exists()
