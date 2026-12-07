"""manifests/SHA256SUMS and data/freeze_manifests.py. Needs no local files, so it runs in CI. Run: pytest tests/data/test_frozen_manifests.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import freeze_manifests as fz  # noqa: E402


def test_committed_manifests_match_SHA256SUMS(capsys):
    """Fails if a manifest was changed, added or removed without re-running: python data/freeze_manifests.py write"""
    code = fz.main(["check"])
    out = capsys.readouterr().out
    assert code == 0, out


def test_sums_file_format_and_order():
    lines = (ROOT / "manifests" / "SHA256SUMS").read_bytes().split(b"\n")
    assert lines[-1] == b"" and b"\r" not in b"".join(lines)          # LF only, trailing newline
    names = [ln.decode().split("  ", 1)[1] for ln in lines[:-1]]
    assert names == sorted(names) and "SHA256SUMS" not in names
    assert all(len(ln.split(b"  ", 1)[0]) == 64 for ln in lines[:-1])


def _folder(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\n1,2\n")
    (tmp_path / "b.csv").write_bytes(b"x\n3\n")
    return tmp_path


def test_write_then_check_passes_and_is_sorted(tmp_path, capsys):
    d = _folder(tmp_path)
    assert fz.main(["write", "--dir", str(d)]) == 0
    assert [ln.split("  ")[1] for ln in (d / "SHA256SUMS").read_text().splitlines()] == ["a.csv", "b.csv"]
    assert fz.main(["check", "--dir", str(d)]) == 0


def test_check_fails_on_changed_missing_and_extra(tmp_path, capsys):
    d = _folder(tmp_path)
    fz.main(["write", "--dir", str(d)])
    (d / "a.csv").write_bytes(b"x,y\n1,3\n")
    assert fz.main(["check", "--dir", str(d)]) == 1 and "changed: a.csv" in capsys.readouterr().out
    (d / "a.csv").write_bytes(b"x,y\n1,2\n")
    (d / "b.csv").unlink()
    assert fz.main(["check", "--dir", str(d)]) == 1 and "missing: b.csv" in capsys.readouterr().out
    (d / "b.csv").write_bytes(b"x\n3\n")
    (d / "c.csv").write_bytes(b"new\n")
    assert fz.main(["check", "--dir", str(d)]) == 1 and "extra: c.csv" in capsys.readouterr().out


def test_missing_sums_file_fails(tmp_path):
    assert fz.main(["check", "--dir", str(_folder(tmp_path))]) == 1


def test_crlf_checkout_gives_the_same_hashes(tmp_path):
    d = _folder(tmp_path)
    fz.main(["write", "--dir", str(d)])
    (d / "a.csv").write_bytes(b"x,y\r\n1,2\r\n")                      # same content with CRLF line endings
    assert fz.main(["check", "--dir", str(d)]) == 0
