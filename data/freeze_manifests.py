"""Freeze the manifests: a checksum file that makes any later change to manifests/ visible.

    python data/freeze_manifests.py write    write manifests/SHA256SUMS
    python data/freeze_manifests.py check    verify it; exit 1 on any missing, extra or changed file

SHA256SUMS has one line per file in the folder (not recursive; SHA256SUMS itself is excluded), sorted by file name, in the
sha256sum format "<64 hex>  <name>". Hashes are taken after normalising line endings to LF, so a CRLF checkout gives the
same hashes. `check` prints only file names and counts. Option: --dir <folder> (default manifests/).
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMS = "SHA256SUMS"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current(folder):
    """{file name: hash} of every regular file in the folder except SHA256SUMS."""
    return {p.name: file_hash(p) for p in sorted(Path(folder).iterdir(), key=lambda p: p.name)
            if p.is_file() and p.name != SUMS}


def read_sums(path):
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        h, sep, name = line.partition("  ")
        if not sep or len(h) != 64 or not name or name in out:
            sys.exit(f"{path}: line {n} is not '<sha256>  <name>' or repeats a file")
        out[name] = h
    return out


def write(folder):
    folder = Path(folder)
    hashes = current(folder)
    text = "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items()))
    tmp = folder / (SUMS + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))          # bytes, so the file always has LF endings
    tmp.replace(folder / SUMS)
    print(f"wrote {len(hashes)} lines to {folder / SUMS}")
    return 0


def check(folder):
    folder = Path(folder)
    sums = folder / SUMS
    if not sums.exists():
        print(f"{sums} not found - run: python data/freeze_manifests.py write")
        return 1
    want, have = read_sums(sums), current(folder)
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    changed = sorted(n for n in set(want) & set(have) if want[n] != have[n])
    for label, names in (("missing", missing), ("extra", extra), ("changed", changed)):
        for n in names:
            print(f"{label}: {n}")
    print(f"checked {len(want)} files: {len(missing)} missing, {len(extra)} extra, {len(changed)} changed")
    return 1 if (missing or extra or changed) else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["write", "check"])
    ap.add_argument("--dir", type=Path, default=ROOT / "manifests")
    args = ap.parse_args(argv)
    if not args.dir.is_dir():
        sys.exit(f"{args.dir} is not a folder")
    return write(args.dir) if args.mode == "write" else check(args.dir)


if __name__ == "__main__":
    sys.exit(main())
