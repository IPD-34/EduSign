"""Build data\\kaggle_bundle\\: only what a private Kaggle dataset or a private Google Drive folder (Colab) needs to train with demo/kaggle_run.py. Read-only on its inputs; refuses to overwrite.

    python demo/make_kaggle_bundle.py [--out data\\kaggle_bundle] [--landmarks data\\train_landmarks]

Contents (and nothing else):
  landmarks/chunk_*.npz   the FINISHED chunk files, copied byte for byte; each must hold exactly the arrays clip_id, gloss_id, T, decoded, offsets, landmarks
  rows.npz                per train.csv row: signer_rank (position of the Participant ID among the sorted distinct IDs) and gloss_id (position in vocab.json),
                          both integers, plus the vocab SHA256 and the number of glosses. No participant ID, no gloss name, no file name.
  code/                   the repository code train_stgcn.py needs (no data): demo/*.py named below, ST-GCN/pose_transforms.py, ST-GCN/architecture/*.py
  MANIFEST.txt            sha256, bytes and relative path of every other file in the bundle (names, sizes and hashes of the bundle's own files only)
--zip (or --zip-only for a bundle folder that exists): also writes data\\kaggle_bundle.zip (stored, not compressed: the chunks are not compressible in a useful way) and
data\\kaggle_bundle.zip.manifest.txt with the zip's own SHA256 and size and a copy of MANIFEST.txt. Upload both to the private Drive folder. The zip keeps the folder layout
(rows.npz, landmarks/, code/, MANIFEST.txt at its top level). Never overwrites.
Never included: videos, poses, train.csv, vocab.json, test or validation data, weights, any original.
The output folder must be inside data\\ of the project; --landmarks and --csv too. vocab.json is read from its fixed place (extract_train_landmarks.VOCAB), checked
against the required SHA256 and not copied. Only counts are printed.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import numpy as np

CODE_FILES = ("demo/train_stgcn.py", "demo/dataset_local.py", "demo/extract_train_landmarks.py", "demo/mirror_tta.py", "demo/kaggle_run.py",
              "ST-GCN/pose_transforms.py", "ST-GCN/architecture/fc.py", "ST-GCN/architecture/graph_utils.py",
              "ST-GCN/architecture/network.py", "ST-GCN/architecture/st_gcn.py")
FIELDS = ("clip_id", "gloss_id", "T", "decoded", "offsets", "landmarks")        # extract_train_landmarks.FIELDS
MANIFEST = "MANIFEST.txt"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inside_data(path, root):
    path, data = Path(path).resolve(), (Path(root) / "data").resolve()
    return path != data and data in path.parents


def build_rows(csv_path, vocab_path, vocab_sha256):
    raw = Path(vocab_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != vocab_sha256:
        sys.exit(f"STOP: vocab.json SHA256 {digest} is not the required file")
    vocab = json.loads(raw.decode("utf-8"))
    position = {g: i for i, g in enumerate(vocab)}
    with open(csv_path, newline="", encoding="utf-8") as f:
        table = [(r["Participant ID"], r["Gloss"].strip()) for r in csv.DictReader(f)]
    unknown = sum(1 for _, g in table if g not in position)
    if unknown:
        sys.exit(f"STOP: {unknown} train.csv rows have a gloss that is not in vocab.json")
    ranks = {p: i for i, p in enumerate(sorted({p for p, _ in table}))}          # the sorted order train_stgcn.signer_split uses
    return (np.array([ranks[p] for p, _ in table], dtype=np.int32), np.array([position[g] for _, g in table], dtype=np.int32),
            digest, len(vocab), len(ranks))


def check_chunks(chunks, gloss_id, check_chunk):
    """Counts only. Every chunk: exactly the landmark fields, valid, and gloss ids that equal rows.npz at their clip_id."""
    clips = 0
    for path in chunks:
        with np.load(path) as z:
            if set(z.files) != set(FIELDS):
                sys.exit("STOP: a chunk holds other arrays than the landmark fields; nothing is bundled")
            ids, glosses = z["clip_id"], z["gloss_id"]
        reason, _ = check_chunk(path)
        if reason:
            sys.exit(f"STOP: a chunk is not valid ({reason})")
        if len(ids) and (ids.max() >= len(gloss_id) or not np.array_equal(gloss_id[ids], glosses)):
            sys.exit("STOP: a chunk's gloss_id does not match train.csv at its clip_id")
        clips += len(ids)
    return clips


def write_manifest(folder):
    folder = Path(folder)
    lines = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name != MANIFEST):
        lines.append(f"{sha256_of(path)}  {path.stat().st_size}  {path.relative_to(folder).as_posix()}")
    total = sum(int(line.split("  ")[1]) for line in lines)
    text = ("KAGGLE BUNDLE MANIFEST (sha256, bytes, path; names, sizes and hashes of the bundle files only)\n" + "\n".join(lines) +
            f"\nfiles {len(lines)}, total bytes {total}\n")
    (folder / MANIFEST).write_text(text, encoding="utf-8", newline="\n")
    return len(lines), total


def verify(folder):
    """Problems of a bundle folder against its manifest (empty list = every listed file matches and no other file exists)."""
    folder = Path(folder)
    problems, listed = [], set()
    for line in (folder / MANIFEST).read_text(encoding="utf-8").splitlines()[1:-1]:
        digest, size, name = line.split("  ", 2)
        listed.add(name)
        path = folder / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif path.stat().st_size != int(size) or sha256_of(path) != digest:
            problems.append(f"differs: {name}")
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if path.is_file() and name != MANIFEST and name not in listed:
            problems.append(f"not in the manifest: {name}")
    return problems


def make_zip(folder, root, say=print):
    """data\\<folder>.zip and data\\<folder>.zip.manifest.txt from a bundle folder that matches its manifest. Returns (zip path, sha256, bytes)."""
    folder = Path(folder)
    archive = folder.with_name(folder.name + ".zip")
    manifest = folder.with_name(folder.name + ".zip.manifest.txt")
    partial = archive.with_name(archive.name + ".partial")
    for path in (archive, manifest):
        if not inside_data(path, root):
            sys.exit(f"STOP: {path} must be inside {Path(root) / 'data'}")
    if any(p.exists() for p in (archive, manifest, partial)):
        sys.exit(f"STOP: {archive} or its manifest exists; this script never overwrites")
    problems = verify(folder)
    if problems:
        sys.exit(f"STOP: the bundle folder does not match its manifest ({len(problems)} problems); not zipped")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:
            for path in sorted(p for p in folder.rglob("*") if p.is_file()):
                z.write(path, path.relative_to(folder).as_posix())
        partial.replace(archive)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    digest, size = sha256_of(archive), archive.stat().st_size
    inner = (folder / MANIFEST).read_text(encoding="utf-8")
    manifest.write_text(f"KAGGLE BUNDLE ZIP MANIFEST (names, sizes and hashes of the bundle files only)\n{digest}  {size}  {archive.name}\n\n"
                        f"inside the zip: {MANIFEST}\n{inner}", encoding="utf-8", newline="\n")
    say(f"zip {archive}: {size} bytes ({size / 1e9:.2f} GB), SHA256 {digest}; manifest {manifest.name}")
    return archive, digest, size


def build(root, out, landmarks, csv_path, vocab_path, vocab_sha256, say=print):
    root, out, landmarks = Path(root), Path(out), Path(landmarks)
    for label, path in (("--out", out), ("--landmarks", landmarks), ("--csv", csv_path)):
        if not inside_data(path, root):
            sys.exit(f"STOP: {label} must be inside {root / 'data'}")
    if out.exists() or out.with_name(out.name + ".partial").exists():
        sys.exit(f"STOP: {out} (or its .partial folder) exists; this script never overwrites")
    from extract_train_landmarks import check_chunk, finished_chunks
    chunks = list(finished_chunks(landmarks).values()) if landmarks.is_dir() else []
    if not chunks:
        sys.exit("STOP: no finished chunk files in the landmarks folder")
    rank, gloss, digest, n_glosses, n_signers = build_rows(csv_path, vocab_path, vocab_sha256)
    clips = check_chunks(chunks, gloss, check_chunk)
    partial = out.with_name(out.name + ".partial")
    (partial / "landmarks").mkdir(parents=True)
    try:
        np.savez(partial / "rows.npz", signer_rank=rank, gloss_id=gloss, vocab_sha256=np.array(digest), n_glosses=np.array(n_glosses, dtype=np.int64))
        for path in chunks:
            shutil.copyfile(path, partial / "landmarks" / path.name)
        for name in CODE_FILES:
            (partial / "code" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, partial / "code" / name)
        files, total = write_manifest(partial)
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    say(f"bundle {out}: {len(chunks)} chunk files, {clips} clips, {len(rank)} train.csv rows, {n_signers} signers (as integer ranks), {len(CODE_FILES)} code files")
    say(f"{files} files plus {MANIFEST}; total size {total} bytes ({total / 1e9:.2f} GB)")
    return files, total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "data" / "kaggle_bundle")
    p.add_argument("--landmarks", type=Path, default=ROOT / "data" / "train_landmarks")
    p.add_argument("--csv", type=Path, default=ROOT / "data" / "csv" / "train.csv")
    p.add_argument("--verify", type=Path, help="only check an existing bundle folder against its manifest")
    p.add_argument("--zip", action="store_true", help="after building, also write <out>.zip and <out>.zip.manifest.txt (for one upload to Drive)")
    p.add_argument("--zip-only", action="store_true", help="do not build: zip the existing --out folder (it must match its manifest)")
    a = p.parse_args(argv)
    if a.verify:
        problems = verify(a.verify)
        print("manifest OK: every file matches and nothing else is there" if not problems else "\n".join(problems))
        return 1 if problems else 0
    if a.zip_only:
        make_zip(a.out, ROOT)
        return 0
    from extract_train_landmarks import VOCAB, VOCAB_SHA256
    build(ROOT, a.out, a.landmarks, a.csv, VOCAB, VOCAB_SHA256)
    if a.zip:
        make_zip(a.out, ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
