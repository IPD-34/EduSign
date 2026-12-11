"""Build a pose-only dataset from explicitly listed clip IDs."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import sys


def read_ids(path):
    with path.open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        if 'clip_id' not in (reader.fieldnames or []):
            raise ValueError('missing clip_id column')
        ids = [row['clip_id'] for row in reader]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate clip IDs')
    if any(not cid or cid in ('.', '..') or '/' in cid or '\\' in cid or ':' in cid for cid in ids):
        raise ValueError('invalid clip ID')
    return ids


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--poses', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--forbid-manifest', type=Path, action='append', default=[])
    parser.add_argument('--allow-missing', action='store_true')
    args = parser.parse_args(argv)
    try:
        ids = read_ids(args.manifest)
        missing = [cid for cid in ids if not (args.poses / (cid + '.pkl')).is_file()]
        if missing and not args.allow_missing:
            print(f'missing={len(missing)}')
            return 1
        for path in args.forbid_manifest:
            overlap = set(ids) & set(read_ids(path))
            if overlap:
                print(f'forbidden={len(overlap)} {path.name}')
                return 1
        out, poses = args.out.resolve(), args.poses.resolve()
        repo = Path(__file__).resolve().parents[1]
        if out.is_relative_to(repo) or out.is_relative_to(poses):
            raise ValueError('invalid output location')
        if out.exists() and (not out.is_dir() or next(out.iterdir(), None) is not None):
            raise ValueError('output must be absent or empty')
        present = sorted(set(ids) - set(missing))
        checksum = hashlib.sha256('\n'.join(present).encode('utf-8')).hexdigest()
        manifest_checksum = hashlib.sha256('\n'.join(sorted(ids)).encode('utf-8')).hexdigest()
        out.mkdir(parents=True, exist_ok=True)
        if args.allow_missing:
            (out / 'missing_ids.txt').write_text(''.join(cid + '\n' for cid in missing), encoding='utf-8')
        for cid in present:
            shutil.copyfile(poses / (cid + '.pkl'), out / (cid + '.pkl'))
        (out / 'files.sha256').write_text(''.join(f'{digest(out / (cid + ".pkl"))}  {cid}.pkl\n' for cid in present),
                                          encoding='utf-8')
        (out / 'ids.sha256').write_text(checksum + '\n', encoding='utf-8')
        (out / 'manifest_ids.sha256').write_text(manifest_checksum + '\n', encoding='utf-8')
        print(f'manifest_rows={len(ids)}\ncopied={len(present)}\nmissing={len(missing)}')
        print(f'forbid_manifest_count={len(args.forbid_manifest)}\nids.sha256={checksum}')
        print(f'manifest_ids.sha256={manifest_checksum}')
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
