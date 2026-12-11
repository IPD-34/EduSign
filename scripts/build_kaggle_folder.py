"""Build the data-free repo upload folder, then verify the requested constraints."""
import argparse
import csv
from fnmatch import fnmatch
import json
from pathlib import Path
import shutil
import subprocess

EXCLUDED = {'.venv-eval', 'env', '.venv', '.pytest_cache', '.git', '__pycache__', 'local', 'kaggle_build'}
PATTERNS = ('*.pkl', '*.pt', '*.pth', '*.ckpt', '*.mp4', '*.npy', '*.npz', '*.onnx')
TEXT_COLUMNS = ('text', 'sentence', 'caption', 'reference', 'hypothesis', 'prediction')
BOOLEAN_COLUMN_ALLOWLIST = {
    'manifests/edge_text_flags.csv': {'long_sentence', 'short_sentence'},
}
BOOLEAN_VALUES = {'true', 'false', '0', '1'}
REQUIRED = ('core', 'eval', 'data', 'manifests', 'env_pose/pyproject.toml', 'env_pose/uv.lock',
            'experiments', 'notebooks', 'scripts', 'train', 'tests', 'docs', 'requirements-kaggle.txt',
            'requirements-local.txt', 'AGENTS.md', 'manifests/strict.csv', 'manifests/eval300.csv')


def verify(folder):
    folder = Path(folder)
    errors = [f'missing required path: {name}' for name in REQUIRED if not (folder / name).exists()]
    count = total = 0
    for path in sorted(folder.rglob('*')):
        if not path.is_file():
            continue
        count += 1
        size = path.stat().st_size
        total += size
        if any(fnmatch(path.name.lower(), p) for p in PATTERNS):
            errors.append(f'forbidden extension: {path.relative_to(folder)}')
        if size > 5_000_000:
            errors.append(f'file over 5 MB: {path.relative_to(folder)}')
        if path.suffix.lower() == '.csv':
            with path.open(newline='', encoding='utf-8-sig') as fh:
                reader = csv.reader(fh)
                columns = next(reader, [])
                flagged = [(i, col) for i, col in enumerate(columns)
                           if any(word in col.lower() for word in TEXT_COLUMNS)]
                allowed = BOOLEAN_COLUMN_ALLOWLIST.get(path.relative_to(folder).as_posix(), set())
                invalid = any(col not in allowed for _, col in flagged)
                if flagged and not invalid:
                    invalid = any(i >= len(row) or row[i].lower() not in BOOLEAN_VALUES
                                  for row in reader for i, _ in flagged)
            if invalid:
                errors.append(f'text-like CSV header: {path.relative_to(folder)}')
    return {'file_count': count, 'total_bytes': total,
            'top_level': sorted(p.name for p in folder.iterdir()), 'errors': errors}


def build(repo):
    repo = Path(repo).resolve()
    target = repo / 'kaggle_build'
    # Verify the resolved deletion target before any recursive removal.
    if target.resolve() != target or target.parent != repo:
        raise ValueError('build target escapes the repository')
    if target.exists():
        shutil.rmtree(target)
    def ignore(directory, names):
        if Path(directory) == repo / 'env_pose':
            return set(names) - {'pyproject.toml', 'uv.lock'}
        return {n for n in names if n in EXCLUDED or any(fnmatch(n.lower(), p) for p in PATTERNS)}
    folder = target / 'edusign_kaggle'
    shutil.copytree(repo, folder, ignore=ignore)
    revision = {'commit': 'UNKNOWN', 'dirty': 'UNKNOWN'}
    git_dir = repo / '.git'
    if git_dir.is_file() or (git_dir / 'HEAD').is_file():
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True, check=True)
            status = subprocess.run(['git', 'status', '--porcelain'], cwd=repo, capture_output=True, text=True, check=True)
            revision = {'commit': commit.stdout.strip(), 'dirty': bool(status.stdout)}
        except (OSError, subprocess.SubprocessError):
            pass
    (folder / 'build_commit.json').write_text(json.dumps(revision) + '\n', encoding='utf-8')
    return verify(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = build(args.repo)
    print(f"files={result['file_count']} total_bytes={result['total_bytes']}")
    print('top_level=' + ', '.join(result['top_level']))
    for error in result['errors']:
        print('FAIL: ' + error)
    return bool(result['errors'])


if __name__ == '__main__':
    raise SystemExit(main())
