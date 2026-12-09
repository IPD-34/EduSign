"""Fail-closed frozen-manifest verification; no manifest files are written."""
import hashlib
from pathlib import Path
import re


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_hashes(checksums, required=()):
    path = Path(checksums).resolve()
    verified = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)', line)
        if not match:
            raise ValueError('invalid SHA256SUMS entry (expected SHA256 filename)')
        digest, name = match.groups()
        relative = Path(name)
        target = (path.parent / relative).resolve()
        if relative.parts and relative.parts[0] == path.parent.name:
            target = (path.parent.parent / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(path.parent) or target in verified:
            raise ValueError('unsafe or duplicate SHA256SUMS path')
        if file_hash(target) != digest.lower():
            raise ValueError(f'frozen manifest hash mismatch: {target.name}')
        verified[target] = digest.lower()
    if not verified:
        raise ValueError('empty SHA256SUMS')
    if any(Path(p).resolve() not in verified for p in required):
        raise ValueError('required input is not covered by SHA256SUMS')
    return {str(k): v for k, v in verified.items()}


def verify_eval(cfg):
    manifest = Path(cfg['manifest']).resolve()
    frozen = cfg.get('group') in ('strict', 'edge') or any(x in manifest.stem.lower() for x in ('strict', 'edge', 'week6'))
    if not frozen and not cfg.get('manifest_hashes'):
        return None
    required = [manifest]
    if cfg.get('exclude_clips'):
        required.append(cfg['exclude_clips'])
    for key in ('manifest_metadata', 'train_manifest'):
        if cfg.get(key):
            required.append(cfg[key])
    return verify_hashes(cfg.get('manifest_hashes') or manifest.parent / 'SHA256SUMS', required)
