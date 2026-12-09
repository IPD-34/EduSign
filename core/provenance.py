"""Read revision metadata without executing any Git command or changing state."""
import os
from pathlib import Path
import re


def git_hash(repo=None, supplied=None):
    supplied = supplied or os.environ.get("EDUSIGN_GIT_HASH")
    if supplied:
        return supplied if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", supplied) else "UNKNOWN"
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    directory = root / '.git'
    try:
        head = (directory / 'HEAD').read_text().strip()
        if head.startswith('ref: '):
            ref = (directory / head[5:]).resolve()
            if not ref.is_relative_to(directory.resolve()):
                return 'UNKNOWN'
            head = ref.read_text().strip()
        return head if re.fullmatch(r'[0-9a-fA-F]{40}|[0-9a-fA-F]{64}', head) else 'UNKNOWN'
    except (OSError, ValueError):
        # Exported zip, packed refs, or worktree metadata: operator can supply hash.
        return 'UNKNOWN'
