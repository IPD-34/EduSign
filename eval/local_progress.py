"""Atomic local prediction progress and a persistent one-shot strict guard."""
from datetime import datetime, timezone
import json
from pathlib import Path

from core.session import atomic_json
from scripts.log_decision import append_decision

REPO = Path(__file__).resolve().parents[1]


def outside_repo(path):
    path = Path(path).resolve()
    if path.is_relative_to(REPO):
        raise ValueError('poses, references, predictions and run locks must remain outside the repo')
    return path


class Progress:
    def __init__(self, path, identity, resume=False, force=False):
        self.path = outside_repo(path)
        self.data = {'identity': identity, 'completed': {}}
        if force:
            atomic_json(self.path, self.data)
        elif self.path.exists():
            if not resume:
                raise FileExistsError('prediction progress exists; use --resume')
            self.data = json.loads(self.path.read_text())
            if self.data.get('identity') != identity:
                raise ValueError('resume input/config hashes differ')

    def get(self, condition, cid):
        return self.data['completed'].get(condition, {}).get(cid)

    def put(self, condition, cid, hypothesis, source_frames, observed_frames):
        self.data['completed'].setdefault(condition, {})[cid] = {
            'hypothesis': hypothesis, 'source_frames': source_frames, 'observed_frames': observed_frames}
        atomic_json(self.path, self.data)


def claim_lock(path, config_hash, adapter_hash, *, resume=False, force=False, reason=None, decision_log=None,
               adapter_size=None, preflight=None):
    path = outside_repo(path)
    entry = {'config_hash': config_hash, 'adapter_hash': adapter_hash,
             'adapter_size': adapter_size, 'preflight': preflight,
             'date': datetime.now(timezone.utc).isoformat(), 'status': 'in_progress'}
    if force:
        if not reason or not decision_log:
            raise ValueError('forced strict run requires --reason and a decision log')
        append_decision(decision_log, 'Force strict evaluation rerun', 'Retain previous strict result', reason)
    if path.exists():
        try:
            previous = json.loads(path.read_text())
        except json.JSONDecodeError:
            if not force:
                raise ValueError('incomplete one-shot lock; explicit --force and reason are required')
            previous = {'status': 'incomplete_lock'}
        if resume and not force and previous.get('status') == 'in_progress':
            if any(previous.get(k) != entry[k] for k in ('config_hash', 'adapter_hash')):
                raise ValueError('one-shot resume hashes differ')
            return previous
        if not force:
            raise FileExistsError('strict run already claimed; --force and a reason are required')
        entry['previous'] = previous
        atomic_json(path, entry)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as fh:
            json.dump(entry, fh)
    return entry


def finish_lock(path):
    path = outside_repo(path)
    entry = json.loads(path.read_text())
    entry['status'] = 'completed'
    atomic_json(path, entry)
