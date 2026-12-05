"""Cooperative session deadlines, path guards and atomic metadata/checkpoints."""
import json
import os
from pathlib import Path
import time


class SessionStop(RuntimeError):
    pass


class Session:
    def __init__(self, limit_seconds, reserve_seconds, clock=time.monotonic):
        if not 0 < reserve_seconds < limit_seconds:
            raise ValueError("require 0 < reserve_seconds < limit_seconds")
        self.clock, self.started = clock, clock()
        self.deadline = self.started + limit_seconds - reserve_seconds
        self.events = []

    def check(self):
        if self.clock() >= self.deadline:
            raise SessionStop("session reserve reached; safe stop requested")

    def event(self, kind, started, **fields):
        value = {"kind": kind, "seconds": self.clock() - started, **fields}
        self.events.append(value)
        return value


def within(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def safe_layout(working_root, cache_root, output_root, input_root):
    roots = [Path(p).resolve() for p in (working_root, cache_root, output_root, input_root)]
    work, cache, out, inputs = roots
    if cache == work or not within(cache, work):
        raise ValueError("cache must be a strict child of the configured session working root")
    if within(cache, out) or within(out, cache):
        raise ValueError("video/pose cache and saved output must be disjoint")
    if within(cache, inputs) or within(out, inputs) or within(inputs, cache) or within(inputs, out):
        raise ValueError("cache/output cannot overlap the configured Kaggle input root")
    return cache, out


def saved_path(path, output_root):
    path = Path(path).resolve()
    if not within(path, output_root):
        raise ValueError("saved path escapes output root")
    if path.suffix != ".json" and path.name != "best_adapter.pt":
        raise ValueError("saved output allows only best_adapter.pt and metrics/timing JSON")
    return path


def atomic_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(payload + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_state(path, value):
    """Kaggle only; tests mock this writer or use in-memory state."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save(value, tmp)
    os.replace(tmp, path)
