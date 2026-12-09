"""ID-only overlap audit. Fractions use unique IDs, not sentence rows."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from core.splits import read_rows
from core.provenance import git_hash


def overlap(train, evaluation):
    result = {"train_clips": len(train), "eval_clips": len(evaluation)}
    for key in ("clip_id", "article_id", "signer_id"):
        if any(not r.get(key) for r in train + evaluation):
            raise ValueError(f"missing {key}")
        a, b = {r[key] for r in train}, {r[key] for r in evaluation}
        shared = len(a & b)
        result[key] = {"shared": shared, "train_unique": len(a), "eval_unique": len(b),
                       "train_fraction": shared / len(a), "eval_fraction": shared / len(b)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    train = read_rows(os.path.expandvars(cfg["train_manifest"]))
    reports = [overlap(train, read_rows(os.path.expandvars(p))) for p in cfg["eval_manifests"]]
    print(json.dumps({"git_hash": git_hash(cfg.get("repo_root"), cfg.get("git_hash")),
                      "config": cfg, "seed": cfg["seed"], "overlaps": reports}, indent=2))
    return int(any(r["clip_id"]["shared"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
