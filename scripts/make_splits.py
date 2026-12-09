"""Seeded, ID-only STEM splits; never reads reference or media files.

full_manifests may be the complete ID index or its existing partition files.
Validation and eval300b also exclude training articles, preserving repo guards.
Output files are never overwritten. All policy and paths come from one YAML.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from core.splits import read_rows
from core.provenance import git_hash

FIELDS = ("clip_id", "article_id", "signer_id", "split")


def merged(paths):
    rows = {}
    for path in paths:
        for row in read_rows(os.path.expandvars(path)):
            item = {k: row[k] for k in FIELDS}
            old = rows.get(item["clip_id"])
            if old and any(old[k] != item[k] for k in FIELDS[:3]):
                raise ValueError("inconsistent ID metadata across source manifests")
            rows[item["clip_id"]] = item
    return sorted(rows.values(), key=lambda r: r["clip_id"])


def create(cfg):
    rng = random.Random(cfg["seed"])
    full = merged(cfg.get("full_manifests") or [cfg["full_manifest"]])
    train = merged(cfg["train_manifests"])
    old_eval = read_rows(cfg["eval300_manifest"])
    blocked_ids = {r["clip_id"] for r in train + old_eval}
    blocked_articles = {r["article_id"] for r in train + old_eval}
    candidates = [r for r in full if r["clip_id"] not in blocked_ids and r["article_id"] not in blocked_articles]

    def take(n, eligible=None):
        nonlocal candidates
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("split sizes must be positive integers")
        available = [r for r in candidates if eligible is None or r["clip_id"] in eligible]
        if len(available) < n:
            raise ValueError(f"insufficient article-disjoint candidates: need {n}, have {len(available)}")
        rng.shuffle(available)
        selected = sorted(available[:n], key=lambda r: r["clip_id"])
        used_ids = {r["clip_id"] for r in selected}
        candidates = [r for r in candidates if r["clip_id"] not in used_ids]
        return selected

    validation_eligible = None
    if cfg.get("validation_source_manifests"):
        validation_eligible = {r["clip_id"] for r in merged(cfg["validation_source_manifests"])}
    val = take(cfg["validation_size"], validation_eligible)
    # Both eval sets belong to test: sharing test articles is permitted, but
    # never clips or training/validation articles. Exclude earlier validation too.
    previous_val = merged(cfg.get("eval300b_exclude_manifests", []))
    forbidden_ids = blocked_ids | {r["clip_id"] for r in val + previous_val}
    forbidden_articles = {r["article_id"] for r in train + val + previous_val}
    candidates = [r for r in full if r["clip_id"] not in forbidden_ids and r["article_id"] not in forbidden_articles]
    eligible = None
    if cfg.get("eval300b_source_manifests"):
        eligible = {r["clip_id"] for r in merged(cfg["eval300b_source_manifests"])}
    evalb = take(cfg["eval300b_size"], eligible)
    heldout = candidates  # remaining clips from non-training articles; no guessed size
    train_signers = {r["signer_id"] for r in train}
    strict = [r for r in heldout if r["signer_id"] not in train_signers]
    outputs = {"validation": val, "eval300b": evalb, "article_heldout": heldout, "strict": strict}
    if cfg.get("new_training"):
        policy = cfg["new_training"]
        excluded = {r["clip_id"] for r in read_rows(policy["exclude_manifest"])}
        outputs["new_training"] = [r for r in read_rows(policy["source_manifest"]) if r["clip_id"] not in excluded]
        if len(outputs["new_training"]) != policy["size"]:
            raise ValueError("new training difference does not have the requested size")
    if any(Path(cfg["outputs"][key]).exists() for key in outputs):
        raise FileExistsError("refusing to overwrite an existing split")
    if len(set(cfg["outputs"].values())) != len(outputs):
        raise ValueError("split output paths must be distinct")
    for key, rows in outputs.items():
        path = Path(cfg["outputs"][key])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            split = "train" if key == "new_training" else "val" if key == "validation" else "test"
            writer.writerows({**{k: r[k] for k in FIELDS}, "split": split} for r in rows)
    return {key: {"clips": len(rows), "signers": len({r["signer_id"] for r in rows}),
                  "articles": len({r["article_id"] for r in rows})} for key, rows in outputs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(parser.parse_args(argv).config).read_text())
    counts = create(cfg)
    print(json.dumps({"git_hash": git_hash(cfg.get("repo_root"), cfg.get("git_hash")),
                      "config": cfg, "seed": cfg["seed"], "splits": counts}, indent=2))
    if counts["strict"]["clips"] < 30:
        print("UNUSABLE strict set: fewer than 30 clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
