"""Clip/article leakage guards shared by training, evaluation and gates."""
import csv


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not {"clip_id", "article_id"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: clip_id and article_id are required")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty manifest")
    for row in rows:
        row["clip_id"] = row["clip_id"].removesuffix(".mp4")
        if not row["clip_id"] or not row["article_id"]:
            raise ValueError(f"{path}: empty clip/article ID")
    if len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate clip IDs")
    return rows


def assert_disjoint(a, b, label="eval/train"):
    for column in ("clip_id", "article_id"):
        shared = {r[column].removesuffix(".mp4") for r in a} & {r[column].removesuffix(".mp4") for r in b}
        if shared:
            raise ValueError(f"{label} overlap by {column}: {len(shared)} shared IDs")


def guard_eval(rows, train_manifest):
    assert_disjoint(rows, read_rows(train_manifest))
