"""Text-free evaluation reports. Only callers on Kaggle load real predictions.

Resample clips, paired by ID, 1000 times. Positive paired deltas mean B>A;
p is one-sided Pr(bootstrap delta <= 0), with ties included (identical -> 1).
This is a bootstrap tail fraction, not a two-sided null randomization test.
Groups use the inspected manifest columns signer_id/article_id. Group scores
are descriptive corpus scores, with no group CIs; n<10 warns by default.
"""
import csv
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path

from eval import bootstrap, metrics

N_RESAMPLES = 1000
GROUPS = ("signer_id", "article_id")


def clip_id(value):
    value = value.strip()
    if not value or "/" in value or "\\" in value:
        raise ValueError("clip IDs must be nonempty filenames, not paths")
    return value[:-4] if value.endswith(".mp4") else value


def unique_rows(rows, id_column):
    result = {}
    for row in rows:
        key = clip_id(row[id_column])
        if key in result:
            raise ValueError(f"duplicate clip ID: {key}")
        result[key] = row
    if not result:
        raise ValueError("empty input")
    return result


def read_manifest(path, limit=None, train_manifest=None, *, group=None, metadata_path=None):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        needed = {"clip_id", "article_id", "signer_id", "split"}
        if not (needed if metadata_path is None else {'clip_id', 'group'}) <= set(reader.fieldnames or []):
            raise ValueError(f"manifest needs {sorted(needed)}")
        rows = [dict(row, clip_id=clip_id(row["clip_id"])) for row in reader]
    if metadata_path is not None:
        with open(metadata_path, newline='', encoding='utf-8-sig') as fh:
            reader = csv.DictReader(fh)
            if not needed <= set(reader.fieldnames or []):
                raise ValueError('manifest metadata needs clip_id,article_id,signer_id,split')
            metadata_rows = list(reader)
        metadata = unique_rows(metadata_rows, 'clip_id')
        for row in rows:
            if row['clip_id'] not in metadata:
                raise ValueError('week6 clip missing frozen metadata')
            for key in needed - {'clip_id'}:
                value = metadata[row['clip_id']][key]
                if key in row and row[key] != value:
                    raise ValueError('week6 metadata conflicts with manifest')
                row[key] = value
    if group is not None:
        if any('group' not in row for row in rows):
            raise ValueError('UNKNOWN group column in evaluation manifest')
        rows = [row for row in rows if row['group'] == group]
    unique_rows(rows, "clip_id")
    if any(r["split"] not in ("test", "val", "strict") for r in rows):
        raise ValueError("evaluation manifest must contain only held-out test/val/strict clips")
    if any(not r[g].strip() for r in rows for g in GROUPS):
        raise ValueError("manifest has missing signer/article metadata")
    if train_manifest is not None:
        from core.splits import guard_eval
        guard_eval(rows, train_manifest)
    if group == 'strict' or any(r["split"] == "strict" for r in rows):
        if train_manifest is None:
            raise ValueError("strict split requires full-train clip/article/signer guards")
        from core.splits import read_rows
        train_signers = {r["signer_id"] for r in read_rows(train_manifest)}
        if {r["signer_id"] for r in rows} & train_signers:
            raise ValueError("strict split overlaps training by signer_id")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= len(rows):
            raise ValueError("manifest limit must be a positive integer <= manifest size")
        rows = sorted(rows, key=lambda row: row["clip_id"])[:limit]
    return rows


def read_predictions(source, condition=None):
    """Read existing id,condition,hypothesis CSVs; no prediction files written.

    A multi-condition baseline requires --condition-a/b, never silently overwrites
    duplicate IDs. Also accepts clip_id,hypothesis CSVs for a single system.
    A text stream is accepted so CPU tests need no prediction CSV fixtures.
    """
    def parse(fh):
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        key = "id" if "id" in cols else "clip_id"
        if key not in cols or "hypothesis" not in cols:
            raise ValueError("predictions need id (or clip_id),hypothesis")
        if condition is not None and "condition" not in cols:
            raise ValueError("condition filter requires a condition column")
        rows = [r for r in reader if condition is None or r["condition"] == condition]
        if any(r["hypothesis"] is None for r in rows):
            raise ValueError("prediction row is missing hypothesis")
        return {k: r["hypothesis"] for k, r in unique_rows(rows, key).items()}
    if hasattr(source, "read"):
        return parse(source)
    with open(source, newline="", encoding="utf-8-sig") as fh:
        return parse(fh)


def manifest_identity(rows):
    payload = [{k: r[k] for k in ("clip_id", "article_id", "signer_id", "split")} for r in rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def align_predictions(rows, predictions):
    ids = [r["clip_id"] for r in rows]
    unique_rows(rows, "clip_id")
    missing, extra = set(ids) - set(predictions), set(predictions) - set(ids)
    if missing or extra:
        raise ValueError(f"mismatched clip IDs: missing={sorted(missing)}, extra={sorted(extra)}")
    return [predictions[c] for c in ids]


def breakdowns(rows, hyps, refs, small_group_n=10):
    if isinstance(small_group_n, bool) or not isinstance(small_group_n, int) or small_group_n < 1:
        raise ValueError("small_group_n must be a positive integer")
    result = {}
    for group in GROUPS:
        table = []
        for value in sorted({r[group] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r[group] == value]
            h, ref = [hyps[i] for i in ix], [refs[i] for i in ix]
            table.append({group: value, "n_clips": len(ix),
                          "warning": f"small group: n < {small_group_n}" if len(ix) < small_group_n else "",
                          "metrics": {name: fn(h, ref) for name, fn in metrics.METRICS.items()}})
        result[group] = table
    return result


def summarize(rows, references, systems, seed, *, label, small_group_n=10, provenance=None, cached=None):
    """Compute single-system CIs, group scores and paired B-A comparisons.

    For controls, B=real and A=zeroed/shuffled. For arbitrary systems, insertion
    order gives A then B. Corpus point delta and bootstrap mean_delta are distinct.
    Output contains identifiers and metrics only, never hypotheses/references.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not systems:
        raise ValueError("at least one system is required")
    missing = {r["clip_id"] for r in rows} - set(references)
    if missing:
        raise ValueError(f"missing references for clip IDs: {sorted(missing)}")
    aligned = {name: align_predictions(rows, pred) for name, pred in systems.items()}
    refs = [references[r["clip_id"]] for r in rows]
    out = {"schema_version": 1, "label": label, "seed": seed, "n_resamples": N_RESAMPLES,
           "n_clips": len(rows), "manifest_identity": manifest_identity(rows),
           "clip_ids": [r["clip_id"] for r in rows], "metric_settings": dict(metrics.SETTINGS),
           "small_group_n": small_group_n, "systems": {}, "comparisons": {},
           "versions": {name: metadata.version(name) for name in ("sacrebleu", "rouge-score", "numpy")},
           "provenance": provenance or {}}
    for name, hyps in aligned.items():
        out["systems"][name] = {
            "metrics": {n: (cached.interval(name, n, n_resamples=N_RESAMPLES, seed=seed) if cached is not None else
                            bootstrap.bootstrap_ci(hyps, refs, fn, N_RESAMPLES, seed=seed))
                        for n, fn in metrics.METRICS.items()},
            "breakdowns": breakdowns(rows, hyps, refs, small_group_n)}
    if set(systems) == {"real", "zeroed", "shuffled"}:
        pairs = [(c, "real") for c in ("zeroed", "shuffled")]
    else:
        names = list(systems)
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    for a, b in pairs:
        out["comparisons"][f"{b}-minus-{a}"] = {
            "system_a": a, "system_b": b,
            "metrics": {n: (cached.paired(a, b, n, n_resamples=N_RESAMPLES, seed=seed) if cached is not None else
                            bootstrap.paired_bootstrap(aligned[a], aligned[b], refs, fn, N_RESAMPLES, seed=seed))
                        for n, fn in metrics.METRICS.items()}}
    return out


def markdown(report, include_groups=True):
    lines = [f"# {report['label']}", "", f"Clips: {report['n_clips']}; seed: {report['seed']}; "
             f"bootstrap resamples: {report['n_resamples']}", "",
             "| System | Metric | Estimate | 95% CI |", "|---|---|---:|---|"]
    for name, system in report["systems"].items():
        for metric, value in system["metrics"].items():
            lines.append(f"| {name} | {metric} | {value['estimate']:.4f} | "
                         f"[{value['ci_low']:.4f}, {value['ci_high']:.4f}] |")
    lines += ["", "## Paired comparisons", "",
              "Positive delta means B>A. p is the one-sided bootstrap fraction delta<=0 (ties included).", "",
              "| B minus A | Metric | Point delta | Bootstrap mean delta | 95% CI | p |",
              "|---|---|---:|---:|---|---:|"]
    for name, pair in report["comparisons"].items():
        for metric, v in pair["metrics"].items():
            lines.append(f"| {name} | {metric} | {v['delta']:.4f} | {v['mean_delta']:.4f} | "
                         f"[{v['delta_ci_low']:.4f}, {v['delta_ci_high']:.4f}] | {v['p_value']:.4f} |")
    for name, system in (report["systems"].items() if include_groups else []):
        for group, table in system["breakdowns"].items():
            lines += ["", f"## {name}: {group}", "", "Descriptive scores; no group CIs.", "",
                      f"| {group} | n clips | BLEU | chrF | ROUGE-L | Warning |", "|---|---:|---:|---:|---:|---|"]
            for row in table:
                m = row["metrics"]
                lines.append(f"| {row[group]} | {row['n_clips']} | {m['bleu']:.4f} | {m['chrf']:.4f} | "
                             f"{m['rouge_l']:.4f} | {row['warning']} |")
    if report.get('duplicate_views'):
        lines += ['', '## All clips', '', f"Clips: {report['n_clips']}", '',
                  '## Without duplicates', '', markdown(report['duplicate_views']['without_duplicates'], include_groups)]
    return "\n".join(lines) + "\n"


def write_report(report, output):
    path = Path(output)
    if path.suffix != ".json":
        raise ValueError("metrics output must have a .json suffix")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reject NaN/Infinity instead of writing nonstandard JSON or placeholder values.
    payload = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    return path


def load_report(path, require_controls=False, require_latency=False):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_report(report, require_controls, require_latency)
    return report


def validate_report(report, require_controls=False, require_latency=False):
    """Refuse absent/legacy fields, mismatched groups, nonfinite statistics."""
    def number(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("report needs finite numeric statistics")
    if report.get("schema_version") != 1 or report.get("n_resamples") != N_RESAMPLES:
        raise ValueError("need Phase 1 report schema and 1000 resamples; rescore legacy predictions")
    for key in ("label", "seed", "clip_ids", "manifest_identity", "metric_settings", "comparisons"):
        if key not in report:
            raise ValueError(f"report missing {key}")
    n = report.get("n_clips")
    if not isinstance(n, int) or n < 1 or len(set(report["clip_ids"])) != n or len(report["clip_ids"]) != n:
        raise ValueError("report has invalid clip IDs/count")
    systems = report.get("systems", {})
    if not systems or (require_controls and set(systems) != {"real", "zeroed", "shuffled"}):
        raise ValueError("report requires real, zeroed and shuffled systems" if require_controls else "missing systems")
    if report["metric_settings"] != metrics.SETTINGS:
        raise ValueError("incompatible metric settings; recompute scores")
    for system in systems.values():
        for name in metrics.METRICS:
            value = system["metrics"][name]
            for key in ("estimate", "ci_low", "ci_high"):
                number(value[key])
            if value["n_clips"] != n or value["n_resamples"] != N_RESAMPLES or value["seed"] != report["seed"]:
                raise ValueError("inconsistent system bootstrap provenance")
            if value["ci_low"] > value["ci_high"]:
                raise ValueError("reversed CI")
        for group in GROUPS:
            table = system["breakdowns"][group]
            if not table or sum(row["n_clips"] for row in table) != n:
                raise ValueError("missing/inconsistent group counts")
            for row in table:
                if not row[group] or row["n_clips"] < 1 or "warning" not in row:
                    raise ValueError("invalid group row")
                for name in metrics.METRICS:
                    number(row["metrics"][name])
        if require_latency:
            number(system["resources"]["wall_time_s"])
    if require_controls:
        for control in ("zeroed", "shuffled"):
            pair = report["comparisons"][f"real-minus-{control}"]
            if pair["system_a"] != control or pair["system_b"] != "real":
                raise ValueError("incorrect comparison direction")
            for name in metrics.METRICS:
                v = pair["metrics"][name]
                for key in ("delta", "mean_delta", "delta_ci_low", "delta_ci_high", "p_value"):
                    number(v[key])
                if not 0 <= v["p_value"] <= 1 or v["n_resamples"] != N_RESAMPLES or v["seed"] != report["seed"]:
                    raise ValueError("invalid paired bootstrap provenance")
