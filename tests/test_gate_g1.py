"""CPU token fixtures; prediction CSVs are StringIO, never disk files/sentences."""
import copy
import csv
import io
import json
from pathlib import Path

import pytest

from eval import gate_g1 as g1, reporting
from scripts import log_decision, make_strict_provisional

ROWS = [{"clip_id": f"c{i}", "article_id": str(10 + i % 2), "signer_id": f"P{i % 2}", "split": "test"}
        for i in range(6)]
TRAIN = [{"clip_id": "t0", "article_id": "99", "signer_id": "P0", "split": "train"}]
REFS = {r["clip_id"]: "a b c d e f" for r in ROWS}
BAD = {r["clip_id"]: "u v w x y z" for r in ROWS}


def meta(predictions, adapter=False, all_controls=False):
    systems = {"real": predictions}
    if all_controls:
        systems.update(zeroed=BAD, shuffled=BAD)
    return reporting.summarize(ROWS, REFS, systems, 42, label="synthetic",
        provenance={"num_beams": 4, "max_new_tokens": 100,
                    "config": {"control": "all" if all_controls else "real", "checkpoint": "synthetic_base",
                               "adapter_path": "synthetic_adapter" if adapter else None,
                               "dtype": "fp32", "max_frames": 256, "seed": 42}})


@pytest.fixture(scope="module")
def artifacts():
    base = meta(BAD)
    fine = meta(REFS, adapter=True, all_controls=True)
    result = g1.build_report(ROWS, TRAIN, REFS, BAD, REFS, base, fine, fine, seed=42, label="synthetic")
    return base, fine, result


def test_synthetic_pass(artifacts):
    _, _, result = artifacts
    assert result["g1"]["verdict"] == "PASS"
    stats = result["comparisons"]["finetuned-minus-baseline"]["metrics"]
    print("SYNTHETIC PASS:", json.dumps({k: {v: stats[k][v] for v in ("mean_delta", "p_value")} for k in ("bleu", "chrf")}))


@pytest.mark.parametrize("metric", ["bleu", "chrf"])
def test_fail_on_delta_threshold(artifacts, metric):
    stats = artifacts[2]["comparisons"]["finetuned-minus-baseline"]["metrics"]
    limits = g1.thresholds()
    limits[metric + "_mean_delta_min"] = stats[metric]["mean_delta"] + 1
    decision = g1.verdict(stats, limits)
    assert decision["verdict"] == "FAIL" and decision["failed_conditions"] == [f"{metric} mean delta below minimum"]
    print(f"SYNTHETIC FAIL {metric} threshold override:", decision)


def test_fail_on_p_value_with_default_thresholds(artifacts):
    baseline = dict(REFS)
    baseline["c0"] = BAD["c0"]  # only one informative clip -> weak paired evidence
    fine_meta = artifacts[1]
    result = g1.build_report(ROWS, TRAIN, REFS, baseline, REFS, meta(baseline), fine_meta, fine_meta,
                             seed=42, label="synthetic")
    failed = result["g1"]["failed_conditions"]
    assert result["g1"]["verdict"] == "FAIL"
    assert failed and all("p-value" in condition for condition in failed)
    stats = result["comparisons"]["finetuned-minus-baseline"]["metrics"]
    print("SYNTHETIC FAIL p-value:", {k: stats[k]["p_value"] for k in ("bleu", "chrf")}, failed)


def test_prediction_csv_parsing_is_memory_only():
    stream = io.StringIO("id,condition,hypothesis\nc0,real,a\nc0,zeroed,x\n")
    assert g1.read_real_predictions(stream) == {"c0": "a"}
    assert g1.read_real_predictions(io.StringIO("clip_id,hypothesis\nc0,a\n")) == {"c0": "a"}


def test_mismatched_ids_raise(artifacts):
    base, fine, _ = artifacts
    with pytest.raises(ValueError, match="mismatched clip IDs"):
        g1.build_report(ROWS, TRAIN, REFS, BAD, {k:v for k,v in REFS.items() if k != "c0"},
                        base, fine, fine, seed=42, label="synthetic")


@pytest.mark.parametrize("column", ["clip_id", "article_id"])
def test_train_eval_overlap_raises(artifacts, column):
    training = [dict(TRAIN[0], **{column: ROWS[0][column]})]
    with pytest.raises(ValueError, match="overlap by " + column):
        g1.build_report(ROWS, training, REFS, BAD, REFS, *artifacts[:2], artifacts[1], seed=42, label="synthetic")


def test_missing_control_file_or_system_raises(artifacts, tmp_path):
    with pytest.raises(FileNotFoundError):
        g1.load_controls(tmp_path / "missing.json", ROWS)
    controls = copy.deepcopy(artifacts[1])
    controls["systems"].pop("zeroed")
    with pytest.raises(ValueError, match="real, zeroed and shuffled"):
        g1.build_report(ROWS, TRAIN, REFS, BAD, REFS, artifacts[0], artifacts[1], controls, seed=42, label="synthetic")


@pytest.mark.parametrize("key,value", [("num_beams", 5), ("max_new_tokens", 99), ("num_beams", None)])
def test_decoding_unknown_or_wrong_raises(artifacts, key, value):
    base, fine, _ = artifacts
    broken = copy.deepcopy(base)
    if value is None:
        broken["provenance"].pop(key)
    else:
        broken["provenance"][key] = value
    with pytest.raises(ValueError, match="decoding"):
        g1.build_report(ROWS, TRAIN, REFS, BAD, REFS, broken, fine, fine, seed=42, label="synthetic")


def write_manifest(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=make_strict_provisional.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_strict_script_on_tiny_id_fixture(tmp_path, capsys):
    source, training = tmp_path / "heldout.csv", tmp_path / "train.csv"
    output = tmp_path / "strict_PROVISIONAL.csv"
    report = tmp_path / "strict_PROVISIONAL.json"
    write_manifest(source, ROWS)
    write_manifest(training, TRAIN)
    code = make_strict_provisional.main(["--source", str(source), "--train", str(training),
                                         "--out", str(output), "--report", str(report)])
    assert code == 2
    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 3 and {r["signer_id"] for r in rows} == {"P1"}
    counts = json.loads(report.read_text())
    assert counts["n_clips"] == 3 and counts["n_signers"] == 1 and not counts["usable"]
    assert "UNUSABLE" in capsys.readouterr().out
    assert report.with_suffix(".md").is_file()


def test_log_append_does_not_overwrite_or_read_evidence_file(tmp_path):
    log = tmp_path / "decisions.md"
    original = "# Decisions\n\n| Decision | Alternatives | Evidence | Date |\n|---|---|---|---|\n"
    log.write_text(original)
    first = log_decision.append_decision(log, "retain | adapter", "rerun", "synthetic checks passed", "2026-12-05")
    second = log_decision.append_decision(log, "hold", "proceed", "strict set empty", "2026-12-05")
    assert log.read_text() == original + first + second
    assert "retain \\| adapter" in first
    with pytest.raises(ValueError):
        log_decision.append_decision(log, "x", "y", '{"metric":1}', "2026-12-05")
    assert log.read_text() == original + first + second
    metric_file = tmp_path / "metrics.json"
    metric_file.write_text("{}")
    with pytest.raises(ValueError, match="never a metric/data file"):
        log_decision.append_decision(metric_file, "x", "y", "summary", "2026-12-05")
    assert metric_file.read_text() == "{}"


def test_cli_writes_only_metric_count_reports(artifacts, tmp_path, monkeypatch):
    base, fine, result = artifacts
    manifest, train = tmp_path / "ids.csv", tmp_path / "train.csv"
    write_manifest(manifest, ROWS)
    write_manifest(train, TRAIN)
    paths = [tmp_path / n for n in ("base.json", "fine.json", "controls.json")]
    for path, report in zip(paths, (base, fine, fine)):
        path.write_text(json.dumps(report))
    monkeypatch.setattr(g1, "read_real_predictions", lambda p: BAD if p == "baseline-memory" else REFS)
    monkeypatch.setattr(g1, "read_references", lambda p: REFS)
    # Reuse already computed actual synthetic statistics; parser/writers are under test.
    monkeypatch.setattr(g1, "build_report", lambda *a, **k: result)
    out = tmp_path / "g1.json"
    args = ["--manifest", str(manifest), "--train-manifest", str(train),
            "--baseline-predictions", "baseline-memory", "--finetuned-predictions", "fine-memory",
            "--baseline-metadata", str(paths[0]), "--finetuned-metadata", str(paths[1]),
            "--controls-metrics", str(paths[2]), "--references", "refs-memory", "--label", "synthetic", "--out", str(out)]
    assert g1.main(args) == 0
    payload = out.read_text()
    assert "clip_ids" not in payload and "hypothesis" not in payload and "reference" not in payload
    assert REFS["c0"] not in payload and BAD["c0"] not in payload
    md = out.with_suffix(".md").read_text()
    assert all(term in md for term in ("PASS", "signer_id", "article_id", "zeroed", "shuffled"))
    failing = copy.deepcopy(result)
    stats = failing["comparisons"]["finetuned-minus-baseline"]["metrics"]
    minimum = stats["bleu"]["mean_delta"] + 1
    limits = g1.thresholds(bleu=minimum)
    failing["g1"] = {**g1.verdict(stats, limits), "thresholds": limits, "delta_statistic": "bootstrap mean_delta"}
    monkeypatch.setattr(g1, "build_report", lambda *a, **k: failing)
    assert g1.main(args + ["--min-bleu-delta", str(minimum)]) == 1


def test_yaml_config_expands_paths_and_cli_overrides(tmp_path, monkeypatch):
    import yaml
    cfg = {k: "synthetic" for k in ("manifest", "train_manifest", "baseline_predictions", "finetuned_predictions",
                                     "baseline_metadata", "finetuned_metadata", "controls_metrics", "references", "label")}
    cfg["out"] = "${G1_TEST_OUT}/result.json"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv("G1_TEST_OUT", raising=False)
    with pytest.raises(ValueError, match="UNKNOWN/unresolved"):
        g1.main(["--config", str(path)])
    monkeypatch.setenv("G1_TEST_OUT", str(tmp_path))
    def stop(path, **kwargs):
        assert path == "override-manifest"
        raise ValueError("synthetic preflight stop")
    monkeypatch.setattr(g1.reporting, "read_manifest", stop)
    with pytest.raises(ValueError, match="synthetic preflight"):
        g1.main(["--config", str(path), "--manifest", "override-manifest"])
