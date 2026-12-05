"""CPU-only numeric/token fixtures; no model, pose files or sentence files."""
import copy
import csv
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import bootstrap, controls, metrics, reporting, run_eval
from scripts import check_gate, generate_baseline_report


ROWS = [{"clip_id": f"c{i}", "article_id": str(i % 2), "signer_id": f"P{i % 2}", "split": "test"}
        for i in range(4)]
REFS = {r["clip_id"]: "a b c d e f" for r in ROWS}
BAD = {r["clip_id"]: "x y z q w v" for r in ROWS}


@pytest.fixture(scope="module")
def report():
    result = reporting.summarize(ROWS, REFS, {"real": REFS, "zeroed": BAD, "shuffled": BAD},
                                 42, label="zero_shot_first100")
    return result


@pytest.mark.parametrize("metric", list(metrics.METRICS))
def test_bootstrap_sanity_1000(metric):
    fn = metrics.METRICS[metric]
    identical = bootstrap.paired_bootstrap(list(REFS.values()), list(REFS.values()),
                                          list(REFS.values()), fn, 1000, seed=42)
    different = bootstrap.paired_bootstrap(list(BAD.values()), list(REFS.values()),
                                          list(REFS.values()), fn, 1000, seed=42)
    assert identical["delta"] == identical["mean_delta"] == 0
    assert identical["p_value"] == 1
    assert different["mean_delta"] > 0 and different["p_value"] < 0.05
    print(f"{metric}: identical delta={identical['delta']}, p={identical['p_value']}; "
          f"different delta={different['delta']}, p={different['p_value']}")


def test_ids_are_aligned_by_id_not_row_order():
    assert reporting.align_predictions(ROWS, dict(reversed(list(REFS.items())))) == list(REFS.values())
    for pred in ({**REFS, "extra": "x"}, {k: v for k, v in REFS.items() if k != "c0"}):
        with pytest.raises(ValueError, match="mismatched clip IDs"):
            reporting.summarize(ROWS, REFS, {"A": REFS, "B": pred}, 42, label="test")
    with pytest.raises(ValueError, match="missing references"):
        reporting.summarize(ROWS, {}, {"A": REFS}, 42, label="test")


def test_existing_prediction_csv_in_memory():
    source = io.StringIO("id,condition,hypothesis\nc0.mp4,real,a\nc0,zeroed,\n")
    assert reporting.read_predictions(source, "zeroed") == {"c0": ""}
    source.seek(0)
    with pytest.raises(ValueError, match="duplicate clip ID"):
        reporting.read_predictions(source)
    with pytest.raises(ValueError, match="predictions need"):
        reporting.read_predictions(io.StringIO("bad\nx\n"))
    with pytest.raises(ValueError, match="condition"):
        reporting.read_predictions(io.StringIO("clip_id,hypothesis\nc0,a\n"), "real")


def test_manifest_schema_limit_and_leakage(tmp_path):
    path = tmp_path / "ids.csv"
    def save(rows):
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
            writer.writeheader()
            writer.writerows(rows)
    save(list(reversed(ROWS)))
    assert reporting.read_manifest(path, 2) == ROWS[:2]
    save([{**ROWS[0], "split": "train"}])
    with pytest.raises(ValueError, match="held-out"):
        reporting.read_manifest(path)
    save([ROWS[0], ROWS[0]])
    with pytest.raises(ValueError, match="duplicate"):
        reporting.read_manifest(path)
    save(ROWS)
    with pytest.raises(ValueError, match="limit"):
        reporting.read_manifest(path, 5)


def test_single_ci_breakdowns_and_markdown(report):
    reporting.validate_report(report, require_controls=True)
    assert report["n_resamples"] == 1000
    assert set(report["comparisons"]) == {"real-minus-zeroed", "real-minus-shuffled"}
    for system in report["systems"].values():
        for group in reporting.GROUPS:
            assert sum(r["n_clips"] for r in system["breakdowns"][group]) == len(ROWS)
            assert all(r["warning"] for r in system["breakdowns"][group])
        assert system["metrics"]["chrf"]["ci_low"] <= system["metrics"]["chrf"]["ci_high"]
    text = reporting.markdown(report)
    assert "signer_id" in text and "article_id" in text and "small group" in text
    assert "signer_id" not in reporting.markdown(report, include_groups=False)


def test_no_text_in_reports_and_seed_determinism(report, tmp_path):
    path = tmp_path / "metrics.json"
    reporting.write_report(report, path)
    raw = path.read_text()
    assert all(value not in raw for value in list(REFS.values()) + list(BAD.values()))
    assert reporting.load_report(path) == report
    duplicate = reporting.summarize(ROWS, REFS, {"real": REFS, "zeroed": BAD, "shuffled": BAD},
                                    42, label="zero_shot_first100")
    assert duplicate == report


def test_small_group_threshold_is_explicit():
    tables = reporting.breakdowns(ROWS, list(REFS.values()), list(REFS.values()), small_group_n=2)
    assert not any(row["warning"] for rows in tables.values() for row in rows)
    with pytest.raises(ValueError):
        reporting.breakdowns(ROWS, list(REFS.values()), list(REFS.values()), small_group_n=0)


def test_control_matches_old_loop_exactly_and_rejects_duplicate_ids():
    ids = [r["clip_id"] for r in ROWS]
    rng, shuffled = random.Random(42), ids[:]
    while True:
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(ids, shuffled)) or len(ids) < 2:
            break
    assert controls.shuffle_mapping(ids, 42) == dict(zip(ids, shuffled))
    with pytest.raises(ValueError, match="unique"):
        controls.shuffle_mapping(["x", "x"], 42)


def test_zeroed_mock_output_degenerates_and_shuffle_uses_sorted_ids():
    def load(cid):
        n = int(cid[1:]) + 1
        return {"keypoints": np.full((3, 1, 133, 2), n), "scores": np.ones((3, 1, 133))}
    def mock(pose):
        return str(np.sum(pose["keypoints"]))
    ids = [r["clip_id"] for r in reversed(ROWS)]
    assert set(run_eval.run_clips(ids, load, "zeroed", 256, 42, mock)) == {"0"}
    expected = controls.shuffle_mapping(sorted(ids), 42)
    assert run_eval.run_clips(ids, load, "shuffled", 256, 42, mock) == [mock(load(expected[c])) for c in ids]


def test_eval_runner_wires_all_reports_using_mock_only(monkeypatch):
    cfg = {"control": "all", "max_frames": 256, "seed": 42, "label": "synthetic"}
    def load(cid):
        return {"keypoints": np.ones((3, 1, 133, 2)), "scores": np.ones((3, 1, 133))}
    # No real model, no prediction writer and no GPU API invoked.
    monkeypatch.setattr(run_eval, "git_info", lambda: {})
    result = run_eval.evaluate_manifest(ROWS, REFS, cfg, load, lambda pose: "a b c d e f", "cpu", {})
    reporting.validate_report(result, require_controls=True)
    assert all(s["resources"]["peak_gpu_mem_mb"] is None for s in result["systems"].values())


def test_score_cli_does_not_import_or_build_model(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval.reporting, "read_manifest", lambda *a: ROWS)
    monkeypatch.setattr(run_eval, "read_references", lambda p: REFS)
    monkeypatch.setattr(run_eval.reporting, "read_predictions", lambda p, c: REFS if p == "B" else BAD)
    def forbidden(*a):
        pytest.fail("model loading is forbidden")
    monkeypatch.setattr(run_eval, "build_translate", forbidden)
    out = tmp_path / "scores.json"
    result = run_eval.cli(["score", "--manifest", "m", "--train-manifest", "t", "--references", "r", "--predictions-a", "A",
                           "--predictions-b", "B", "--seed", "42", "--label", "synthetic", "--out", str(out)])
    assert set(result["systems"]) == {"A", "B"} and "B-minus-A" in result["comparisons"]
    assert out.is_file() and out.with_suffix(".md").is_file()


def test_config_main_writes_only_metrics_with_mocked_model(monkeypatch, tmp_path, report):
    cfg = {key: str(tmp_path / key) for key in
           ("unisign_dir", "checkpoint", "pose_dir", "manifest", "references", "out_dir")}
    cfg.update(control="all", dtype="fp32", seed=42, max_frames=256)
    cfg["train_manifest"] = "train.csv"
    monkeypatch.setattr(run_eval, "load_config", lambda p: cfg)
    monkeypatch.setattr(run_eval, "cuda_available", lambda: False)
    monkeypatch.setattr(reporting, "read_manifest", lambda *a: ROWS)
    monkeypatch.setattr(run_eval, "read_references", lambda p: REFS)
    monkeypatch.setattr(run_eval, "make_pose_loader", lambda p: None)
    monkeypatch.setattr(run_eval, "build_translate", lambda c: (None, "cpu", {}))
    result = copy.deepcopy(report)
    result["label"] = "synthetic"
    monkeypatch.setattr(run_eval, "evaluate_manifest", lambda *a: result)
    run_eval.main("config")
    folder = Path(cfg["out_dir"])
    assert {p.name for p in folder.iterdir()} == {"summary.json", "summary.md"}
    assert result["total_resources"]["wall_time_s"] >= 0


def test_gate_reads_metrics_only(report, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(reporting, "read_manifest", lambda *a: ROWS)
    path = tmp_path / "metrics.json"
    reporting.write_report(report, path)
    check_gate.main(["--metrics", str(path), "--manifest", "m", "--train-manifest", "t"])
    text = capsys.readouterr().out
    assert all(name in text for name in ("real", "zeroed", "shuffled", "95% CI"))


def test_baseline_requires_complete_inputs_and_preserves_output(report, tmp_path):
    path, output = tmp_path / "metrics.json", tmp_path / "baseline.md"
    reporting.write_report(report, path)
    with pytest.raises(KeyError):  # no GPU measurements in synthetic fixture
        generate_baseline_report.main(["--metrics", str(path), "--out", str(output)])
    assert not output.exists()
    with pytest.raises(FileNotFoundError):
        generate_baseline_report.build_report([tmp_path / "absent.json"])
    partial = copy.deepcopy(report)
    partial["systems"].pop("zeroed")
    with pytest.raises(ValueError, match="real, zeroed and shuffled"):
        reporting.validate_report(partial, require_controls=True)
    # Measurements come from the synthetic mock runner clock, never invented.
    cfg = {"control": "all", "max_frames": 256, "seed": 42, "label": "synthetic_first100"}
    timed = run_eval.evaluate_manifest(ROWS, REFS, cfg,
                                     lambda cid: {"keypoints": np.ones((1, 1, 133, 2)), "scores": np.ones((1, 1, 133))},
                                     lambda pose: "a b c d e f", "cpu", {})
    # Actual CPU mock timings and computed synthetic metrics; no GPU measurements.
    reporting.write_report(timed, path)
    text = generate_baseline_report.build_report([path])
    assert "Provisional first-100" in text and "signer_id" in text and "Latency note" in text
    assert "ROUGE-L" in text and "shuffled" in text
    generate_baseline_report.main(["--metrics", str(path), "--out", str(output)])
    original = output.read_text()
    path.write_text(json.dumps(report))  # incomplete: intentionally missing measured resources
    with pytest.raises(KeyError):
        generate_baseline_report.main(["--metrics", str(path), "--out", str(output)])
    assert output.read_text() == original


def test_rouge_score_tokenization_case_and_empty():
    assert metrics.rouge_l(["ABC, def!"], ["abc def"]) == pytest.approx(100)
    assert metrics.rouge_l([""], ["abc"]) == 0
    assert metrics.chrf(["ABC"], ["abc"]) < metrics.chrf(["abc"], ["abc"])


def test_configs_expand_user_paths_and_use_real_repo_schema(monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    names = ("UNISIGN_DIR", "CHECKPOINT", "POSE_DIR", "REFERENCES", "FIRST100_OUT", "RANDOM300_OUT")
    for name in names:
        monkeypatch.setenv("EDUSIGN_" + name, name.lower())
    for stem, expected in (("first100", 100), ("random300", 300)):
        cfg = run_eval.load_config(repo / "experiments" / f"zero_shot_{stem}.yaml")
        assert cfg["control"] == "all" and cfg["dtype"] == "fp32" and cfg["max_frames"] == 256
        rows = reporting.read_manifest(repo / cfg["manifest"], cfg.get("limit"))
        assert len(rows) == expected and all(row["split"] == "test" for row in rows)
    monkeypatch.delenv("EDUSIGN_CHECKPOINT")
    with pytest.raises(ValueError, match="unresolved"):
        run_eval.load_config(repo / "experiments" / "zero_shot_first100.yaml")


def test_gate_prediction_route_and_required_arguments(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check_gate.reporting, "read_manifest", lambda *a: ROWS)
    monkeypatch.setattr(check_gate, "read_references", lambda *a: REFS)
    monkeypatch.setattr(check_gate.reporting, "read_predictions", lambda p, c: REFS if c == "real" else BAD)
    out = tmp_path / "gate.json"
    result = check_gate.main(["--predictions", "existing", "--manifest", "m", "--train-manifest", "t", "--references", "r",
                              "--seed", "42", "--out", str(out)])
    assert out.is_file() and set(result["systems"]) == {"real", "zeroed", "shuffled"}
    with pytest.raises(SystemExit):
        check_gate.main(["--predictions", "existing"])


def test_report_rejects_nonfinite_legacy_and_wrong_suffix(report, tmp_path):
    with pytest.raises(ValueError, match="schema"):
        reporting.validate_report({})
    bad = copy.deepcopy(report)
    bad["systems"]["real"]["metrics"]["bleu"]["estimate"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        reporting.validate_report(bad)
    with pytest.raises(ValueError):
        reporting.write_report(bad, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
    with pytest.raises(ValueError, match=".json"):
        reporting.write_report(report, tmp_path / "bad.csv")
