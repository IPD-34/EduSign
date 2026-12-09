# Progress audit

| Question | CONFIRMED / NOT FOUND / INFERRED | file:line | quote |
|---|---|---|---|
| 1: shuffled mapping | CONFIRMED | eval/run_eval.py:138 | mapping = controls.shuffle_mapping(sorted(clip_ids), seed) if control == "shuffled" else None |
| 1: shuffled pose | CONFIRMED | eval/run_eval.py:152 | pose = load_pose(mapping[cid]) |
| 1: no fixed points, except fewer than two clips | CONFIRMED | eval/controls.py:67 | if all(a != b for a, b in zip(ids, shuffled)) or len(ids) < 2: |
| 1: strict seed | CONFIRMED | experiments/local_week6_zero_shot.yaml:25 | seed: 42 |
| 1: adapter seed | CONFIRMED | experiments/local_week6_strict.yaml:27 | seed: 42 |
| 1: shared manifest, zero-shot | CONFIRMED | experiments/local_week6_zero_shot.yaml:3 | manifest: ${EDUSIGN_P1_MANIFESTS}/week6_pose_clips.csv |
| 1: shared manifest, adapter; same permutation INFERRED from identical IDs and seed, actual outputs UNKNOWN | INFERRED | experiments/local_week6_strict.yaml:4 | manifest: ${EDUSIGN_P1_MANIFESTS}/week6_pose_clips.csv |
| 2: real pose | CONFIRMED | eval/run_eval.py:148 | pose = load_pose(cid) |
| 2: zeroed pose | CONFIRMED | eval/run_eval.py:150 | pose = controls.zeroed_pose(load_pose(cid)) |
| 2: translate per pose | CONFIRMED | eval/run_eval.py:156 | hypothesis = translate_fn(pose) |
| 2: batch size | CONFIRMED | eval/run_eval.py:295 | dl = DataLoader(ds, batch_size=1, collate_fn=ds.collate_fn) |
| 2: progress cache may reuse prior results; complete run independence UNKNOWN | INFERRED | eval/run_eval.py:143 | cached = progress.get(control, cid) if progress is not None else None |
| 3: corpus resample | CONFIRMED | eval/bootstrap.py:30 | return rng.integers(0, n, size=n) |
| 3: signer resample | CONFIRMED | eval/bootstrap.py:36 | return np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups.values()]) |
| 3: old index draw | CONFIRMED | eval/bootstrap.py:84 | idx = resample_indices(rng, n, strata) |
| 3: fast index draw; identical indices INFERRED given equal inputs and seed | INFERRED | eval/fast_bootstrap.py:58 | idx = bootstrap.resample_indices(rng, self.n, strata) |
| 3: p value | CONFIRMED | eval/bootstrap.py:97 | "p_value": float(np.mean(deltas <= 0)), |
| 3: fast p value | CONFIRMED | eval/fast_bootstrap.py:65 | 'p_value': float(np.mean(np.asarray(deltas) <= 0)), 'n_clips': self.n, |
| 3: strict seed and resamples | CONFIRMED | eval/strict_report.py:262 | if cfg.get('seed') != 42 or cfg.get('n_resamples') != 1000: |
| 3: fixture signer count; six clips INFERRED | INFERRED | tests/test_strict_fast_bootstrap.py:19 | signers = ['A', 'A', 'A', 'B', 'B', 'B'] |
| 3: tolerance | CONFIRMED | tests/test_strict_fast_bootstrap.py:35 | assert actual_pair[name] == pytest.approx(value, abs=1e-10) |
| 3: p comparison | CONFIRMED | tests/test_strict_fast_bootstrap.py:36 | assert actual_pair['p_value'] == expected_pair['p_value'] |
| 4: mean delta inclusive threshold | CONFIRMED | eval/gate_g1.py:39 | if paired[name]["mean_delta"] < limits[f"{name}_mean_delta_min"]: |
| 4: p threshold exclusive | CONFIRMED | eval/gate_g1.py:41 | if paired[name]["p_value"] >= limits["p_value_max_exclusive"]: |
| 4: corpus comparison | CONFIRMED | eval/strict_report.py:243 | full_verdict = verdict(summary['comparisons']['adapter_real-minus-zero_shot_real']['metrics'], limits) |
| 4: signer-balanced comparison | CONFIRMED | eval/strict_report.py:244 | balanced_verdict = verdict(balanced['comparisons']['real'], limits) |
| 5: report hash | CONFIRMED | eval/strict_report.py:307 | 'hashes': hashes, 'config': cfg, 'git_hash': git_hash(), 'seed': 42, 'thresholds': limits} |
| 5: supplied hash | CONFIRMED | core/provenance.py:8 | supplied = supplied or os.environ.get("EDUSIGN_GIT_HASH") |
| 5: HEAD | CONFIRMED | core/provenance.py:14 | head = (directory / 'HEAD').read_text().strip() |
| 5: branch ref | CONFIRMED | core/provenance.py:19 | head = ref.read_text().strip() |
| 5: strict-report dirty flag | NOT FOUND | eval/strict_report.py; core/provenance.py | NOT FOUND |
| 6: training manifest | CONFIRMED | experiments/leakage_audit.yaml:1 | train_manifest: manifests/train.csv |
| 6: evaluation manifest; other comparisons NOT FOUND in config | CONFIRMED | experiments/leakage_audit.yaml:3 | - manifests/val300.csv |
| 6: evaluation manifest; other comparisons NOT FOUND in config | CONFIRMED | experiments/leakage_audit.yaml:4 | - manifests/eval300.csv |
| 6: evaluation manifest; other comparisons NOT FOUND in config | CONFIRMED | experiments/leakage_audit.yaml:5 | - manifests/eval300b.csv |
| 6: evaluation manifest; other comparisons NOT FOUND in config | CONFIRMED | experiments/leakage_audit.yaml:6 | - manifests/eval_article_heldout.csv |
| 6: evaluation manifest; other comparisons NOT FOUND in config | CONFIRMED | experiments/leakage_audit.yaml:7 | - manifests/strict_fresh.csv |
| 7: status totals | CONFIRMED | git status --short | 17 modified; 47 untracked |

## Standard checklist

| Phase and item | Status | file:line | quote |
|---|---|---|---|
| P0 environment and cap | CODE+TESTS | eval/subsample.py:24 | DEFAULT_MAX_FRAMES = 256  # utils.py:523 (--max_length default) |
| P0 cap test | CODE+TESTS | tests/test_subsample.py:21 | def test_at_or_under_cap_unchanged(): |
| P1 baseline: real result contents UNKNOWN | PARTIAL | eval/metrics.py:55 | METRICS = {"bleu": corpus_bleu, "chrf": chrf, "rouge_l": rouge_l} |
| P2 adapters and training | CODE+TESTS | core/adapters.py:33 | def configure_adapters(model, stage=1): |
| P2 adapter test | CODE+TESTS | tests/test_phase2.py:64 | def test_adapter_off_equals_base(base, batch): |
| P3 pipeline: budget documentation NOT FOUND | PARTIAL | notebooks/kaggle_run.py:25 | count = cfg.get("extraction_gpus", 1) |
| P4 G1 recorded decision | EVIDENCED | docs/decision_log.md:16 | \| G1 on eval300 (1k stage-1 LoRA vs zero-shot, 300 clips): FAIL. BLEU delta mean +1.97, CI 1.28 to 2.74, against the +2.0 bar; chrF delta +4.47 (CI 3.65 to 5.38); ROUGE-L delta +7.07; thresholds unchanged. \| lowering the threshold, rerunning until it passes. \| none stated \| 2026-12-09 \| |
| P5 scaling; full fine-tune and real results UNKNOWN | PARTIAL | eval/scaling_plot.py:11 | def read_table(path): |
| P6 C1 hooks | CODE+TESTS | core/embed.py:25 | def embed(pose_array): |
| P6 hook test | CODE+TESTS | tests/test_embed.py:71 | def test_shape_dtype_unit_norm_and_exact_determinism(loaded): |
| P7 C1 and G2 | NOT FOUND | core/c1_match.py; eval/gate_g2.py | NOT FOUND |
| P8 C4; eval confidence output UNKNOWN | PARTIAL | eval/c4_eval.py:28 | def risk_coverage(confidences, scores, cutoff): |
| P9 latency and ablations | PARTIAL | eval/latency.py; eval/ablation_table.py | NOT FOUND |
| P10 G3, aggregation, release | NOT FOUND | eval/gate_g3.py; eval/aggregate_seeds.py; scripts/freeze_release.py | NOT FOUND |
| P11 paper tooling; final results UNKNOWN | PARTIAL | scripts/make_paper_assets.py:71 | def build(config): |

## Gate thresholds and settings

| Question | Status | file:line | quote |
|---|---|---|---|
| G1 strict settings | CONFIRMED | experiments/gate_g1_week6_strict.yaml:41 | min_bleu_delta: 2.0 |
| G1 strict settings | CONFIRMED | experiments/gate_g1_week6_strict.yaml:42 | min_chrf_delta: 3.0 |
| G1 strict settings | CONFIRMED | experiments/gate_g1_week6_strict.yaml:43 | alpha: 0.05 |
| Fixed beam | CONFIRMED | eval/run_eval.py:50 | NUM_BEAMS = 4          # run_batch_unisign.py:59 |
| Fixed token limit | CONFIRMED | eval/run_eval.py:51 | MAX_NEW_TOKENS = 100   # run_batch_unisign.py:59 |
| Allowed evaluation dtype includes bf16 | CONFIRMED | eval/run_eval.py:49 | DTYPES = ("bf16", "fp32") |
| Mismatch against fp32 expectation | CONFIRMED | experiments/baseline_first100_real_bf16.local.yaml:7 | dtype: bf16 |
| Mismatch against fp32 expectation | CONFIRMED | experiments/baseline_first100_zeroed_bf16.local.yaml:7 | dtype: bf16 |
| Mismatch against fp32 expectation | CONFIRMED | experiments/baseline_first100_shuffled_bf16.local.yaml:7 | dtype: bf16 |
| G2/G3 thresholds | NOT FOUND | eval/gate_g2.py; eval/gate_g3.py | NOT FOUND |

## Stale text

| Question | Status | file:line | quote |
|---|---|---|---|
| supervisor | CONFIRMED | docs/decision_log.md:15 | \| OPEN: where permitted adapters/metrics persist across Kaggle sessions awaits team and supervisor answer. Fallback is re-extraction each session, with no pose/video Dataset uploads. \| An automatically uploaded cache Dataset. \| Phase 3 separates session-only cache/checkpoints from saved adapter/JSON output; no upload is implemented or authorized. Cross-session optimizer persistence remains UNKNOWN. \| 2026-12-05 \| |
| supervisor | CONFIRMED | docs/decision_log.md:20 | \| There is no supervisor. STEM-derived poses are local use only until P1 confirms the scope of the 5 Dec written approval; no poses go into Kaggle datasets or Colab until then. \| none stated \| none stated \| 2026-12-09 \| |
| 468 | CONFIRMED | docs/kaggle_setup.md:187 | 468 strict clips, while the current unchanged manifest contains 561. |
| supervisor | CONFIRMED | docs/kaggle_setup.md:317 | persistence remain team/supervisor decisions; fallback is re-extraction each session. |

## Filename-only manifest comparison
- eval_article_heldout.csv
- eval300b.csv
- strict_fresh.csv
- strict_signer_disjoint_PROVISIONAL.csv
- train_new2k.csv
- val300.csv

## Git status --short
~~~
 M .gitignore
 M AGENTS.md
 M docs/decision_log.md
 M docs/gate_g1_commands.md
 M docs/kaggle_setup.md
 M eval/bootstrap.py
 M eval/gate_g1.py
 M eval/reporting.py
 M eval/run_eval.py
 M experiments/gate_g1_eval300.yaml
 M notebooks/kaggle_run.py
 M scripts/kaggle_preflight.py
 M tests/data/test_overlay.py
 M tests/test_kaggle_preflight.py
 M tests/test_kaggle_rehearsal.py
 M tests/test_phase3b.py
 M train/train_lora.py
?? core/augmentation.py
?? core/provenance.py
?? docs/progress_audit.md
?? docs/results_summary_TEMPLATE.md
?? docs/week6_local_commands.md
?? docs/week6_strict.md
?? eval/fast_bootstrap.py
?? eval/frozen.py
?? eval/local_progress.py
?? eval/scaling_plot.py
?? eval/strict_report.py
?? eval/views.py
?? eval/week6_preflight.py
?? experiments/README_GENERATED.md
?? experiments/gate_g1_eval300b.yaml
?? experiments/gate_g1_week6_strict.yaml
?? experiments/kaggle_eval300b.yaml
?? experiments/kaggle_eval300b_zero_shot.yaml
?? experiments/kaggle_lora_s1_1k.yaml
?? experiments/kaggle_lora_s1_3k.yaml
?? experiments/kaggle_lora_s1_3k_noaug.yaml
?? experiments/kaggle_lora_s1_3k_warm.yaml
?? experiments/leakage_audit.yaml
?? experiments/local_week6_strict.yaml
?? experiments/local_week6_zero_shot.yaml
?? experiments/make_splits.yaml
?? manifests/eval300b.csv
?? manifests/eval_article_heldout.csv
?? manifests/strict_fresh.csv
?? manifests/train_new2k.csv
?? manifests/val300.csv
?? pytest.ini
?? scripts/check_results_summary.py
?? scripts/leakage_audit.py
?? scripts/make_experiments_readme.py
?? scripts/make_paper_assets.py
?? scripts/make_splits.py
?? tests/test_check_results_summary_new.py
?? tests/test_extraction_shards.py
?? tests/test_interpreter_info.py
?? tests/test_make_experiments_readme_new.py
?? tests/test_make_paper_assets_new.py
?? tests/test_scaling_plot_new.py
?? tests/test_strict_fast_bootstrap.py
?? tests/test_training_extensions.py
?? tests/test_week6_eval.py
?? tests/test_week6_preflight.py
~~~

## Git diff --stat
~~~
 .gitignore                       |   58 +--
 AGENTS.md                        |    2 +-
 docs/decision_log.md             |   35 +-
 docs/gate_g1_commands.md         |    6 +-
 docs/kaggle_setup.md             |  149 +++++-
 eval/bootstrap.py                |   20 +-
 eval/gate_g1.py                  |   21 +-
 eval/reporting.py                |   37 +-
 eval/run_eval.py                 | 1014 +++++++++++++++++++++-----------------
 experiments/gate_g1_eval300.yaml |    3 +-
 notebooks/kaggle_run.py          |  135 ++++-
 scripts/kaggle_preflight.py      |   40 ++
 tests/data/test_overlay.py       |  223 ++++-----
 tests/test_kaggle_preflight.py   |    2 +-
 tests/test_kaggle_rehearsal.py   |   21 +-
 tests/test_phase3b.py            |    2 +-
 train/train_lora.py              |   33 +-
 17 files changed, 1138 insertions(+), 663 deletions(-)
~~~

## Uncommitted work grouped by folder
### .gitignore
-  M .gitignore
### AGENTS.md
-  M AGENTS.md
### core
- ?? core/augmentation.py
- ?? core/provenance.py
### docs
-  M docs/decision_log.md
-  M docs/gate_g1_commands.md
-  M docs/kaggle_setup.md
- ?? docs/progress_audit.md
- ?? docs/results_summary_TEMPLATE.md
- ?? docs/week6_local_commands.md
- ?? docs/week6_strict.md
### eval
-  M eval/bootstrap.py
-  M eval/gate_g1.py
-  M eval/reporting.py
-  M eval/run_eval.py
- ?? eval/fast_bootstrap.py
- ?? eval/frozen.py
- ?? eval/local_progress.py
- ?? eval/scaling_plot.py
- ?? eval/strict_report.py
- ?? eval/views.py
- ?? eval/week6_preflight.py
### experiments
-  M experiments/gate_g1_eval300.yaml
- ?? experiments/README_GENERATED.md
- ?? experiments/gate_g1_eval300b.yaml
- ?? experiments/gate_g1_week6_strict.yaml
- ?? experiments/kaggle_eval300b.yaml
- ?? experiments/kaggle_eval300b_zero_shot.yaml
- ?? experiments/kaggle_lora_s1_1k.yaml
- ?? experiments/kaggle_lora_s1_3k.yaml
- ?? experiments/kaggle_lora_s1_3k_noaug.yaml
- ?? experiments/kaggle_lora_s1_3k_warm.yaml
- ?? experiments/leakage_audit.yaml
- ?? experiments/local_week6_strict.yaml
- ?? experiments/local_week6_zero_shot.yaml
- ?? experiments/make_splits.yaml
### manifests
- ?? manifests/eval300b.csv
- ?? manifests/eval_article_heldout.csv
- ?? manifests/strict_fresh.csv
- ?? manifests/train_new2k.csv
- ?? manifests/val300.csv
### notebooks
-  M notebooks/kaggle_run.py
### pytest.ini
- ?? pytest.ini
### scripts
-  M scripts/kaggle_preflight.py
- ?? scripts/check_results_summary.py
- ?? scripts/leakage_audit.py
- ?? scripts/make_experiments_readme.py
- ?? scripts/make_paper_assets.py
- ?? scripts/make_splits.py
### tests
-  M tests/data/test_overlay.py
-  M tests/test_kaggle_preflight.py
-  M tests/test_kaggle_rehearsal.py
-  M tests/test_phase3b.py
- ?? tests/test_check_results_summary_new.py
- ?? tests/test_extraction_shards.py
- ?? tests/test_interpreter_info.py
- ?? tests/test_make_experiments_readme_new.py
- ?? tests/test_make_paper_assets_new.py
- ?? tests/test_scaling_plot_new.py
- ?? tests/test_strict_fast_bootstrap.py
- ?? tests/test_training_extensions.py
- ?? tests/test_week6_eval.py
- ?? tests/test_week6_preflight.py
### train
-  M train/train_lora.py

## UNKNOWN
- Tracked-file safety: git ls-files prohibited; tracked extensions, sizes and tracked CSV headers not verified.
- Baseline and other result-file contents: protected report outputs not opened.
- Actual shuffled permutation and output independence: protected outputs not opened.
- Real strict-set leakage and signer overlap: manifest and external contents prohibited.
- G2 and G3 thresholds and results: corresponding gate files not found.
- Complete stale-text scan of protected report outputs.
- Model inference and live process behavior: not run or inspected.
