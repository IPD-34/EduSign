# Week 6 local commands and verified mappings (2026-12-08)

The P1 package stays at its original git-ignored location; poses, references,
weights and prediction/progress outputs stay outside the repo. Nothing is copied.
24 checksum entries verify successfully; the package has 25 files including
SHA256SUMS. Poses and references each have 756 IDs matching the package exactly.
The strict/edge groups have 561/195 clips. Only CPU tests and read-only,
three-pose dry runs were executed, with no model or Git commands.

## Header mappings

| Source | Group keys | Clip count | Additional retained fields |
|---|---|---|---|
| strict_stats_by_signer.csv | signer_id | clips | articles, total_duration_s, mean_duration_s |
| strict_stats_by_article.csv | article_id | clips | signer_id, total_duration_s |
| strict_stats_by_signer_article.csv | signer_id, article_id | clips | none |

week6_pose_clips.csv contains only clip_id and group. Join by clip_id to
edge_week6_pose_flags.csv for article_id, signer_id, split; do not infer metadata
from filenames. Flag columns map directly, without renaming: long_clip, short,
no_person_frames, multi_person, hand_dropout, left_dominant, nonstandard_fps,
nonstandard_resolution. All are Boolean in the actual file. RTMW scores can
exceed 1, so the dry run checks finiteness and shapes without an invented
probability range. Original poses are never changed.

## Common PowerShell setup

These are input/config parameters, not paths embedded into Python. The proposed
week6_eval output directory does not exist yet; only real runs create it.
All three dry runs read/check exactly three pose inputs, run no model, compute no
fake predictions/metrics, and write no files or one-shot lock.

```powershell
Set-Location 'C:\Users\l\Desktop\EduSign'
$py = 'C:\Users\l\Desktop\personb\unisign_env\Scripts\python.exe'
$env:EDUSIGN_P1_MANIFESTS = 'C:\Users\l\Desktop\EduSign\external\p1_manifests'
$env:EDUSIGN_LOCAL_POSES = 'C:\Users\l\Desktop\poses_week6'
$env:EDUSIGN_LOCAL_REFERENCES = 'C:\Users\l\Desktop\EduSign_data\local\week6_references.csv'
$env:EDUSIGN_UNISIGN_DIR = 'C:\Users\l\Desktop\personb\Uni-Sign'
$env:EDUSIGN_CHECKPOINT = 'C:\Users\l\Desktop\personb\ckpt\openasl_pose_only_slt.pth'
$env:EDUSIGN_ADAPTER = 'C:\Users\l\Desktop\personb\adapters\best_adapter_1k.pt'
$env:EDUSIGN_ADAPTER_METRICS = 'C:\Users\l\Desktop\edusign-adapter-1k\EduSign_kaggle_lora_s1_1k_metrics.json'
$env:EDUSIGN_LOCAL_WORK = 'C:\Users\l\Desktop\EduSign_data\local\week6_eval'
$env:EDUSIGN_LOCAL_PREDICTIONS = Join-Path $env:EDUSIGN_LOCAL_WORK 'predictions'
$env:EDUSIGN_LOCAL_PROGRESS = Join-Path $env:EDUSIGN_LOCAL_WORK 'progress'
$env:EDUSIGN_STRICT_BASE_DIR = Join-Path $env:EDUSIGN_LOCAL_WORK 'zero_shot'
$env:EDUSIGN_STRICT_ADAPTER_DIR = Join-Path $env:EDUSIGN_LOCAL_WORK 'adapter_1k'
$env:EDUSIGN_STRICT_REPORT_DIR = Join-Path $env:EDUSIGN_LOCAL_WORK 'reports'
```

### Three-clip dry runs

```powershell
& $py -B eval/run_eval.py experiments/local_week6_zero_shot.yaml --dry-run
& $py -B eval/run_eval.py experiments/local_week6_strict.yaml --dry-run
& $py -B eval/strict_report.py --config experiments/gate_g1_week6_strict.yaml --dry-run
```

### Real runs, later, executed by the operator

Both inference commands run real, zeroed and shuffled controls, batch size 1,
fp32, beam 4, 100 new tokens. Each writes an independent persistent one-shot lock.
The report reads all six exported prediction CSVs; it runs no model.

```powershell
# Strict zero-shot: real / zeroed / shuffled
& $py -B eval/run_eval.py experiments/local_week6_zero_shot.yaml

# Strict 1k adapter: real / zeroed / shuffled
& $py -B eval/run_eval.py experiments/local_week6_strict.yaml

# Strict corpus and signer-balanced reports, including duplicate-excluded view
& $py -B eval/strict_report.py --config experiments/gate_g1_week6_strict.yaml
```

Add `--resume` only to an interrupted inference run. Completed runs refuse a
rerun unless `--force --reason '<operator reason>'` is supplied. Force never
bypasses the inventory or artifact checks, and its reason is appended to the
decision log. The lock records the adapter SHA256 and size, config hash, date,
hash-entry/pose/reference counts, base existence and whether the adapter is
actually applied. These checks finish before any lock is written or model is built.

The verified adapter is 10,279,259 bytes, SHA256
`420a6ce619f8480287a7417304d3176c052f5c67e972b730dd6610e46a37ed45`.
Zero-shot checks this artifact for the shared protocol but never applies it.
The base checkpoint exists; it was not deserialized for verification/dry runs.
G1 stays +2 BLEU / +3 chrF / p < 0.05, 1000 resamples, seed 42.

## Training provenance: exact training membership remains UNKNOWN

The metrics JSON has keys git_hash, config, seed, history, validation_ids,
trainable_parameters, versions and best_validation_chrf. Its config records
`/tmp/edusign/EduSign/manifests/train_1k.csv`. It records no training clip-ID set
or training-manifest digest. The only explicit ID list is 100 validation IDs;
their overlap with frozen train_1k is zero. The current repo train_1k and frozen
P1 train_1k each have 1000 IDs and overlap on all 1000. That candidate-file match
does not prove which bytes were present in Kaggle when training ran. Actual
adapter-training overlap and exact-set equality are UNKNOWN. The metrics path
is logged only as provenance, never used as weights or as an acceptance target.

## Runtime estimate (not measured on this GPU)

For planning, allow several hours, potentially an overnight window, for both
models plus CPU bootstrap reporting; a three-hour completion is not guaranteed.
The measurable workload is 561 clips x 3 controls x 2 models = 3,366 generation
calls, followed by 1000-resample corpus and signer-balanced bootstraps. A calibrated
estimate is `3366 * mean_seconds_per_generation / 3600 + reporting_hours`.
Neither timing term has been measured on this RTX 3050 6 GB, so a numerical ETA
and confirmed memory fit remain UNKNOWN. No benchmark/model run was performed.
