# Kaggle setup — Phase 3b (2026-12-06)

No real model loading, inference, extraction, training or downloads were run locally.
Operator-verified Kaggle facts below are treated as supplied; local filesystem and
CPU/mock checks are distinguished from real Kaggle verification.

## Verified input layout

These are the operator's current dataset names and mount layout; verify with
the preflight. They are not guaranteed names for a future upload:

| Input | Operator-verified location |
|---|---|
| Updated data-free repo | `/kaggle/input/datasets/manasi1s/edusign-kaggle/edusign_kaggle` |
| Uni-Sign | `/kaggle/input/datasets/manasi1s/edusign-unisign/edusign-unisign` |
| mT5 | `pretrained_weight/mt5-base` inside that Uni-Sign directory |
| OpenASL checkpoint | `/kaggle/input/datasets/manasi1s/edusign-ckpt/edusign-ckpt/openasl_pose_only_slt.pth` |
| ONNX directory | `/kaggle/input/datasets/hehehhehee/rtmw-lightweight/` |
| Detector filename | `yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx` |
| Pose filename | `rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx` |

Refresh the private repo input with this revision first. Existing uploaded revision
identity is UNKNOWN. Do not upload videos, poses, pickles, predictions, session cache
or sentence text. Private inputs contain code, ID manifests and authorized model
assets only. Preserve Uni-Sign CC-BY-NC-4.0 and STEM non-commercial restrictions.

Use a writable code copy to build env_pose; the input mount is read-only. Set
`EDUSIGN_WORK_REPO` to a writable session directory chosen by the operator:

```bash
export EDUSIGN_REPO_INPUT=/kaggle/input/datasets/manasi1s/edusign-kaggle/edusign_kaggle
python -c 'import os,shutil; shutil.copytree(os.environ["EDUSIGN_REPO_INPUT"], os.environ["EDUSIGN_WORK_REPO"], dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git",".venv*","__pycache__","*.mp4","*.pkl","*.pth","*.pt","*.onnx","*.npy","*.npz"))'
cd "$EDUSIGN_WORK_REPO"
```

Inputs: the updated data-free repo directory and the actual writable destination.
This copies code/ID manifests, not model weights or licensed media. The `data/`
directory contains P1 scripts and must remain in the copy.

## Two environments, never mixed

Training: Python 3.11, torch 2.11.0+cu128, transformers 4.40.0, tokenizers 0.19.1,
peft 0.10.0, numpy 1.26.4, sacrebleu 2.6.0, rouge-score 0.1.2, pyyaml 6.0.3,
pytest 8.2.2, accelerate 1.16.0, huggingface-hub 0.36.2. These are the
operator-verified pins in requirements-local.txt and requirements-kaggle.txt.
The runner checks Python 3.11 and every pinned package, reports differences,
and stops before real work. No automatic pip installs occur in the runner.

The local inspected environment has accelerate **1.15.0**, so a real local
admission would fail against **1.16.0**. Dry-run still uses CPU mocks.
Do not silently change the operator's verified pin to match local software.

Additional operator-verified packages are recorded separately in
`requirements-kaggle-extras.txt`: sentencepiece 0.2.3, einops (unpinned),
torchvision 0.26.0+cu128, pillow 13.0.0, pandas 2.1.4 and protobuf 4.25.3.
The runner's pin check continues to read only requirements-kaggle.txt and its
requirements-local.txt include; neither file was changed. The preflight checks
the expanded pinned set in experiments/kaggle_expected.yaml. Unpinned dependency
versions remain UNKNOWN, as enumerated there; no versions are invented.

Do not install cv2, rtmlib, onnxruntime, deepspeed, decord, timm, scipy,
matplotlib or scikit-learn in the training venv. The training venv does not install
the extraction packages, so real imports fail normally. The guard only refuses to
start in a process that already imported them; it permits availability probes
such as torch._dynamo's importlib.util.find_spec calls. Restart in a fresh
training process if a notebook kernel has already imported extraction libraries.

From the writable repo copy, build the training environment with uv. These
commands use the operator's verified package versions and cu128 index. uv flags
were checked with local --help; none of these installation commands were run locally.
The operator's training Python was 3.11.18; preflight fails if the selected
Python or installed package versions differ from the expected facts.

```bash
uv venv /kaggle/working/venv --python 3.11
export EDUSIGN_TRAIN_VENV=/kaggle/working/venv
uv pip install --python "$EDUSIGN_TRAIN_VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
uv pip install --python "$EDUSIGN_TRAIN_VENV/bin/python" 'transformers==4.40.0' 'tokenizers==0.19.1' 'peft==0.10.0' 'numpy==1.26.4' 'sacrebleu==2.6.0' 'rouge-score==0.1.2' 'pyyaml==6.0.3' 'pytest==8.2.2' 'accelerate==1.16.0' 'huggingface-hub==0.36.2' 'sentencepiece==0.2.3' einops 'pillow==13.0.0' 'pandas==2.1.4' 'protobuf==4.25.3'
uv pip install --python "$EDUSIGN_TRAIN_VENV/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cu128 'torchvision==0.26.0+cu128'
```

Do not bulk-install the extras file with dependency resolution for torchvision;
the verified torchvision operation is the separate --no-deps command above.
Never install unpinned pandas: the operator observed pandas 3.x/numpy 2.x break
the environment. Keep protobuf pinned at 4.25.3 for the tokenizer path.

Extraction: env_pose is Python 3.10, built with the existing P1 project:

```bash
uv sync --project env_pose
export EDUSIGN_POSE_PYTHON="$EDUSIGN_WORK_REPO/env_pose/.venv/bin/python"
```

Inputs: `env_pose/pyproject.toml`, its existing `uv.lock`, uv and a compatible
Python 3.10. Operator verified: onnxruntime-gpu 1.22.0, rtmlib 0.0.16,
remotezip 0.12.3, opencv-contrib-python 4.9.0.80, pandas 2.1.4 and numpy 1.26.4.
No extraction package is imported into training. uv sync installs packages only
when the operator runs it later; it was not run here.

The runner asks the configured extraction interpreter for `site.getsitepackages()`,
keeps paths belonging to that venv, discovers `nvidia/*/lib`, and prepends them
to the inherited LD_LIBRARY_PATH for child processes. It does not resolve the
venv interpreter symlink into the system Python and lose its venv root.
Missing library directories cause failure instead of a silent CPU run.

By default one batch child invokes the actual P1 `data/extract_rtmw.py` CLI with inspected
`--manifest --clips --out --device cuda --det-model --pose-model`.
New optional `--timing-json` and `--time-budget-seconds` are implemented in that
script: ID/timing/provider attestation plus a cooperative stop between clips.
P1 `build_extractor` already warms the sessions and calls `assert_on_cuda`
**before the first clip**. Both active detector and pose provider lists must
start with CUDAExecutionProvider. CPU fallback exits nonzero, before extracting
any clip; parent code rejects absent/CPU attestations and partial completion.
RTMW is initialized once per batch, not once per clip.

### Optional extraction GPU shards

No repository YAML was changed. In an operator-owned copy, set this optional
**top-level** field (example only):

```yaml
extraction_gpus: 2
```

It must be an integer >=1 (booleans/floats are rejected). Omitted or 1 retains
the original single extraction subprocess, arguments, inherited CUDA_VISIBLE_DEVICES
and CUDA guard: no --shard argument and no device-visibility override.

For N>1 the runner starts all N extractors before waiting. Process i receives
CUDA_VISIBLE_DEVICES=i and --shard i/N, retaining --device cuda (local visible
device 0), --manifest/--clips/--out/--det-model/--pose-model, its own
--timing-json and the remaining --time-budget-seconds. All inherit the existing
env_pose nvidia/*/lib LD_LIBRARY_PATH construction. No extraction library is
imported by the training process. One failed child terminates/waits for its
siblings; startup/validation errors also clean up live children.

The verified P1 partition is zero-based: parse_shard requires N>=1 and 0<=i<N;
shard_ids sorts clip IDs lexicographically and keeps sorted positions with
position modulo N equal to i (data/extract_rtmw.py:129-143). Thus partitions of
the runner's unique IDs are disjoint. Each shared-folder pose is written to
<clip_id>.pkl.tmp and atomically renamed to <clip_id>.pkl (lines 331-334).
That protects disjoint pose payloads, not the ancillary frame_counts.csv/stats
CSV appends: those use exclusive header creation plus append, without a shared
interprocess lock or the pose-file atomic rename. Runner completeness does not
depend on those sidecars. Each shard gets a separate timing/attestation file.

P1 resumes by skipping existing final .pkl names (lines 280-284), never by reusing
temporary files. The runner is stricter: before launch it deletes unreceipted or
hash-invalid final files. Completed children are validated with the unchanged
core.extraction_process.extract provider/ID/nonempty-file checks, using per-shard
expected-ID manifests and replayed completion metadata; this does not launch a
second extraction. Cache.finish creates hash receipts, and Cache.complete must
then succeed for every requested clip. Cooperative reserve stops retain verified
partial receipts and raise SessionStop, as before. A shard with no assigned IDs
still starts but P1 exits before model setup; it contributes zero clips and no
fabricated CUDA attestation.

cache_root/extraction.lock is acquired exclusively before extraction/cache
cleanup. An existing lock refuses the run and is left untouched. The owner removes
its lock after success, exceptions and cooperative stops. A forcibly killed parent
cannot run finally; a stale lock is not auto-cleared. Verify no extractor remains
before an operator removes a stale lock. No automatic unlock policy was added.

timing.json records an extraction_batch event: seconds is the whole batch's wall
time (including launch, wait and validation), extraction_gpus is N, and processes
contains each process index and its hash-verified cached n_clips. Parallel runs do
not emit the legacy per-clip extraction events or present an overlapped clip time
as single-process throughput. The single-process events remain unchanged.
The existing per-clip budget helper is not adapted for parallel batch events;
do not use it to extrapolate a parallel extraction budget. Parallel speed/GPU-hours
remain UNKNOWN until real measurements; do not divide the old 8.39-second sample
by N and present that as measured performance.

Preflight queries nvidia-smi --query-gpu=name --format=csv,noheader inside the
extraction interpreter, accounting for CUDA_VISIBLE_DEVICES (individual visible
IDs use the existing -i flag). It prints visible and requested counts and FAILs
when requested exceeds visible, or when the count is UNKNOWN. This count query
uses standard-library code, not blocked extraction imports in the parent process.
The operator reports two T4 GPUs; no real local GPU count/query was performed.

Extraction-shard CPU checks: **26 new tests passed** using real fake-child
processes and JSON metadata stand-ins (no pose files, models or GPU extraction).
The full restricted suite reported **368 passed, 91 skipped, 2 failed**, with zero
collection errors. Both failures are existing tests and were left unchanged:
tests/test_kaggle_preflight.py:73 supplies an extraction report without gpu_count,
so the new check correctly reports UNKNOWN/FAIL; tests/test_phase3b.py:205 expects
468 strict clips, while the current unchanged manifest contains 561.
Leakage: **8 passed**. Static import audit: **imports=424 failures=0**, exit 0.
No YAML, pins, extractor guards, existing tests or manifests were changed.

## Session paths, references, and variables

Set the operator's current session directories:

```bash
export EDUSIGN_SESSION_WORKING_ROOT=/tmp/edusign_session
export EDUSIGN_SAVED_OUTPUT=/kaggle/working/saved_output
export EDUSIGN_TRAIN_VENV=/kaggle/working/venv
export EDUSIGN_POSE_PYTHON="$EDUSIGN_WORK_REPO/env_pose/.venv/bin/python"
export EDUSIGN_SESSION_LIMIT_SECONDS EDUSIGN_SESSION_RESERVE_SECONDS
```

The actual limit/reserve values are UNKNOWN; set both before preflight. For an
adapter run set/export EDUSIGN_EVAL_ADAPTER to the actual existing adapter;
that file's path is UNKNOWN here. /kaggle/temp does not exist. A session reset
wipes venvs, /tmp and extraction/reference caches; rebuild and re-extract as needed.
The writable EDUSIGN_WORK_REPO location is operator supplied, not a guessed mount.

Variables required by the YAMLs:

- `EDUSIGN_SESSION_WORKING_ROOT`: temporary session working directory.
- `EDUSIGN_SAVED_OUTPUT`: a separate adapter/JSON saving directory.
- `EDUSIGN_POSE_PYTHON`: the extraction interpreter from above.
- `EDUSIGN_SESSION_LIMIT_SECONDS`: operator's actual wall-clock budget.
- `EDUSIGN_SESSION_RESERVE_SECONDS`: reserve covering the longest uninterruptible
  operation plus checkpoint save/cleanup. That worst-case duration is UNKNOWN.
- `EDUSIGN_EVAL_ADAPTER`: existing matching adapter path, **adapter variants only**.

All real commands must receive these variables or equivalent YAML edits. No
Kaggle session limit or writable mount path is assumed. All input model paths
are already fields in the supplied YAMLs.

`reference_temp_dir` is an explicit YAML folder strictly inside session cache.
`references_path: null` means fetch selected references there using P1's existing
`data/fetch_references.py` logic in the env_pose subprocess. If the operator
already has an authorized CSV in that temporary folder, set `references_path`
to it; it takes priority and must cover the selected IDs. No reference path is
accepted inside saved output or any Kaggle input, even as a read-only input.
Do not mount reference sentences as a Dataset.

The helper normally checks `git check-ignore`. The Kaggle copy has no .git, so
the smallest explicit exception is `--allow-session-temp`, which requires
`--session-temp-dir --saved-output-dir --input-root` and refuses overlapping
paths. Default local git-ignore behavior remains unchanged. The runner invokes
this confined mode; it never prints or logs child reference content. Only
counts/IDs are used for admission. The current source remains the selected
`ASL_STEM_Wiki/videos.csv` member inside the existing fetch code's remote zip.
Actual network availability/access on a future run is UNKNOWN.

Reference CSVs, including partial files, stay under cache and are deleted by
`--finalize`. Cache is also git-ignored by the `edusign-session-cache/` rule.
Hash receipts and final names are required before reusing video/pose files;
partial or unreceipted final files are not reused by P1's exists-only skip.
Saved output allows only `best_adapter.pt` and JSON. Epoch/optimizer state stays
in the cache. Never save/export/upload the cache as notebook output or a Dataset.

## Exact later commands and inputs

Order: **preflight, dry-run, real run, finalize**. Gate G1 must run after both
real evaluations and before finalization deletes references/predictions.
From the writable repo copy, using the actual training interpreter:

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_smoke.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --dry-run
```

Preflight takes one YAML. It verifies its environment variables, every configured
input, all four expected byte sizes, exact pinned training/extraction versions,
CUDA availability and active pose provider, offline tokenizer length (250100,
legacy=False), availability probes, and the real prepare validation with temporary
synthetic references that are deleted afterwards. It imports the runner's repo
modules and run_batch_unisign without constructing the translation model or loading
the translation checkpoint. Its extraction probe creates an ONNX pose session:
run this **only on Kaggle**, never locally under the CPU/mock restriction.
It reuses core.extraction_process.subprocess_environment for LD_LIBRARY_PATH.
It reports free bytes for working_root and /kaggle/working, plus limit/reserve.
Any FAIL exits nonzero; do not continue to the real run on a failed preflight.
No preflight on a real Kaggle environment was performed locally.

Replace the config argument in both commands for each intended profile. After
successful preflight and dry-run, the existing real commands are:

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict.yaml
```

Every command needs: its single YAML, requirements files, updated repo source,
Uni-Sign source/local mT5 assets, OpenASL base checkpoint, ONNX detector/pose
weights, env_pose interpreter/site-packages, temporary/saved directory settings,
and Internet for fetching selected clips/references. Extra per-command inputs:

| Config | ID inputs | Adapter |
|---|---|---|
| kaggle_eval300_zero_shot.yaml | eval300.csv and full train.csv | None, adapter_path null |
| kaggle_smoke.yaml | train_500.csv, train.csv, val.csv, eval300.csv | None (stage 1) |
| kaggle_eval300.yaml | eval300.csv and full train.csv | EDUSIGN_EVAL_ADAPTER |
| kaggle_strict_zero_shot.yaml | strict.csv and full train.csv | None, adapter_path null |
| kaggle_strict.yaml | strict.csv and full train.csv | EDUSIGN_EVAL_ADAPTER |

All manifest filenames above are under `manifests/`. Sources/shapes, fp32,
beam 4, max 100 tokens and deterministic cap 256 are unchanged. Base-only eval
was already supported by `eval/run_eval.py`'s conditional adapter load and is
now explicit in notebook configs/tests. No real baseline scores are reported.

Use distinct saved-output directories for different profiles, or explicitly
choose whether replacing the previous best adapter/summary is intended. The
session cache can be reused; checkpoint discovery is isolated by profile.
Rerun the same command in the same session for atomic epoch/interrupted resume.
Evaluation without persisted predictions must restart inference after a stop;
finished extraction cache remains reusable. Deadlines are cooperative, not GPU
pre-emption: a single long operation can consume the reserve.

Before saving notebook outputs, finalize each configured cache:

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --finalize
```

Input: the same configured YAML. It validates cache/reference bounds then removes
cache, including all reference text, media, poses and optimizer state; permitted
saved adapter/JSON output remains. Kaggle UI output selection and cross-session
persistence remain team/supervisor decisions; fallback is re-extraction each session.

## Session-only predictions and the exact eval300 G1 sequence

The active eval main/evaluate_manifest path previously wrote only summary metrics;
the legacy write_predictions helper defines `id,condition,hypothesis`. Gate G1's
read_real_predictions already accepts it. Optional **top-level** predictions_dir
defaults to null (no exports). When set, the notebook passes it into the eval
config; after scoring, files are `<run label>_real.csv`, `_zeroed.csv` and
`_shuffled.csv`, with those same three columns. No gate format change was needed.
Null behavior and existing decoding/settings remain unchanged.

predictions_dir must be strictly under working_root and disjoint from saved output,
the configured Kaggle input root and every individual kaggle_inputs path. Finalize
deletes the configured predictions directory, including when it is outside cache.
It never prints prediction/reference contents. Never save/upload this directory.

Operator inputs required below: an actual EDUSIGN_EVAL_ADAPTER; actual
EDUSIGN_BASE_OUTPUT and EDUSIGN_ADAPTER_OUTPUT directories (distinct saved metrics
locations); EDUSIGN_SESSION_PREDICTIONS strictly under the session working root,
outside both saved directories; EDUSIGN_G1_OUTPUT_DIR for metrics-only G1 reports;
and the previously listed session/environment/input settings. These additional
operator-selected paths are UNKNOWN until supplied. No path is guessed here.

This command creates two **new local config files** from the existing YAMLs;
it changes only the explicit output location and enables the new optional field.
Run from the writable repo copy. Export the named operator variables first.

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B - <<'PY'
import os
from pathlib import Path
import yaml
for name, output in [('kaggle_eval300_zero_shot', 'EDUSIGN_BASE_OUTPUT'), ('kaggle_eval300', 'EDUSIGN_ADAPTER_OUTPUT')]:
    source = Path('experiments') / (name + '.yaml')
    cfg = yaml.safe_load(source.read_text())
    cfg['predictions_dir'] = os.environ['EDUSIGN_SESSION_PREDICTIONS']
    cfg['output_root'] = os.environ[output]
    source.with_name(name + '.local.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300_zero_shot.local.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.local.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.local.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300.local.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.local.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.local.yaml
export EDUSIGN_G1_BASELINE_PREDICTIONS="$EDUSIGN_SESSION_PREDICTIONS/kaggle_eval300_zero_shot_real.csv"
# Fine-tuned predictions resolve from the eval summary: lora_eval300_real.csv.
export EDUSIGN_G1_BASELINE_METADATA="$EDUSIGN_BASE_OUTPUT/summary.json"
export EDUSIGN_G1_FINETUNED_METADATA="$EDUSIGN_ADAPTER_OUTPUT/summary.json"
export EDUSIGN_G1_CONTROLS_METRICS="$EDUSIGN_ADAPTER_OUTPUT/summary.json"
export EDUSIGN_REFERENCES="$EDUSIGN_SESSION_WORKING_ROOT/edusign-session-cache/references/references.csv"
"$EDUSIGN_TRAIN_VENV/bin/python" -B eval/gate_g1.py --config experiments/gate_g1_eval300.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.local.yaml --finalize
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.local.yaml --finalize
```

Stop after any failing preflight/run; the lines above are a sequence, not permission
to ignore failures. G1 input requirements additionally include
experiments/gate_g1_eval300.yaml, manifests/eval300.csv, manifests/train.csv,
both actual real-pose prediction CSVs, their corresponding summary metadata,
the adapter's all-control summary and the shared session references. The reference
path shown uses the unchanged cache/reference fields of these exact source YAMLs.
G1 uses existing thresholds and rejects mismatched decoding, metadata or IDs.
The commands/fields were inspected; real Kaggle execution and outcomes are UNKNOWN.

## Operator's supplied eval300 baseline (not a new local run)

300 clips, seed 42, 1000 resamples:

| Pose | BLEU | chrF | ROUGE-L |
|---|---:|---:|---:|
| real | 3.93 | 25.25 | 21.04 |
| zeroed | 0.00 | 10.45 | 0.03 |
| shuffled | 0.13 | 14.90 | 7.72 |

16 of 27 signers have fewer than 10 clips; per-signer rows are unreliable on
eval300. CIs and input artifact paths for the supplied numbers are UNKNOWN here.
These are reference observations, not new acceptance thresholds.

## Measured extraction planning, not Kaggle-limit guesses

Operator T4 measurement: **about 8.39 seconds/clip**, one GPU, cap 256. Derived
nominal extraction-only estimates (not new local measurements):

| Work | Clips | Seconds | Minutes |
|---|---:|---:|---:|
| 500 train + 100 validation | 600 | 5034 | 83.90 |
| eval300 | 300 | 2517 | 41.95 |
| official strict | 561 clips (P27=443, P31=93, P1=25) | 3926.52 | 65.442 |

Add network fetching, Python/RTMW initialization, training/validation/bootstrap
and save/cleanup time; these overheads are UNKNOWN until measured. A one-hour
budget cannot cover smoke extraction alone at this rate. Kaggle's own session
limit is UNKNOWN. Do not use the mean clip time as a worst-case reserve bound.
Real timing JSON/budget generation remains measured-only; no fabricated GPU
timings or budget report were produced locally.

## Official strict set and retained legacy files

Verified `manifests/strict.csv`: **561 clips (P27=443, P31=93, P1=25)**, split label
`strict`, no clip/article/signer overlap against train, val, test or eval300.
The reader now accepts this split only with a full-train guard, including signer
exclusion. Strict configs use `small_group_n: 30`; P1's 25-clip row is warned.

`experiments/gate_g1_strict.yaml` points to official strict.csv. The old
`gate_g1_strict_PROVISIONAL.yaml` filename is retained but redirected to the
official manifest; prefer the new filename. Nothing below was deleted:

- `manifests/strict_signer_disjoint_PROVISIONAL.csv`
- `docs/g1_strict_PROVISIONAL.json`
- `docs/g1_strict_PROVISIONAL.md`
- `experiments/gate_g1_strict_PROVISIONAL.yaml`

The old empty-set count reports are historical, not current official counts.
P1 owns the official split. No metrics were recomputed for it locally.

## Uni-Sign config import and absent data/out/demo

The inspected `models.py` imports `config.mt5_path`; `datasets.py` imports
`config.rgb_dirs/pose_dirs`. Thus config.py **is evaluated at module import**.
In the inspected copy it assigns strings/dictionaries, not opens data files.
Offline `S2T_Dataset.__init__` calls `utils.load_dataset_file`; our manifest
wrapper instead uses `S2T_Dataset_online`, whose constructor does not load label
files. The old `data/...` path strings were not removed or edited.
The actual online path needs local mT5 assets; it does not require data/out/demo
folders merely to import the modules. Byte identity with a future mounted
Uni-Sign revision remains UNKNOWN; this finding refers to the inspected source.

## Local checks only

```bash
python -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --dry-run
python -B -m pytest -p no:cacheprovider --cpu-synthetic-only --mock-session-only --no-artifact-files -q
python -B -m pytest -p no:cacheprovider tests/data/test_leakage.py -q
```

Dry-run is CPU/in-memory, uses mock time-budget policy rather than guessing the
unresolved real limit, and writes no media, poses, checkpoints or sentence text.
Subprocess tests execute a fake interpreter script that emits numeric/ID-only JSON,
not RTMW. CUDA/CPU provider branches, nonzero exits, partial output, LD path
construction, reference bounds/finalization and null adapters are tested with mocks.

### Earlier Phase 3b pytest exit check (historical, 2026-12-06)

The full CPU/mock/no-artifact command above: **170 passed, 91 skipped**, zero
failures and zero collection errors, in 122.60 seconds. Skips preserve the local
no-model/no-artifact rule. Legacy real-artifact tests now include the official
strict split when checking the already committed ID-only flags; no manifests or
flag data were changed.

### Earlier Phase 3b leakage exit check (historical)

**8 passed** in 5.06 seconds, including official strict clip/article/signer
disjointness against train, val, test and eval300.

### Earlier Phase 3b dry-run exit check (historical)

Exit 0; `status: dry_run_complete`, `n_clips: 2`, `gpu_count: 0`,
`gpu_hours: null`, `peak_gpu_mem_mb: null`. Fetch/extraction/epoch events were
mocked. The real installed-version comparison reported only accelerate
1.15.0 versus required 1.16.0; a non-dry run would stop on this mismatch.
All other 11-pin stack entries match locally (Python 3.11.0); requirements retain
the operator-verified Kaggle versions. No packages were installed or downloaded.

Kaggle CLI metadata JSON schemas/upload flags remain UNKNOWN and unverified;
existing text checklists are not CLI-ready. No Kaggle CLI upload commands are used.

## Rehearsal/import/preflight/upload additions

New rehearsal tests exercise real preparation and reference selection for all five
existing Kaggle YAMLs with the real ID manifests and synthetic session references.
There were no production ordering/missing-field failures; no Task 1 production
lines needed changing. The prediction-related notebook changes belong to Task 4.
The rehearsal's initial failed assertion expected three reference reads; the real
flow reads twice (post-fetch verification, then prepare coverage). That new test
assertion was corrected; production code was not changed for it.

Static import audit (never imports Uni-Sign):

```bash
python -B scripts/audit_imports.py --repo . --unisign-dir "$EDUSIGN_UNISIGN_DIR"
```

Input: the actual read-only checkout path. Locally the operator-specified checkout
was supplied explicitly as the CLI argument, never baked into implementation code.
The audit prints top-level/function scope, try/except handling, transitive local
reachability and module-to-distribution classification. Imported scripts/data code
is marked IN-PROCESS. run_batch_unisign's sys.modules stubs identify deepspeed and
decord as STUBBED; neither should be installed in the training venv. Unreachable
demo/offline imports are listed but do not fail training admission. This is static
analysis of import statements, not a guarantee about arbitrary dynamic imports.

Build the upload folder locally (no uploads or downloads):

```bash
python -B scripts/build_kaggle_folder.py --repo .
```

It replaces only the checked repo/kaggle_build path and creates
kaggle_build/edusign_kaggle. It applies the requested directory/file exclusions;
env_pose contains only pyproject.toml and uv.lock. It rejects forbidden extensions,
files over 5 MB, text-like CSV headers and missing required paths.

**Known build failure:** manifests/edge_text_flags.csv contains the boolean column
names long_sentence and short_sentence, which match the requested substring rule.
The builder correctly exits nonzero. That manifest was not edited, excluded, or
renamed, and the check was not relaxed. Do not upload this failed build as approved.
DECISION NEEDED before resolving the failure: exclude this ID/boolean CSV from the
upload, or retain it and leave the build rejected? Neither was chosen.

When the build folder exists, exclude the copied tests from repository collection:

```bash
python -B -m pytest -p no:cacheprovider --ignore=kaggle_build --cpu-synthetic-only --mock-session-only --no-artifact-files -q
python -B -m pytest -p no:cacheprovider tests/data/test_leakage.py -q
```

All installation/probe/real-run commands above are later Kaggle commands. Local
tests use fake files and mocked subprocess results; no real tokenizer, model,
ONNX session, checkpoint, training or network operation was run. The operator's
actual writable repo copy path, adapter path, extra saved/prediction/G1 directories,
session limit/reserve and future runtime results remain UNKNOWN. Unpinned
dependency versions and Kaggle CLI metadata/upload flags remain UNKNOWN.

### Current pytest exit check (rehearsal additions)

Full CPU/mock/no-artifact suite, with --ignore=kaggle_build: **220 passed,
91 skipped**, zero failures and zero collection errors, in 216.85 seconds.
The new focused suite passed 37 tests before the additional prediction-wiring
case; all 38 new cases are included in the full-suite count. No existing test
needed modification. git diff --check passed. The core requirements files,
train/train_lora.py, existing Kaggle YAMLs and eval/gate_g1.py were unchanged.

### Current leakage exit check

**8 passed**; the full suite also includes those eight tests. No real data,
inference, checkpoint loading, extraction, downloads or training were run.

## Actual static audit output

Command exit 0: `imports=408 failures=0`. No UNKNOWN or BLOCKED import occurs in
an IN-PROCESS file. The following are **all** UNKNOWN/BLOCKED records; every one
is NOT-REACHABLE from the training seeds/run_batch_unisign.py:

```text
C:\Users\l\Desktop\personb\Uni-Sign\demo\online_inference.py:11 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\online_inference.py:15 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\pose_extraction.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\pose_extraction.py:9 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\body_with_feet_demo.py:2 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\body_with_feet_demo.py:3 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\hand_demo.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\hand_demo.py:5 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\base.py:5 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\base.py:11 | check_mps_support | NOT-REACHABLE | onnxruntime | BLOCKED | onnxruntime | True | True
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\base.py:62 | __init__ | NOT-REACHABLE | onnxruntime | BLOCKED | onnxruntime | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\base.py:69 | __init__ | NOT-REACHABLE | openvino.runtime | UNKNOWN | openvino | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\object_detection\rtmdet.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\object_detection\yolox.py:4 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\pose_estimation\pre_processings.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\tools\pose_estimation\rtmo.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmlib\visualization\draw.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmo_demo.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\rtmo_demo.py:5 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\webui.py:1 | <module> | NOT-REACHABLE | gradio | UNKNOWN | gradio | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\webui.py:4 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\wholebody_demo.py:3 | <module> | NOT-REACHABLE | cv2 | BLOCKED | cv2 | False | False
C:\Users\l\Desktop\personb\Uni-Sign\demo\rtmlib-main\wholebody_demo.py:5 | <module> | NOT-REACHABLE | rtmlib | BLOCKED | rtmlib | False | False
C:\Users\l\Desktop\personb\Uni-Sign\fine_tuning.py:13 | <module> | NOT-REACHABLE | timm.optim | UNKNOWN | timm | False | False
C:\Users\l\Desktop\personb\Uni-Sign\fine_tuning.py:295 | evaluate | NOT-REACHABLE | bleurt | UNKNOWN | bleurt | False | False
C:\Users\l\Desktop\personb\Uni-Sign\SLRT_metrics.py:271 | translation_performance | NOT-REACHABLE | rouge | UNKNOWN | rouge | False | False
```

## Warm-start comparison and fresh ID splits

`experiments/make_splits.yaml` uses the existing ID-only train/val/test/strict
partitions as its source index. The original full STEM index is absent locally;
completeness against that original is UNKNOWN. A supplied full ID index can
instead be configured with `full_manifest`. Never supply a reference-text CSV.
The tool refuses overwrites. All outputs contain only
`clip_id,article_id,signer_id,split`. It preserves article separation as well as
the requested clip separation. Counts and overlap fractions print without text.
The strict output has 561 clips / three signers. The generated validation set
has 300 clips / 23 articles / 10 signers; eval300b has 300 clips / 23 articles /
27 signers. Seeded sampling is uniform over eligible clips after ID/article
guards. Validation candidates come from the existing val partition; eval300b
candidates come from test and exclude both original and new validation, plus
eval300. Test manifests can share test articles, while remaining clip-disjoint.
The article-held-out output has 6,467 clips, excluding training articles.

```bash
python -B scripts/make_splits.py --config experiments/make_splits.yaml
python -B scripts/leakage_audit.py --config experiments/leakage_audit.yaml
```

Inputs are the ID manifests listed in the split YAML. Outputs are val300,
eval300b, eval_article_heldout, strict_fresh and train_new2k in `manifests/`.
They have already been generated; rerunning the first command refuses existing
outputs. `train_new2k` is exactly train_3k minus train_1k, not train_2k (which
contains the original 1k). The audit exits nonzero on clip overlap; article and
signer overlap are also reported, with fractions of unique train/eval IDs.
The scripts log config and seed, and accept `git_hash` in YAML or
`EDUSIGN_GIT_HASH`; otherwise they read HEAD and its loose ref directly, without
invoking Git. Exported zips or unavailable revision metadata record UNKNOWN.
Training and eval use the same command-free revision reader; dirty state is
UNKNOWN (`null`), rather than running Git status.

For later Kaggle runs, set `EDUSIGN_1K_ADAPTER` to the actual saved 1k adapter
file. Both comparison profiles initialize from it and train on the same 2k new
clips; they differ in profile name and augmentation enablement only. Selection
uses chrF on all 300 validation clips, never either evaluation set. Initialization
loads adapter/projection weights only; AdamW and early stopping start fresh.
The current trainer uses constant configured learning rates, with no scheduler
state. An automatic resume supersedes initialization for an interrupted run.
All augmentation strengths are in `run.augment`; omission defaults to disabled.
`temporal_jitter` is a maximum integer frame displacement, `xy_jitter_std` is in
normalized RTMW coordinate units, and dropout/mirror fields are probabilities.
Augmentation applies only to training; the deterministic frame cap is reused.

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_warm.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_noaug.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B eval/gate_g1.py --config experiments/gate_g1_eval300b.yaml
```

Training also needs the configured base checkpoint, Uni-Sign checkout, extraction
models/interpreter, full-train/eval300 manifests and session policy from the
existing setup. Evaluation needs eval300b, full train, those same inputs, and
`EDUSIGN_EVAL_ADAPTER` for the selected fine-tuned model. Configure a session-only
`predictions_dir` in each eval YAML copy, as described above. Run baseline and
adapter evaluations into separate saved output directories. Set the G1 metadata
and controls variables to their matching summaries, references to the session
temporary source, and baseline predictions to the zero-shot label's real CSV.
The fine-tuned CSV path is resolved from its own summary label and session
directory; no profile-name filename is assumed. G1 retains 1000 seeded bootstrap
resamples, +2 BLEU / +3 chrF, p < 0.05, beam 4 / 100 new tokens.
