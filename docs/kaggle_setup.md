# Kaggle setup — Phase 3b (2026-12-06)

No real model loading, inference, extraction, training or downloads were run locally.
Operator-verified Kaggle facts below are treated as supplied; local filesystem and
CPU/mock checks are distinguished from real Kaggle verification.

## Verified input layout

The operator supplied these paths. They appear only in YAML or documented env
defaults, never in Python implementation code:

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

Optional/unverified training versions excluded from the pin check: torchvision,
sentencepiece, timm, einops, pandas, rouge, safetensors, packaging, setuptools,
wheel, tqdm, Pillow, decord, deepspeed and remaining transitive dependencies. Some are needed by
Uni-Sign imports. Their compatibility is UNKNOWN until checked in the actual
training venv; no versions are guessed. The training venv does not install cv2,
rtmlib or onnxruntime, so real imports fail normally. The guard only refuses to
start in a process that already imported them; it permits availability probes
such as torch._dynamo's importlib.util.find_spec calls. Restart in a fresh
training process if a notebook kernel has already imported extraction libraries.

For an already prepared operator training venv, use it directly. If creating one,
set `EDUSIGN_PY311` to the actual Python 3.11 executable and
`EDUSIGN_TRAIN_VENV` to its desired directory. Interpreter mount paths and an
approved CUDA wheel index, if needed, are UNKNOWN here. The verified venv flags
permit inheriting the existing operator CUDA/optional stack without guessing
versions:

```bash
"$EDUSIGN_PY311" -m venv --system-site-packages "$EDUSIGN_TRAIN_VENV"
"$EDUSIGN_TRAIN_VENV/bin/python" -m pip install -r requirements-kaggle.txt
```

Inputs: actual Python 3.11/base environment, both requirements files, and package
availability. If CUDA wheels are not already available, use only an
operator-verified index, with pip's verified flag (URL deliberately not guessed):

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -m pip install --extra-index-url "$EDUSIGN_VERIFIED_TORCH_INDEX" -r requirements-kaggle.txt
```

These are later setup commands, not commands run locally. Inherited package
visibility does not authorize importing extraction libraries in training.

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

One batch child invokes the actual P1 `data/extract_rtmw.py` CLI with inspected
`--manifest --clips --out --device cuda --det-model --pose-model`.
New optional `--timing-json` and `--time-budget-seconds` are implemented in that
script: ID/timing/provider attestation plus a cooperative stop between clips.
P1 `build_extractor` already warms the sessions and calls `assert_on_cuda`
**before the first clip**. Both active detector and pose provider lists must
start with CUDAExecutionProvider. CPU fallback exits nonzero, before extracting
any clip; parent code rejects absent/CPU attestations and partial completion.
RTMW is initialized once per batch, not once per clip.

## Session paths, references, and variables

Choose actual values for:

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

From the writable repo copy, using the actual training interpreter:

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

## Measured extraction planning, not Kaggle-limit guesses

Operator T4 measurement: **about 8.39 seconds/clip**, one GPU, cap 256. Derived
nominal extraction-only estimates (not new local measurements):

| Work | Clips | Seconds | Minutes |
|---|---:|---:|---:|
| 500 train + 100 validation | 600 | 5034 | 83.90 |
| eval300 | 300 | 2517 | 41.95 |
| official strict | 468 | 3926.52 | 65.442 |

Add network fetching, Python/RTMW initialization, training/validation/bootstrap
and save/cleanup time; these overheads are UNKNOWN until measured. A one-hour
budget cannot cover smoke extraction alone at this rate. Kaggle's own session
limit is UNKNOWN. Do not use the mean clip time as a worst-case reserve bound.
Real timing JSON/budget generation remains measured-only; no fabricated GPU
timings or budget report were produced locally.

## Official strict set and retained legacy files

Verified `manifests/strict.csv`: **468 clips, P27=443, P1=25**, split label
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

### Pytest exit check (2026-12-06)

The full CPU/mock/no-artifact command above: **170 passed, 91 skipped**, zero
failures and zero collection errors, in 122.60 seconds. Skips preserve the local
no-model/no-artifact rule. Legacy real-artifact tests now include the official
strict split when checking the already committed ID-only flags; no manifests or
flag data were changed.

### Leakage exit check

**8 passed** in 5.06 seconds, including official strict clip/article/signer
disjointness against train, val, test and eval300.

### Dry-run exit check

Exit 0; `status: dry_run_complete`, `n_clips: 2`, `gpu_count: 0`,
`gpu_hours: null`, `peak_gpu_mem_mb: null`. Fetch/extraction/epoch events were
mocked. The real installed-version comparison reported only accelerate
1.15.0 versus required 1.16.0; a non-dry run would stop on this mismatch.
All other 11-pin stack entries match locally (Python 3.11.0); requirements retain
the operator-verified Kaggle versions. No packages were installed or downloaded.

Kaggle CLI metadata JSON schemas/upload flags remain UNKNOWN and unverified;
existing text checklists are not CLI-ready. No Kaggle CLI upload commands are used.
