# Phase 3 Kaggle setup (real execution not verified)

No local network downloads, real checkpoint loading, RTMW extraction, inference
or training were run for Phase 3. Tests use CPU mocks. Real Kaggle paths and
input availability are **UNKNOWN** until the operator supplies them in the YAML.

## Private inputs and prohibited uploads

Prepare private inputs through the Kaggle UI using only material you are allowed
to use: the repo zip **without data/artifacts**, existing base checkpoint, local
mT5 assets, Uni-Sign source, ID-only manifests, and local RTMW detector/pose ONNX
weights needed by P1. Preserve licenses: Uni-Sign CC-BY-NC-4.0 and STEM non-commercial.
Do not upload or put videos, pose arrays, `.pkl`, predictions or reference sentence
text into a Kaggle Dataset, repo zip, or saved notebook output. Private visibility
does not change this rule. Do not zip the working directory wholesale.

The cache is session-only, outside the selected saved-output directory and outside
all configured input paths. Before saving/exporting notebook outputs, remove it
with `--finalize`; export only the saved-output directory. Whether Kaggle's current
UI captures other working paths is **UNKNOWN** here: verify the output inventory
before saving. No automatic Dataset creation/upload/push exists in this code.

## Notebook and environment settings

Select a CUDA GPU in the notebook UI. Current accelerator choices, quota and time
limits are **UNKNOWN**; set `limit_seconds` and `reserve_seconds` from the actual
session policy. The sample's one-hour limit and two-minute reserve are explicit
operator policy examples, **not** claims about Kaggle limits. Fetching selected
STEM clip members needs Internet enabled; preattached model weights do not need
downloads. The runner never installs packages or downloads model weights.

The runner prints torch/Transformers/PEFT/numpy/sacrebleu versions and checks all
pins recursively from `requirements-kaggle.txt`. A mismatch stops before fetching
or model setup. The inspected local environment differs (e.g. torch 2.11.0+cu128
versus target 2.1.1+cu121); dry-run reports differences but continues with mocks.
Do not infer that this target stack is Kaggle-compatible: that remains **UNKNOWN**.
Prepare/resolve the environment before running; no guessed pip commands are supplied.
P1 extraction dependencies are specified separately in `env_pose/pyproject.toml`;
their compatibility in a combined Kaggle kernel is also **UNKNOWN**. Missing
remotezip/cv2/rtmlib/onnxruntime fails rather than choosing an invented fallback.

## One YAML and every required input

Use `experiments/kaggle_smoke.yaml` for train, or `experiments/kaggle_eval300.yaml`
for eval. Each contains the complete nested `run` configuration; no secondary run
YAML is generated. Resolve its environment-backed path fields or edit them to
actual paths in that same YAML:

- `working_root` (`EDUSIGN_SESSION_WORKING_ROOT`): designated temporary session
  working directory. `cache_root` is a strict child, never an input/Dataset path.
- `output_root` (`EDUSIGN_SAVED_OUTPUT`): separate adapter/JSON saving directory.
- `kaggle_input_root` (`EDUSIGN_KAGGLE_INPUT_ROOT`): actual read-only input root.
- `kaggle_inputs.unisign_dir` (`EDUSIGN_INPUT_UNISIGN`): actual checkout directory,
  including `run_batch_unisign.py`, `models.py`, `datasets.py`, `utils.py`,
  `config.py`, `stgcn_layers/`, other imported local modules and all local mT5 assets.
- `kaggle_inputs.checkpoint` (`EDUSIGN_INPUT_CHECKPOINT`): existing OpenASL pose-only
  checkpoint containing the base `model` state dictionary.
- `kaggle_inputs.det_model` and `.pose_model` (`EDUSIGN_INPUT_DET_MODEL`,
  `EDUSIGN_INPUT_POSE_MODEL`): existing local ONNX files, passed to the inspected
  `data.extract_rtmw.build_extractor`; neither is guessed/downloaded.
- `kaggle_inputs.references` (`EDUSIGN_INPUT_REFERENCES`): an **existing authorized**
  reference CSV; source availability is UNKNOWN (see below). No CSV is created.
- Eval additionally needs `run.adapter_path` (`EDUSIGN_EVAL_ADAPTER`): existing
  matching `best_adapter.pt`, either the actual same-session training output or
  an already authorized input. This is an explicit read path, not a new upload.
  Do not invent a Dataset input location for a nonexistent adapter.
- Repo metadata: smoke needs `manifests/train_500.csv`, `train.csv`, `val.csv`,
  `eval300.csv`; eval needs `manifests/eval300.csv` and `manifests/train.csv`.
  These are ID-only files; current eval300 is the main held-out set.
- `requirements-kaggle.txt` and its included `requirements-local.txt` are read,
  not installed. `data/fetch_clips.py`, `data/extract_rtmw.py`, `train/train_lora.py`,
  `eval/run_eval.py`, `core/` and `eval/` must be present from this repo.

Input paths can be relative to `kaggle_input_root` or absolute **within** it.
Nothing assumes a Kaggle mount slug. Model output and extraction paths are
overridden from the validated layout, never taken from an unsafe run field.
`clips_url: null` reuses the actual `data/fetch_clips.py.DEFAULT_URL`; an explicit
URL may be supplied in the YAML. Fetching reuses `RemoteZip`/`write_atomic` from
that script. Extraction reuses P1 `build_extractor`, `extract_clip` and CUDA check.

## Exact Python commands (later on Kaggle, repo root)

After providing the YAML fields/environment variables above:

```bash
python -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml
python -B notebooks/kaggle_run.py experiments/kaggle_eval300.yaml
```

Each command requires the complete input list above for its mode. Fetch/extraction
only cover the selected manifest IDs (smoke: 500 train + fixed validation subset;
eval: eval300). All pose/video paths stay in `cache_root`; saved output permits
only `best_adapter.pt` and JSON. Epoch/interrupted optimizer checkpoints stay in
the session cache, not the saving folder. Final evaluation remains beam 4,
100 new tokens, fp32, deterministic seed and frame cap 256.

The script also supports notebook-cell use without shell flags:

```python
from notebooks.kaggle_run import main
main([config_path])
```

`config_path` is the operator's actual YAML pathname. This call was not run for
real data locally. For CPU/mock verification only:

```bash
python -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --dry-run
```

Dry-run reads the YAML/version pins, then mocks manifests, fetch, extraction,
training/evaluation and outputs. Its two synthetic clips and completion cache
exist only in memory. It writes no media, poses, weights, predictions or sentence
text. GPU-hours and memory are null, not fabricated measurements. It prints
`dry_run_complete`; environment differences do not admit a real run.

Rerun the same real command in the same live session to reuse hash-verified cache
entries and auto-resume the newest complete epoch/interrupted `.pt` checkpoint.
`.part`/`.tmp` files are never reused. Interrupted train checkpoints include the
next safe accumulation boundary, optimizer/RNG state and phase. Validation restarts
from its fixed subset; no prediction text is persisted. Evaluation interrupted
before metrics must restart evaluation; only its extracted pose cache is reused.

The deadline is cooperative: checks occur between clips, gradient-accumulation
windows and validation batches. Reserve must exceed the longest uninterruptible
operation; that duration is UNKNOWN until measured. An ongoing network read or
GPU forward cannot be pre-empted by these checks. Every completed epoch and a
deadline-interrupted training state are saved atomically inside the session cache.

Before notebook saving/export, remove the temporary cache (this loses same-session
resume state and forces re-extraction next time):

```bash
python -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --finalize
```

Inputs: that same configured YAML. This command validates the layout and deletes
only `cache_root`, retaining saved adapter/JSON output. Use the corresponding eval
YAML if it selected another cache. Do not export the cache in place of finalizing.

## Reference ground truth — UNKNOWN source availability

`eval/run_eval.py:read_references` reads existing `clip_id,reference` or
`video filename,sentence text` CSV. Such licensed sentence data is not in the
tracked repo. The inspected options are: an already authorized mounted CSV; the
external file formerly configured by local baseline YAMLs; or the remote zip
member `ASL_STEM_Wiki/videos.csv` used by `data/fetch_references.py`.
That helper can select references through `open_videos_csv`/`select_references`,
but its CLI writes sentence CSVs and is **not** called by this runner. An in-memory
remote-reference integration is **not implemented**. No sentence source is invented
or newly uploaded. Without an authorized existing CSV, real train/eval is blocked.

## Timing and measured-only budget

The saved `timing.json` appends a `runs` list across same-output invocations. Each
run logs per-clip extraction seconds, complete/interrupted epoch seconds, tracked
flow wall time, allocated visible GPU count, torch peak memory and GPU-hours.
Tracked GPU-hours are wall seconds times visible allocated GPUs / 3600, not a
utilization estimate. ONNX Runtime memory is outside torch's allocator and remains
UNKNOWN. The first extraction sample includes RTMW model initialization/warm-up.
Cache hits are not extraction timing samples. Profile signatures prevent mixing
different run settings/clip selections in a later budget.

Supply a future `budget_plan` list in the YAML before collecting measurements.
Each entry needs `name`, `profile` (exact measured profile), `extraction_clips`
and `epochs` (operator-selected integer counts). No counts or timings are guessed
by the generator. It uses mean observed clip and complete-epoch seconds on the same
profile/hardware, discloses excluded overhead, and rejects dry-run data or missing
samples/plans. Actual measurement representativeness is not guaranteed.

```bash
python -B scripts/make_budget.py --timings "$EDUSIGN_SAVED_OUTPUT/timing.json" --out docs/budget.md
```

Inputs: actual real-run timing JSON(s), including an explicit future plan and the
needed extraction/epoch samples. No budget report was generated locally: real
measurements are missing, so values remain UNKNOWN rather than placeholders.

## Kaggle CLI and metadata templates — NOT VERIFIED

No local `kaggle` executable/package was found (`Get-Command` and Python package
discovery checked). Network access is forbidden for this task, so official CLI
help/schema could not be checked. **Kaggle CLI upload flags and kernel/dataset
metadata JSON schemas are UNKNOWN**; no guessed upload commands or JSON keys are
provided. Use the UI with private visibility until the CLI/schema is verified.

`notebooks/kernel-metadata.template.txt` and `dataset-metadata.template.txt` are
private-visibility **human checklists**, not CLI-ready JSON. Converting them into
verified `kernel-metadata.json`/`dataset-metadata.json` remains NOT DONE. Do not
submit them as API payloads.

## Stage 2 scope and persistence decision

`core/adapters.py:auxiliary_modules` iterates **all four** entries of
`model.fusion_gcn_modules`, unfreezing `layer0_2` for each. Left/right alias the same
module (`Uni_Sign`, `models.py:95–97`), so this yields **three unique** trained
last blocks, not only one part. The temporal-chain construction is in
`stgcn_layers/stgcn_block.py:STGCNChain/get_stgcn_chain` (inspected in Phase 2).

**Open item:** where saved adapters/metrics persist between Kaggle sessions awaits
the team and supervisor. No automatic Dataset upload is authorized or implemented.
Fallback: retain only permitted adapter/JSON outputs through the agreed mechanism,
discard the cache, and re-extract each session. Full optimizer resume is currently
same-session only; cross-session persistence and reference access remain UNKNOWN.
