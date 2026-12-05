# Phase 2 Kaggle commands and inputs

Run from the repository root on Kaggle only. No real training, checkpoint loading
or model inference was run locally. Mounted input paths, GPU memory sufficiency,
real loss/chrF, and final evaluation results are **UNKNOWN**.

## Required inputs

For **each** training command below:

- The named YAML in `experiments/` and its `train_manifest`: `train_500.csv`,
  `train_1k.csv`, `train_3k.csv`, or full `train.csv`, all under `manifests/`.
- `manifests/train.csv` (full exclusion guard), `manifests/val.csv` (validation),
  `manifests/eval300.csv` (verified: 300 test clips, reserved for final evaluation).
- `EDUSIGN_UNISIGN_DIR`: the real Uni-Sign checkout with `run_batch_unisign.py`,
  `models.py`, `datasets.py`, `utils.py`, `config.py`, `stgcn_layers/`, and imported
  local modules, plus all local mT5 model/tokenizer assets selected by `config.mt5_path`.
- `EDUSIGN_CHECKPOINT`: the existing trusted OpenASL pose-only base checkpoint.
- `EDUSIGN_POSE_DIR`: existing RTMW `<clip_id>.pkl` files for every selected train
  and validation ID; original `(T,1,133,2)` keypoints and `(T,1,133)` scores.
- `EDUSIGN_REFERENCES`: existing licensed `clip_id,reference` or
  `video filename,sentence text` CSV covering those train/validation IDs.
- `EDUSIGN_TRAIN_OUT`: writable output root (not a base-weight input).
- For **stage 2 only**, `EDUSIGN_INIT_ADAPTER`: the corresponding stage-1
  `best_adapter.pt`, using the same base weights. No optimizer resume is implied.

Dedicated `manifests/train_10k.csv` is **UNKNOWN/missing** on this branch. The
10k config explicitly selects the first 10000 sorted IDs from real `train.csv`
in memory (`train_limit`); it does not invent or create a P1 subset manifest.
Validation uses a fixed seed-42 shuffle/subset of 100 validation clips. The
**whole** validation manifest is checked against full train and eval300 by both
clip and article before subsetting. Training manifests are checked against full
train. Signer exclusion is not claimed; these are article-held-out splits.

## Commands (do not execute locally)

First provide the input environment variables above with actual mount paths.

```bash
python -m pip install -r requirements-kaggle.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B train/train_lora.py experiments/lora_smoke.yaml
python -B train/train_lora.py experiments/lora_s1_1k.yaml
python -B train/train_lora.py experiments/lora_s1_3k.yaml
python -B train/train_lora.py experiments/lora_s1_10k.yaml
```

The package command additionally needs `requirements-kaggle.txt` and
`requirements-local.txt`; the full pinned Kaggle stack remains unverified.
Smoke uses 500 train clips, two epochs; the stage-1 profiles use their named
train sizes. Every YAML fixes fp32, label smoothing 0.1, seed 42, uniform frame
cap 256, beam 4 and max 100 new tokens. LoRA LR is 1e-4, projection LR 3e-4.

Stage-2 inputs/commands (matching stage-1 adapters are produced by the commands above):

```bash
export EDUSIGN_INIT_ADAPTER="$EDUSIGN_TRAIN_OUT/lora_s1_1k/best_adapter.pt"
python -B train/train_lora.py experiments/lora_s2_1k.yaml
export EDUSIGN_INIT_ADAPTER="$EDUSIGN_TRAIN_OUT/lora_s1_3k/best_adapter.pt"
python -B train/train_lora.py experiments/lora_s2_3k.yaml
```

Stage 1 trains only mT5 q/v LoRA (r16, alpha32, dropout0.05) and `pose_proj`.
Stage 2 also trains `fusion_gcn_modules[part].layer0_2`, the last temporal
`STGCN_block` per part. Shared left/right modules are counted/optimized once.
The spatial chains and earlier temporal blocks stay frozen in eval mode.

Each profile writes only adapter/training state and metric JSON:
`EDUSIGN_TRAIN_OUT/<profile>/best_adapter.pt`, `epoch_<zero-based epoch>.pt`,
`metrics.json`. No base weights, reference text, predictions or videos are saved.
Each epoch state contains optimizer/RNG/early-stopping/history and auxiliary
adapter weights, not a full model. Never add these artifacts to Git.

## Resume from an existing epoch state

Use **one** local YAML copy of the same profile, set `resume` to its actual
`epoch_<epoch>.pt` path, and optionally increase `epochs`. Keep every other
config field and all input data/base assets unchanged; `init_adapter` is superseded
by resume and can be unset. No example epoch file is asserted to exist. Set
`EDUSIGN_RESUME_CONFIG` to the path of that prepared YAML:

```bash
python -B train/train_lora.py "$EDUSIGN_RESUME_CONFIG"
```

Inputs: that single YAML; its existing epoch state; the **same** complete
input list as its profile above, including base checkpoint/checkout/mT5 assets.
Resume restores optimizer, model adapter, CPU/CUDA/numpy/Python RNG, best state
and early-stopping state. Epoch ordering is derived from seed+epoch.

## Final evaluation and gate (eval300 only)

Set `EDUSIGN_ADAPTER` to the chosen existing `best_adapter.pt` and
`EDUSIGN_LORA_EVAL_OUT` to a writable directory; other model/data variables above
must cover **all eval300 IDs**.

```bash
python -B eval/run_eval.py experiments/lora_eval300.yaml
python -B scripts/check_gate.py --metrics "$EDUSIGN_LORA_EVAL_OUT/summary.json" --manifest manifests/eval300.csv --train-manifest manifests/train.csv
```

Eval inputs: `experiments/lora_eval300.yaml`, `manifests/eval300.csv`,
`manifests/train.csv`, existing base checkpoint, adapter, Uni-Sign code/mT5 assets,
all eval300 pose files and their references. Output: summary JSON/Markdown only.
Gate inputs: that summary JSON plus the **same** eval300 and full-train manifests.
It rejects mismatched manifest identity and clip/article leakage before reading
metrics. The reconstructed historical first-100 is train-contaminated and must
never evaluate fine-tuned models. Historical scores are not acceptance targets.

For other existing prediction comparisons, Phase 1's `score` command now also
requires `--train-manifest manifests/train.csv`. Both gate modes now require
`--manifest` and `--train-manifest`; old unguarded calls deliberately fail.

## P3 Python use, later on Kaggle

```python
from core.infer import load_model, translate
model = load_model(adapter_path, config_path=config_path)
text, token_log_probs = translate(pose_array, beam=4)
```

These variables must be provided by the caller: existing adapter/config paths,
the config's real base/checkout/mT5 assets, and a finite raw-coordinate
`(frames,69,3)` pose array in the order documented in `docs/infer_api.md`.
No Python call above was executed against real weights locally.

## CPU exit checks

```bash
python -B -m pytest -p no:cacheprovider --cpu-synthetic-only --no-artifact-files -q
python -B -m pytest -p no:cacheprovider tests/data/test_leakage.py -q
python -B -m pytest -p no:cacheprovider tests/test_phase2.py::test_exact_trainable_parameters_printed -s -q
```

Inputs: repo source/tests and committed ID manifests, installed torch/PEFT/
Transformers plus Phase 1 CPU dependencies. Tiny mT5 is constructed from config;
pose chains in the unit fixture are explicitly reduced linear stand-ins using
the inspected real module paths. Adapter round trips use BytesIO, no checkpoint
files. No datasets, pretrained weights, model downloads or real training are used.
