# EduSign (Path B: Uni-Sign + RTMW), rules for Codex
- Backbone: Uni-Sign pose-only, OpenASL checkpoint: 4 part-wise ST-GCN encoders + mT5-base decoder. Input: RTMW 133 pts -> 69 kept pts (9 body, 42 hands, 18 face), (x, y, conf), <=256 frames.
- Generation settings are FIXED in every run: beam 4, max 100 new tokens. Never change them silently.
- Trainable weights stay fp32 (T4 has no native bf16; mT5 is unstable in fp16).
- LoRA: mT5 attention q,v, rank 16, alpha 32, dropout 0.05; pose projection trained; lr 1e-4 to 3e-4 (projection higher); label smoothing 0.1; early stop on val chrF.
- Every run takes ONE config file from experiments/ and logs git hash, config, seed.
- Eval always reports real vs zeroed vs shuffled pose, paired bootstrap (1000 resamples) CIs, per-signer and per-article breakdowns.
- Eval must be deterministic: fix the seed; do not let random.sample in Uni-Sign's loader make eval non-deterministic; frame cap 256 with deterministic subsampling at eval.
- NEVER commit videos, .pkl, checkpoints or sentence text. Never hard-code paths. Never invent library APIs: check the installed version.
- Splits are by article (strict set also by signer). Never evaluate on training data.
- Before declaring done: run pytest and the leakage test.

## HARD RULES (Phase 0 and subsequent work)
- Do not run state-changing Git commands: no commit, push, pull, checkout,
  branch, merge, rebase, stash, reset, add or tag. The user handles Git.
  Read-only status, log and diff are allowed.
- Inspect actual code, files and installed package versions. Never invent paths,
  APIs, checkpoint names or results. Report unverifiable information as UNKNOWN.
- Do not download datasets or videos. Do not commit or create videos, .pkl files,
  checkpoints, prediction CSVs or sentence text. Print smoke-test text to stdout only.
- Paths must come from config or CLI arguments; do not hard-code local paths.
- Backbone is Uni-Sign pose-only with the OpenASL checkpoint: four part-wise
  ST-GCN encoders plus mT5-base. RTMW 133 points become 69 kept points
  (9 body, 42 hands, 18 face), (x,y,confidence), shape (frames,69,3), at most 256 frames.
- Generation stays beam 4, max 100 new tokens. Trainable weights stay fp32;
  no fp16/bf16 training. Eval uses a fixed seed and deterministic uniform
  numpy linspace subsampling; no random.sample at eval.
- Read docs/unisign_map.md before touching model code. Keep changes minimal
  and explainable; add tests. Optional GPU/data dependencies must skip cleanly.
- Uni-Sign is CC-BY-NC-4.0; STEM data use is non-commercial.
- Run full pytest and the leakage test before finishing; report actual counts
  and smoke-test output or its exact blocker. Final report must be under 150 words,
  include installed versions and UNKNOWN/not-done items, and confirm no Git mutations.
- Use `pytest --no-artifact-files` for the full run under the no-create rule;
  it skips legacy tests that write synthetic media, pickles or sentence files.
- Local work is code plus CPU-only synthetic tests. Do not run model inference
  or dataset evaluations on this machine; provide exact Kaggle commands instead.
  Use `--cpu-synthetic-only --no-artifact-files` for local pytest runs.
- Tiny randomly initialized config-built CPU models are permitted for adapter/unit
  tests; no real checkpoint loads or real training locally. Real runs are Kaggle-only.
- Main/final evaluation is manifests/eval300.csv. The historical reconstructed
  first-100 is train-contaminated and cannot evaluate fine-tuned models. Guard eval,
  gates and validation against full-train clip_id/article_id overlap. Validation
  must also be article-disjoint from eval300. Old baseline scores are not targets.
- Phase 3b: training is Python 3.11 with operator-verified requirements-kaggle pins;
  extraction uses a separate configured env_pose Python 3.10 subprocess. Never
  import cv2, rtmlib or onnxruntime into training. Prepend env_pose nvidia/*/lib
  directories to the child LD_LIBRARY_PATH and require active CUDA providers first.
  The training venv does not install these packages; the guard only refuses a
  process that already imported them and allows importlib availability probes.
- Sentence text may exist only in configured session cache/git-ignored temporary
  storage, never saved output or Kaggle inputs/Datasets. Finalize removes references.
- Official P1 strict set is manifests/strict.csv: 561 clips (P27=443, P31=93, P1=25),
  signer/article/clip disjoint from train/val/test/eval300. Warn for P1's small group.
  Retain old PROVISIONAL files for operator cleanup; do not delete them automatically.
