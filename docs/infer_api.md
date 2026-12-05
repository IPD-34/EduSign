# P3 inference contract

Exact public Python signatures in `core/infer.py`:

```python
load_model(adapter_path=None, *, config_path=None)
translate(pose_array, beam=4)
```

`load_model` returns a `Translator` and sets the module's default translator.
`Translator.translate(pose_array, beam=4)` has the same return contract as the
module function. Supply `config_path` or the environment variable
`EDUSIGN_INFER_CONFIG`; no model paths are built in. The YAML needs `unisign_dir`,
`checkpoint`, `seed`, and optionally `device` (default `cuda`). Environment
variables in YAML path strings are expanded and unresolved variables fail.
The existing training YAMLs provide these fields. Real calls run later on Kaggle.

Base loading uses the inspected `run_batch_unisign.Uni_Sign` (`models.Uni_Sign`),
its local mT5 assets and strict `checkpoint['model']` loading, offline, fp32.
No adapter path means the unmodified base; otherwise load an EduSign adapter
artifact produced by `core.adapters.adapter_state` (`best_adapter.pt`). This
custom artifact is **not** a full base checkpoint or a PEFT Hub directory. It
contains PEFT q/v state plus `pose_proj` and, for stage 2, the last temporal
ST-GCN blocks including their BatchNorm buffers. The same OpenASL base is required.

`pose_array` is finite, nonempty `(frames,69,3)` float-compatible data in retained
RTMW storage coordinate space, channels `(x,y,confidence)`: P1's `extract_clip`
stores x/frame-width and y/frame-height. Do not apply Uni-Sign body/hand/face
normalization in advance; the real loader applies that once. Retained order is:

- Body: original indices `[0,3,4,5,6,7,8,9,10]` (9).
- Left hand: `91..111` (21); right hand: `112..132` (21).
- Face: `[23,25,27,29,31,33,35,37,39,83,84,85,86,87,88,89,90,53]` (18).

The wrapper reconstructs only those original 133-point slots, with unused points
zero, and calls the real `S2T_Dataset_online.load_pose` and `Base_Dataset.collate_fn`.
It reuses `eval.subsample.subsample_indices`/`subsample_pose` to cap at 256 before
the upstream loader; its `random.sample` branch is never reached.

The return is `(text: str, per_token_log_probs: list[float])`. Generation is
deterministic (`do_sample=False`), **beam 4**, **max 100 new tokens**. Other beam
values raise `ValueError`. Selected beam-token log probabilities come from
Transformers 4.40.0 `compute_transition_scores(..., normalize_logits=True)` using
the beam indices. They include EOS, exclude decoder-start and post-EOS padding,
and correspond to generated **token IDs**, not words or characters. Decoded text
omits special tokens. These are normalized generation transition scores after
any generation processors, without sequence length penalty; not calibrated confidence.

Calling module `translate` before `load_model` raises `RuntimeError`. Invalid
shape/nonfinite/empty poses fail. Missing config/model/adapter files fail; there
are no downloaded or fabricated fallbacks. Loading/generation can propagate
upstream runtime errors. The online loader holds mutable pose state: serialize
calls to an instance (no concurrent requests on the module default).

Local verification uses config-built tiny mT5 and explicit mocks only. Real
OpenASL adapter integration, inference quality, throughput and GPU memory are
**UNKNOWN** until Kaggle verification. Installed APIs inspected: PEFT 0.10.0,
Transformers 4.40.0, torch 2.11.0+cu128 (CPU tests).
