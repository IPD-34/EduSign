# P3 inference contract

Exact public Python signatures in `core/infer.py`:

```python
load_model(adapter_path=None, *, config_path=None)
translate(pose_array, beam=4, *, bias_terms=None, bias=None)
```

`core.embed` additionally exposes `embed(pose_array)` (no additional loading API).

`load_model` returns a `Translator` and sets the module's default translator.
`Translator.translate(pose_array, beam=4, *, bias_terms=None, bias=None)` has the same return contract as the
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

## Token-ID term bias

`core.decode.TermBiasProcessor(terms, bias, prompt_len)` has three required
arguments, with no defaults. `terms` must be a non-empty list of non-empty
lists of non-negative integer token IDs (booleans are rejected). `bias` must
be a finite float, and `prompt_len` a non-negative integer (not a boolean).
Invalid constructor inputs raise ValueError. No tokenization is performed.

`__call__(input_ids, scores)` accepts decoder token IDs `(beams, sequence_length)`
and floating scores `(beams, vocabulary_size)`. It returns a new scores tensor
with the same shape, dtype and device; the input is not modified. For each row,
ignore the first prompt_len tokens, then consider every proper term prefix,
including the empty prefix. If that prefix is a suffix of the generated tokens,
add bias to its next token. Each row/token pair receives at most one addition,
even for duplicate terms or overlapping prefixes. Token IDs must index the
model's vocabulary; the processor does not load a tokenizer or map text to IDs.

With `bias_terms=None` and `bias=None`, behavior is unchanged: the exact existing
runtime.generate call is used and no logits_processor argument is passed.
Providing exactly one argument raises ValueError. With both present, translate
constructs TermBiasProcessor with prompt_len=1, passes it to mt5_model.generate,
and retains beam 4, max 100 new tokens, do_sample=False and the existing token
log-probability extraction. Constructor errors propagate as ValueError.

## Pose embedding API

```python
from core.infer import load_model
from core.embed import embed
# load_model(adapter_path=None, config_path=...) initializes the shared default.
# vector = embed(pose_array)  # real calls are Kaggle-only
```

`embed(pose_array)` uses the exact same `core.infer._default` Translator created
by load_model. No model is loaded implicitly; missing initialization raises
RuntimeError. No additional embed alias or state was added to core.infer.
The finite, nonempty float-compatible input is `(frames,69,3)`, with the same
retained-point order and storage coordinates described above. It calls
core.infer.retained_to_raw and runtime.pose_sample, reusing the existing
eval/subsample.py rule; inputs longer than 256 frames are deterministically
capped first. Invalid shapes, empty/nonfinite input, or a remaining length over
256 after subsampling raise ValueError.

Only the four-part pose branch and pose_proj run, under torch.no_grad in eval
mode. The collator's attention_mask selects valid frames before the temporal
convolutions and pooling, so masked padding cannot affect boundary features.
The post-pose_proj tokens are mean-pooled over those valid frames, L2-normalized,
and returned as a NumPy float32 vector `(D,)`; D=768 in the inspected Uni-Sign
model. No text prefix, mT5 transformer, loss, generation, or tokenizer is called.
No valid frames, nonfinite pooled norm, or pooled norm below 1e-8 raise ValueError;
a zero vector is never returned silently. Repeated calls with the same pose,
model, weights and device are deterministic; CPU tiny-model tests require
bit-identical results and verify unit norm within 1e-5. Model state is left in
eval mode. As with translate, serialize access to the shared loader/model.

## Investigation: exact tensors, masks, generation and state

Source below is the read-only checkout located by docs/unisign_map.md:
`C:/Users/l/Desktop/personb/Uni-Sign`. No Uni-Sign file was modified or imported
for this investigation; model/tokenizer weights were not loaded.

1. **Four parts and fusion:** models.py:220-263 iterates body/left/right/face_all.
   Each temporal branch produces `gcn_feat` `(B,256,T,V_part)` at line 261;
   joint pooling at line 262 gives `pool_feat` `(B,T,256)` for each part.
   Line 266 concatenates to `(B,T,1024)` and adds part_para. Line **267** projects
   to `(B,T,768)`: these are the fused pose tokens supplied to the mT5 input side.
   The preprojection tensor is not a candidate for the mT5 input because its last
   dimension is 1024; the mT5 model has d_model=768 (local config.json:8).
2. **The runtime comment:** core/runtime.py:4 calls its result "encoder embeds";
   runtime.generate at lines 85-88 calls the full Uni_Sign forward and reads
   pre['inputs_embeds']. models.py:276-280 embeds a text prefix and prepends it
   to the pose tokens. The returned tensor at models.py:305 is therefore
   `(B,P+T,768)`, including prefix length P. It is an encoder **input**, not the
   mT5 encoder's final hidden state, and not the pose-only tensor at line 267.
   The full forward also invokes mT5 with labels and computes smoothed loss
   (models.py:291-307); embed does not use that full forward.
3. **Valid frames:** datasets.py:351 records video_length; lines 353-361 repeat
   the last frame to batch-pad. Lines 367-373 construct a `(B,T)` attention_mask
   with 1 for original frames and 0 for padding; line 376 retains src_length_batch.
   models.py:279-280 prepends the prefix mask. Temporal ST-GCN blocks use stride 1
   (stgcn_layers/stgcn_block.py:61,117-118); T is preserved. Online translation
   collates one sample (core/infer.py:41-42); there is normally no batch padding.
4. **Generation/start:** core/infer.py:44 retains runtime.generate for no bias;
   core/runtime.py:86-88 calls mt5_model.generate directly. That wrapper has no
   logits_processor parameter, and Uni_Sign.generate (models.py:313-321) does not
   forward one either. The explicit bias branch in core/infer.py:46-53 therefore
   calls the same underlying mT5 API with the same arguments plus the processor.
   Installed Transformers 4.40.0 generation/utils.py:1284-1288 accepts
   logits_processor. Its lines 540-546 create exactly one decoder-start token
   when no decoder_input_ids are supplied. Local mT5 config.json:9 and
   generation_config.json:3 both specify decoder_start_token_id=0. Initial beam
   input_ids are `(4,1)`, all zero, verified on a random tiny mT5; prompt_len=1
   excludes that start token. Encoder prefix tokens are not decoder input_ids.
5. **State:** core/infer.py:10 holds _default. Translator stores model/loader/device
   at line 29; load_model assigns the shared Translator at line 76, and module
   translate delegates at lines 80-87. runtime.generate receives model/src/tgt
   as arguments. embed reuses the shared Translator rather than a second model.

There are no unresolved candidate tensors or mask/start-token choices for the
inspected source. Real checkpoint embedding behavior, real biased translations,
GPU bitwise repeatability and compatibility with any different mounted Uni-Sign
revision remain UNKNOWN until verified on Kaggle. No real inference was run.

## C4 confidence gate

The new layer consumes numerical values and opaque IDs only; it does not read,
generate, log, print or write sentence contents. The gate's `text` argument is an
opaque identifier/payload returned unchanged. Callback matches are term IDs.

Exact signatures:

```python
# core/confidence.py
sentence_confidence(token_logprobs, variant)
# core/gate.py
gate(text, confidence, threshold, c1_match=None)
# eval/c4_eval.py
risk_coverage(confidences, scores, cutoff)
threshold_for_coverage(confidences, target_coverage)
trigger_rate(confidences, threshold)
```

`sentence_confidence` accepts a nonempty one-dimensional list/array of finite
natural-log probabilities, and returns a Python float:

- `mean_prob`: mean of exp(lp).
- `min_prob`: minimum of exp(lp).
- `mean_logprob`: mean of lp.

The variant is required and must match one of those names exactly. Empty,
non-one-dimensional or nonfinite inputs, values greater than 1e-9, and unknown
variants raise ValueError. The 1e-9 positive tolerance is not clipped or changed.
No EOS filtering or tokenization is performed; all supplied log probabilities
participate in the reduction.

`gate` returns exactly `action`, `text`, `confidence`, `term`. Rule order:

1. confidence >= threshold: `accept`, term None, do not call the matcher.
2. Otherwise, if c1_match is supplied, call it once with no arguments. A nonempty
   string result gives `c1_match` and that term ID.
3. Otherwise `clarify`, term None. In particular None/empty-string callback
   results fall through to clarify.

The original text/payload and confidence are returned unchanged. Nonfinite or
non-numeric confidence/threshold raises ValueError before matcher invocation.
No probability-range restriction is added: mean_logprob confidences may be negative.

`risk_coverage` returns `(coverage, risk)`, two Python lists, for all k=1..n.
Clips are sorted by descending confidence with ties preserving input order.
coverage[k-1]=k/n; risk[k-1]=1 minus the fraction of the first k scores >= cutoff.
AURC is the arithmetic mean of those n risk values, computed by the CLI.
Scores and cutoff must be finite and in 0..100. Empty/non-one-dimensional input,
mismatched lengths, or nonfinite numbers raise ValueError.

`threshold_for_coverage` returns the largest finite threshold meeting an explicitly
supplied target coverage, including all ties at that threshold. The target has
no default and must be finite and in (0,1]. A nonpositive target has no largest
finite threshold, and a target above one is unattainable; these raise ValueError.
Empty/nonfinite confidence input also raises ValueError. `trigger_rate` returns
the fraction with confidence strictly below the supplied finite threshold; it
rejects empty/nonfinite input. Neither helper chooses a target or policy.

The C4 CSV has exactly these four column names, with no extra/duplicate columns:

```text
clip_id,system,confidence,score
```

Header order is immaterial. clip_id contains IDs only; system is exactly `real`,
`zeroed` or `shuffled`. confidence is finite; score is a precomputed per-clip chrF
number in 0..100. No text, references or predictions are accepted. Malformed
rows, missing IDs, unknown systems, empty input or invalid numeric values raise
ValueError. The CLI requires real-system rows for its requested curve.

```bash
python -B eval/c4_eval.py --input "$C4_INPUT" --cutoff "$C4_CUTOFF" --out "$C4_OUTPUT"
python -B eval/c4_eval.py --input "$C4_INPUT" --cutoff "$C4_CUTOFF" --threshold "$C4_THRESHOLD" --out "$C4_OUTPUT"
```

All paths and numerical arguments above are operator supplied; no values or files
are assumed. The CLI writes JSON with numerical leaves only:
`real: {n_clips, coverage, risk, aurc}` and, only when --threshold is supplied,
`trigger_rate: {system: rate}` for every system present. It writes no IDs, sentence
contents or confidence/score arrays. It does not compute chrF from text.

Choosing the variant, threshold and cutoff is **NOT** done by this code and must
be done on a validation set by the operator. The threshold helper implements only
the mathematical query for an operator-provided target; the CLI never invokes it
or selects a threshold automatically. No calibration policy or defaults are added.

Read-only findings for the current upstream APIs:

- core/embed.py:21 returns post-pose_proj `(B,T,768)` tokens; lines 43-44 mean-pool
  tokens[0] over valid frames, with B=1 in this API. The P prefix tokens are
  excluded. This is Uni-Sign models.py:267, not runtime's `(B,P+T,768)` input.
- core/infer.py:54 excludes decoder-start from token IDs; lines 56-60 retain EOS
  and trim subsequent padding. core/runtime.py:89-90 (unbiased) and
  core/infer.py:51-52 (biased) use normalize_logits=True. Installed Transformers
  generation/utils.py:1020-1022 applies log_softmax, so these generated-token
  transition probabilities are natural logs, including generation processors.
- eval/run_eval.py:281-291 returns only a decoded string from its translate
  closure; line 146 appends strings and line 410 stores them by system/clip.
  eval/reporting.py:125 onward scores those strings. No per-clip token-logprob
  or sentence-confidence output is exposed by that runner. It was not changed.
  Availability of an actual numeric C4 input CSV is UNKNOWN; this module does
  not create one from real inference or existing sentence data.
