# Frozen strict and edge evaluation

No frozen files are edited or copied. The verified package is read in place at
`external/p1_manifests`; 24 SHA256 entries pass. See
[filled-in PowerShell commands and provenance audit](week6_local_commands.md).
All 756 pose and reference IDs match the package. No real model runs were performed.

The expected strict population is the `group == strict` selection of the week6
manifest, 561 clips across P1/P27/P31. Edge is `group == edge` (operator states
195 clips, now locally verified). `week6_pose_clips.csv` contains only clip_id
and group; article_id, signer_id and split are joined from the frozen
edge_week6_pose_flags.csv. Strict and edge groups are guarded separately,
preserving strict signer separation without imposing it on edge. The SHA256SUMS reader supports standard
SHA256 filename entries, checks every listed file, requires coverage of selected
inputs, and rejects traversal, missing files, duplicates and mismatches.

All poses, local references.csv, predictions, progress, and locks must be outside
the repository. An external folder cannot be tracked by this repository; a
git-ignored folder *inside* the repo is deliberately refused for these local
runs. Only metrics/counts reports may be written into the repository. The same
existing generation path uses batch size 1, fp32, beam 4 and 100 new tokens.
RTX 3050 6 GB feasibility and runtime are UNKNOWN; no GPU run was attempted.

## Config and commands

Set the environment variables referenced by `experiments/local_week6_strict.yaml`
and `experiments/local_week6_zero_shot.yaml` to actual external local paths.
They need a local Uni-Sign checkout, base checkpoint, and the audited 1k adapter
(both runs verify its bytes; zero-shot never applies it),
133-point normalized pose folder, local references.csv, output directories,
and external prediction/progress roots. The week6 manifest, duplicate list,
full-train manifest and SHA256SUMS are required read-only inputs.

```text
python -B eval/run_eval.py experiments/local_week6_zero_shot.yaml
python -B eval/run_eval.py experiments/local_week6_strict.yaml
python -B eval/run_eval.py experiments/local_week6_strict.yaml --resume
python -B eval/run_eval.py experiments/local_week6_strict.yaml --force --reason "operator-provided reason"
python -B eval/strict_report.py --config experiments/gate_g1_week6_strict.yaml
```

`--manifest`, `--pose_dir`, `--references`, `--exclude_clips` override the YAML
paths. Hyphenated aliases are supported. To evaluate edge, use a config copy
with group `edge` and distinct label/output/progress paths (no strict one-shot
lock is required). Hash verification still applies.

Per-clip progress is published atomically after each completed condition/clip.
Resume is bound to the config, reference/base/adapter/manifest and pose hashes.
It reuses the full-population shuffled mapping. Only an interrupted matching
one-shot lock can resume; a completed run requires force. Force discards progress
and appends the reason to the existing decision-log table. It never silently
reuses completed predictions as a new run. The lock records config/adapter hashes,
UTC date and completion state. Do not launch concurrent forced runs.

Both full and duplicate-excluded views are scored from exactly the same
predictions; no inference is repeated for exclusion. A CSV with clip_id, id or
video filename is accepted as the duplicate list. Excluding every clip fails.

## Inspected strict report schema

The report config maps roles signer, article and signer_article to the respective
strict_stats_by_*.csv files. All use count_column `clips`; group keys are
signer_id, article_id and (signer_id, article_id). Duration and article-count
columns are retained as numeric provenance. Every group count is checked against
selected strict IDs. Stats inputs must be covered by SHA256SUMS.
It does not copy sentence text or arbitrary columns into output. These tables
describe the full strict population; filtered per-signer/per-article scores also
appear within the duplicate-excluded metrics view.

All six prediction CSVs, both run summaries and both progress JSONs are required.
The report checks metadata decoding, seed, adapter/base identity, full-population
binding, controls and clip IDs. It computes BLEU/chrF/ROUGE-L CIs and paired
comparisons with existing metric/bootstrap functions, 1000 resamples, seed 42.
Full-population G1 uses the existing bootstrap mean delta, +2 BLEU / +3 chrF,
and p < 0.05 for both metrics. Signer-balanced estimates are equal means of the
per-signer corpus scores; bootstrap draws clips *within* signer, preserving each
signer's size. That view has its own verdict. Disagreement is reported without
choosing a verdict. Per-signer counts and adapter-minus-zero-shot deltas are shown
for all controls. Reports include whitespace word counts and mean-length ratio.

Flag names are configured from the inspected Boolean columns: long_clip, short,
no_person_frames, multi_person, hand_dropout, left_dominant, nonstandard_fps,
nonstandard_resolution. The report records coverage and missing clips.
Cap statistics use original n_frames from
progress when available. Already-capped 256-frame poses lacking original frame
counts yield null/UNKNOWN capped counts rather than invented values; the number
at the observed 256-frame limit is also reported. JSON and Markdown outputs
contain metrics, identifiers, counts and provenance, never reference/hypothesis
strings. Prediction and progress text stays in the configured external folder.
