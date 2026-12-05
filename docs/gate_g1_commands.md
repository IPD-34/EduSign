# Gate G1 — commands and current data eligibility

No real evaluation, model inference, extraction, training or network download was
run in this phase. The new code reads **existing** predictions/metrics only.

## Manifest facts verified from files

| Set | Clips | Signers | Signers also in full train | Train article overlap |
|---|---:|---:|---:|---:|
| `manifests/eval300.csv` | 300 | 27 | 27 | 0 |
| `manifests/test.csv` | 6506 | 32 | 32 | 0 |
| `manifests/train.csv` | 52860 | 35 | — | — |
| `manifests/strict.csv` | 468 | 2 | 0 | 0 |

The plan's 33-of-35 interpreter overlap does not match these manifests. The
actual full-test overlap is **32 of 32**, and eval300 is **27 of 27**. `test.csv`
is the existing held-out-article evaluation manifest (its articles are disjoint
from training); eval300 is a subset, so results on them are not independent.
`val.csv` is also article-held-out, but used for model selection, not proposed as
an independent final G1 test. The official strict set is now `strict.csv`:
P27 has 443 clips and P1 has 25. It has no clip, article or signer overlap with
train, val, test or eval300. Its split label is `strict`. Per-signer tables use
a small-group threshold of 30, so P1 receives a warning.

The historical provisional strict filter of full `test.csv` has **0 clips, 0 signers**.
`manifests/strict_signer_disjoint_PROVISIONAL.csv` therefore has only the four
column headers. Its counts-only JSON/Markdown at
`docs/g1_strict_PROVISIONAL.json`/`.md` says FAIL/UNUSABLE; no G1 scores were
computed for it. These old PROVISIONAL files are retained for operator cleanup.
Do not evaluate or claim G1
success on this empty set. A set below 30 clips is also marked unusable.

Reproduce **counts/ID filtering only**, with no prediction/model input:

```bash
python -B scripts/make_strict_provisional.py --source manifests/test.csv --train manifests/train.csv --out manifests/strict_signer_disjoint_PROVISIONAL.csv --report docs/g1_strict_PROVISIONAL.json
```

Inputs: those two existing ID manifests. Outputs: the PROVISIONAL ID-only CSV and
counts-only JSON/Markdown. Returns nonzero when unusable; this is expected now.
The script uses the existing clip/article guard before signer filtering and will
not overwrite the source/train manifests. The same four columns are preserved.

## G1 policy and admission checks

`eval/gate_g1.py` reuses `reporting.summarize`, `metrics`, and the existing seeded
1000-resample paired clip bootstrap. Improvements are fine-tuned minus zero-shot.
It reports both full-corpus point delta and bootstrap mean delta, with 95% paired
CI and one-sided p (fraction of resamples delta<=0, ties included).

PASS requires **bootstrap mean delta BLEU >=2**, **mean delta chrF >=3**, and
**p<0.05 for both**. The mean is explicitly the decision statistic. Defaults are
visible CLI/config options: `--min-bleu-delta`, `--min-chrf-delta`, `--alpha`.
CLI values override YAML. FAIL names every failed condition and exits nonzero.
Missing/mismatched inputs are errors, not fabricated FAIL metrics.

Both prediction sets must match exactly the same guarded manifest IDs; row order
may differ. Duplicate, extra or absent IDs fail. Existing combined
`id,condition,hypothesis` CSVs are filtered to `condition=real`. Single-system
`id,hypothesis` or `clip_id,hypothesis` CSVs rely on matching real-run metadata.
No prediction CSV or sentence text is written. Tests use CSV **StringIO streams**,
not on-disk prediction/sentence fixtures, to respect the no-create rule.

Both run metadata JSONs must come from the actual matching runs. Current eval
summaries record `provenance.num_beams=4`, `max_new_tokens=100`, config, seed and
manifest identity. The guard requires matching manifest, base checkpoint, eval
seed/frame cap, fp32, a real-pose system, and an adapter identity only for the
fine-tuned model. Missing decoding settings are UNKNOWN and cause failure.
Legacy flat decoding fields are recognized, but legacy JSON without a manifest
fingerprint is UNKNOWN/unbound and rejected. Metadata must not be made up.

The fine-tuned three-control summary is mandatory. The existing
`scripts/check_gate.py:load_controls` validates real/zeroed/shuffled CIs and the
manifest. G1 verifies its model/decoding identity matches fine-tuned metadata and
its real scores match the supplied fine-tuned predictions. Baseline scores must
also match baseline metadata. Controls are not regenerated: their zeroing and
seeded sorted-ID derangement definitions remain in `eval/controls.py`.

Current eval code writes summaries, **not prediction CSVs**. Availability of the
required existing CSVs and matching metadata is **UNKNOWN**. This phase does not
create them. An operator must provide actual matching artifacts; metadata paths
and score agreement do not cryptographically prove a CSV came from particular
weights. No unknown provenance is silently asserted to be verified.

## Exact later Kaggle commands and every input

From repo root, populate the config/environment fields with real existing paths;
no Kaggle mount is guessed. For each manifest separately provide:

- `EDUSIGN_G1_BASELINE_PREDICTIONS`: existing zero-shot real-pose CSV covering
  exactly the selected manifest.
- `EDUSIGN_G1_FINETUNED_PREDICTIONS`: existing fine-tuned real-pose CSV covering
  exactly the same manifest.
- `EDUSIGN_G1_BASELINE_METADATA`: its matching Phase 1 zero-shot summary JSON.
- `EDUSIGN_G1_FINETUNED_METADATA`: its matching fine-tuned summary JSON.
- `EDUSIGN_G1_CONTROLS_METRICS`: matching fine-tuned summary JSON containing all
  three controls. This can be the same file as fine-tuned metadata. Missing
  files or missing controls cause nonzero exit before report output.
- `EDUSIGN_REFERENCES`: the existing reference source accepted by
  `eval/run_eval.py:read_references`: `clip_id,reference` or
  `video filename,sentence text` CSV. Its availability/path remains UNKNOWN;
  it is read in memory, never created, copied or dumped into reports.
- `EDUSIGN_G1_OUTPUT_DIR`: writable metrics-report directory.

For eval300, inputs additionally include `experiments/gate_g1_eval300.yaml`,
`manifests/eval300.csv`, `manifests/train.csv`:

```bash
python -B eval/gate_g1.py --config experiments/gate_g1_eval300.yaml
```

For the held-out-article full test, change the six existing artifact/reference
inputs to **full-test** runs/scores covering all 6506 IDs. Inputs additionally
include `experiments/gate_g1_heldout_articles.yaml`, `manifests/test.csv`,
`manifests/train.csv`:

```bash
python -B eval/gate_g1.py --config experiments/gate_g1_heldout_articles.yaml
```

For the official strict set, supply matching prediction/metadata/control
artifacts covering all 468 IDs:

```bash
python -B eval/gate_g1.py --config experiments/gate_g1_strict.yaml
```

Inputs: that YAML, `manifests/strict.csv`, full train, and the seven supplied
paths above for **that strict set**. The config enables the extra signer-disjoint
guard. The retained `gate_g1_strict_PROVISIONAL.yaml` now also points to the
official manifest; prefer the unambiguous official config above.
Every report labels provisional sets PROVISIONAL, includes clip counts, signer
overlap counts and existing signer/article breakdown tables, plus fine-tuned
control CIs. There are no hypotheses, references or per-clip prediction dumps.
No actual G1 verdicts for eval300/full test were produced locally.

## Append an operator decision later

```bash
python -B scripts/log_decision.py --log docs/decision_log.md --decision "$EDUSIGN_DECISION" --alternatives "$EDUSIGN_ALTERNATIVES" --evidence "$EDUSIGN_EVIDENCE_SUMMARY" --date "$EDUSIGN_DECISION_DATE"
```

Inputs: existing `docs/decision_log.md` and the four literal operator strings;
date is ISO YYYY-MM-DD. The script appends one escaped table row and reads/writes
no other files. It never reads evidence filenames or metric JSONs. Pass a short
evidence summary, not dataset sentences/file contents; multiline/raw JSON is
rejected. No entry was appended to the real decision log by these tests.

## CPU exit checks

```bash
python -B -m pytest -p no:cacheprovider --cpu-synthetic-only --mock-session-only --no-artifact-files -q
python -B -m pytest -p no:cacheprovider tests/data/test_leakage.py -q
python -B -m pytest -p no:cacheprovider tests/test_gate_g1.py -s -q
```

Installed metrics APIs inspected: numpy 1.26.4, sacrebleu 2.6.0, rouge-score 0.1.2,
pytest 8.2.2. No installs or downloads were performed. Synthetic PASS uses computed
paired statistics; delta-specific FAILs override a policy threshold above the
measured synthetic mean, and the default-threshold p-value FAIL changes only one
of six clips to test weak evidence. No synthetic metrics are substituted for real
evaluation reports.
