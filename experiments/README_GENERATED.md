# Experiments

| file | profile | mode | train manifest | eval manifest | adapter variable | extraction_gpus |
|---|---|---|---|---|---|---|
| baseline_first100_real_bf16.local.yaml | none | none | none | none | none | default 1 |
| baseline_first100_real_fp32.local.yaml | none | none | none | none | none | default 1 |
| baseline_first100_shuffled_bf16.local.yaml | none | none | none | none | none | default 1 |
| baseline_first100_shuffled_fp32.local.yaml | none | none | none | none | none | default 1 |
| baseline_first100_zeroed_bf16.local.yaml | none | none | none | none | none | default 1 |
| baseline_first100_zeroed_fp32.local.yaml | none | none | none | none | none | default 1 |
| gate_g1_eval300.yaml | none | none | none | none | none | default 1 |
| gate_g1_eval300b.yaml | none | none | none | none | none | default 1 |
| gate_g1_heldout_articles.yaml | none | none | none | none | none | default 1 |
| gate_g1_strict.yaml | none | none | none | none | none | default 1 |
| gate_g1_strict_PROVISIONAL.yaml | none | none | none | none | none | default 1 |
| gate_g1_week6_strict.yaml | none | none | none | none | none | default 1 |
| kaggle_eval300.yaml | kaggle_eval300 | eval | manifests/train.csv | manifests/eval300.csv | EDUSIGN_EVAL_ADAPTER | default 1 |
| kaggle_eval300_zero_shot.yaml | kaggle_eval300_zero_shot | eval | manifests/train.csv | manifests/eval300.csv | none | default 1 |
| kaggle_eval300b.yaml | kaggle_eval300b | eval | manifests/train.csv | manifests/eval300b.csv | EDUSIGN_EVAL_ADAPTER | default 1 |
| kaggle_eval300b_zero_shot.yaml | kaggle_eval300b_zero_shot | eval | manifests/train.csv | manifests/eval300b.csv | none | default 1 |
| kaggle_expected.yaml | none | none | none | none | none | default 1 |
| kaggle_lora_s1_1k.yaml | kaggle_lora_s1_1k | train | manifests/train_1k.csv | manifests/eval300.csv | none | 2 |
| kaggle_lora_s1_3k.yaml | kaggle_lora_s1_3k | train | manifests/train_3k.csv | manifests/eval300.csv | none | 2 |
| kaggle_lora_s1_3k_noaug.yaml | kaggle_lora_s1_3k_noaug | train | manifests/train_new2k.csv | manifests/eval300.csv | none | 2 |
| kaggle_lora_s1_3k_warm.yaml | kaggle_lora_s1_3k_warm | train | manifests/train_new2k.csv | manifests/eval300.csv | none | 2 |
| kaggle_smoke.yaml | kaggle_smoke | train | manifests/train_500.csv | manifests/eval300.csv | none | default 1 |
| kaggle_strict.yaml | kaggle_strict | eval | manifests/train.csv | manifests/strict.csv | EDUSIGN_EVAL_ADAPTER | default 1 |
| kaggle_strict_zero_shot.yaml | kaggle_strict_zero_shot | eval | manifests/train.csv | manifests/strict.csv | none | default 1 |
| leakage_audit.yaml | none | none | none | none | none | default 1 |
| local_week6_strict.yaml | none | none | none | none | none | default 1 |
| local_week6_zero_shot.yaml | none | none | none | none | none | default 1 |
| lora_eval300.yaml | none | none | none | none | none | default 1 |
| lora_s1_10k.yaml | none | none | none | none | none | default 1 |
| lora_s1_1k.yaml | none | none | none | none | none | default 1 |
| lora_s1_3k.yaml | none | none | none | none | none | default 1 |
| lora_s2_1k.yaml | none | none | none | none | none | default 1 |
| lora_s2_3k.yaml | none | none | none | none | none | default 1 |
| lora_smoke.yaml | none | none | none | none | none | default 1 |
| make_splits.yaml | none | none | none | none | none | default 1 |
| zero_shot_first100.yaml | none | none | none | none | none | default 1 |
| zero_shot_random300.yaml | none | none | none | none | none | default 1 |

## baseline_first100_real_bf16.local.yaml

not a kaggle_run.py config

## baseline_first100_real_fp32.local.yaml

not a kaggle_run.py config

## baseline_first100_shuffled_bf16.local.yaml

not a kaggle_run.py config

## baseline_first100_shuffled_fp32.local.yaml

not a kaggle_run.py config

## baseline_first100_zeroed_bf16.local.yaml

not a kaggle_run.py config

## baseline_first100_zeroed_fp32.local.yaml

not a kaggle_run.py config

## gate_g1_eval300.yaml

not a kaggle_run.py config

## gate_g1_eval300b.yaml

not a kaggle_run.py config

## gate_g1_heldout_articles.yaml

not a kaggle_run.py config

## gate_g1_strict.yaml

not a kaggle_run.py config

## gate_g1_strict_PROVISIONAL.yaml

not a kaggle_run.py config

## gate_g1_week6_strict.yaml

not a kaggle_run.py config

## kaggle_eval300.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300.yaml --finalize
```

## kaggle_eval300_zero_shot.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300_zero_shot.yaml --finalize
```

## kaggle_eval300b.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300b.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b.yaml --finalize
```

## kaggle_eval300b_zero_shot.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_eval300b_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b_zero_shot.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_eval300b_zero_shot.yaml --finalize
```

## kaggle_expected.yaml

not a kaggle_run.py config

## kaggle_lora_s1_1k.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_lora_s1_1k.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_1k.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_1k.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_1k.yaml --finalize
```

## kaggle_lora_s1_3k.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_lora_s1_3k.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k.yaml --finalize
```

## kaggle_lora_s1_3k_noaug.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_lora_s1_3k_noaug.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_noaug.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_noaug.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_noaug.yaml --finalize
```

## kaggle_lora_s1_3k_warm.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_lora_s1_3k_warm.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_warm.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_warm.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_lora_s1_3k_warm.yaml --finalize
```

## kaggle_smoke.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_smoke.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_smoke.yaml --finalize
```

## kaggle_strict.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_strict.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict.yaml --finalize
```

## kaggle_strict_zero_shot.yaml

```bash
"$EDUSIGN_TRAIN_VENV/bin/python" -B scripts/kaggle_preflight.py experiments/kaggle_strict_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict_zero_shot.yaml --dry-run
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict_zero_shot.yaml
"$EDUSIGN_TRAIN_VENV/bin/python" -B notebooks/kaggle_run.py experiments/kaggle_strict_zero_shot.yaml --finalize
```

## leakage_audit.yaml

not a kaggle_run.py config

## local_week6_strict.yaml

not a kaggle_run.py config

## local_week6_zero_shot.yaml

not a kaggle_run.py config

## lora_eval300.yaml

not a kaggle_run.py config

## lora_s1_10k.yaml

not a kaggle_run.py config

## lora_s1_1k.yaml

not a kaggle_run.py config

## lora_s1_3k.yaml

not a kaggle_run.py config

## lora_s2_1k.yaml

not a kaggle_run.py config

## lora_s2_3k.yaml

not a kaggle_run.py config

## lora_smoke.yaml

not a kaggle_run.py config

## make_splits.yaml

not a kaggle_run.py config

## zero_shot_first100.yaml

not a kaggle_run.py config

## zero_shot_random300.yaml

not a kaggle_run.py config
