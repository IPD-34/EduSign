# demo scripts

Run the commands from the repository root (PowerShell). A command without arguments is for a script that takes none, or whose arguments are all optional.

## Setup and data

**`list_zip.py`**: Lists the remote ASL Citizen zip and downloads only its CSV files (needs internet). Writes `data\zip_names.txt` and `data\csv\`.

```powershell
.venv\Scripts\python.exe demo\list_zip.py
```

Takes no arguments.

**`build_gloss_list.py`**: Builds the gloss list from the train CSV. Writes `data\gloss_list.txt`.

```powershell
.venv\Scripts\python.exe demo\build_gloss_list.py
```

Takes no arguments.

**`download_test.py`**: Picks 300 test clips (seed 42) and downloads those videos (needs internet). Writes `data\videos_test\` and `data\test_sample.csv`.

```powershell
.venv\Scripts\python.exe demo\download_test.py
```

Takes no arguments.

**`extract_poses.py`**: Extracts MediaPipe Holistic landmarks for the sampled clips. Writes `data\poses\`, and `data\pose_stats.csv` when run without `--limit`.

```powershell
.venv\Scripts\python.exe demo\extract_poses.py --workers 6
```

Options: `--limit N`, `--workers N` (default 1).

**`pose_report.py`**: Prints checks on the extracted landmarks: shapes, NaN, missing hands.

```powershell
.venv\Scripts\python.exe demo\pose_report.py
```

Takes no arguments.

## Model

**`dataset_local.py`**: Local copy of the dataset loader and preprocessing. Run directly, it checks them against the original loader in `ST-GCN\`.

```powershell
.venv\Scripts\python.exe demo\dataset_local.py
```

Takes no arguments.

**`model_local.py`**: Builds the ST-GCN and loads the released weights on CPU. Run directly, it prints the loading checks.

```powershell
.venv\Scripts\python.exe demo\model_local.py
```

Takes no arguments.

## Evaluation

**`evaluate.py`**: Evaluates the model on the 300 test clips, with two controls. Writes `demo\results_eval300.txt`.

```powershell
.venv\Scripts\python.exe demo\evaluate.py
```

Takes no arguments.

**`gate_g3.py`**: Gate G3: runs 100 clips through the live capture path and compares top-1 with the batch run (6 worker processes). Writes `demo\results_gate_g3.txt`.

```powershell
.venv\Scripts\python.exe demo\gate_g3.py
```

Takes no arguments.

**`test_crop.py`**: Runs 20 clips padded to 16:9 through the live capture path (4 worker processes). Prints only.

```powershell
.venv\Scripts\python.exe demo\test_crop.py
```

Takes no arguments.

**`smoke_test.py`**: Offline checks with no window: replay logic, cold-start times, edge cases. Prints only.

```powershell
.venv\Scripts\python.exe demo\smoke_test.py
```

Takes no arguments.

**`calibrate.py`**: Fits temperature, minimum hand coverage and confidence threshold on the 300 test clips (in-sample). **Overwrites** `demo\calibration.json`.

```powershell
.venv\Scripts\python.exe demo\calibrate.py
```

Takes no arguments.

**`reliability_eval.py`**: Hand coverage, gap interpolation, temperature scaling, selective prediction, verified flag. **Overwrites** `demo\results_reliability.txt`, `demo\risk_coverage.png`, `demo\verified_dictionary.json`.

```powershell
.venv\Scripts\python.exe demo\reliability_eval.py
```

Takes no arguments. Long run.

## Live use

**`camera_probe.py`**: Probes cameras 0 to 2 (resolution, fps, brightness, detection rates). Keeps no image.

```powershell
.venv\Scripts\python.exe demo\camera_probe.py
```

Takes no arguments.

**`live.py`**: Webcam sign recognition. SPACE starts and stops a recording, q or Esc quits.

```powershell
.venv\Scripts\python.exe demo\live.py
```

Options: `--camera N` (default 0); `--signer NAME --target WORD` (together) append each attempt to `data\g4_log.csv`.

**`live_v2.py`**: Webcam recognition v2 with calibrated confidence from `demo\calibration.json`, if present.

```powershell
.venv\Scripts\python.exe demo\live_v2.py
```

Options: `--camera N`, `--signer NAME --target WORD`, `--skeleton-only`, `--quality-gate` (off by default), `--mirror` (off by default).

With `--mirror` the logits are the mean of those for the landmarks and for their mirror image (as in `mirror_tta.py`), and the calibration is `demo\calibration_mirror.json` (a copy of `data\calibration_val_mirror.json`, written by `mirror_calibrate.py`); if that file is missing the script stops, it never uses `calibration.json` instead. Without the flag nothing changes. Attempts logged with `--signer` and `--target` do not record which mode was used.

**`replay.py`**: Replays one clip of `data\demo_words.csv` with its landmarks and shows the model's answer. q or Esc closes, r replays.

```powershell
.venv\Scripts\python.exe demo\replay.py 3
```

`3` is the row number (required, from 1). Option: `--skeleton-only`.

**`make_demo_words.py`**: Lists the clips whose top-1 was correct, most confident first. Writes `data\demo_words.csv`.

```powershell
.venv\Scripts\python.exe demo\make_demo_words.py
```

Takes no arguments.

**`make_g4_candidates.py`**: Picks 40 short, well-tracked words. Writes `data\g4_candidates.csv`.

```powershell
.venv\Scripts\python.exe demo\make_g4_candidates.py
```

Takes no arguments.

**`g4_summary.py`**: Top-1 and top-5 counts, rates and Wilson intervals from the G4 log. Prints only.

```powershell
.venv\Scripts\python.exe demo\g4_summary.py
```

Optional argument: path to a log (default `data\g4_log.csv`).

## Round trips

**`round_trip.py`**: Runs the reference landmarks in `data\manasi_landmarks\` through the model. Writes `data\round_trip_results.csv`.

```powershell
.venv\Scripts\python.exe demo\round_trip.py
```

Takes no arguments.

**`round_trip_full.py`**: Full ranking behind the round trip, with self-checks. Writes `data\round_trip_full.csv`.

```powershell
.venv\Scripts\python.exe demo\round_trip_full.py
```

Takes no arguments.

**`round_trip_manasi.py`**: Round trip on the clips in `manasi_in\`. Writes `data\round_trip_manasi_results.csv` and `demo\verified_dictionary_manasi.json`.

```powershell
.venv\Scripts\python.exe demo\round_trip_manasi.py
```

Takes no arguments.

**`rank_candidates.py`**: Ranks the candidate clips in `candidates_in\`. Writes `data\candidates_ranked.csv`.

```powershell
.venv\Scripts\python.exe demo\rank_candidates.py
```

Takes no arguments.

## Enrolment pilot

**`enrol_features.py`**: Saves encoder features and logits of the 300 clips, with self-checks. Writes `data\features_eval300.npz`.

```powershell
.venv\Scripts\python.exe demo\enrol_features.py
```

Takes no arguments.

**`enrol_pilot.py`**: Per-signer correction of the features, encoder and FC layer frozen. Writes `demo\results_enrol_pilot_v1.txt`.

```powershell
.venv\Scripts\python.exe demo\enrol_pilot.py
```

Takes no arguments. Long run.

**`enrol_stats.py`**: Per-clip differences and bootstrap intervals for the pilot. Writes `demo\results_enrol_pilot_stats.txt` and `data\enrol_pilot_perclip.npz` (an existing one is not overwritten).

```powershell
.venv\Scripts\python.exe demo\enrol_stats.py
```

Takes no arguments. Long run; resumes if interrupted.

**`enrol_g1.py`**: G1 enrolment evaluation on the 5 test signers, with the method of `enrol_pilot.py` imported, not retyped: per-signer correction `f*s + b` of the 256-d feature with a learnable temperature, lambda chosen by leave-one-out. K in 5, 10, 20; 10 draws each; lambda grid 0.1, 1, 10, 100, 1000. A word is the pilot's `word_key`. Reports baseline, enrolled and the paired difference with 95% bootstrap intervals over clips, per signer and pooled, the accuracy on the enrolled words, the chosen lambdas and the G1 decision. Each (K, signer) unit is saved, so a stopped run resumes. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\enrol_g1.py
```

Options: `--part I/N` (run only every N-th unit, starting at I, then stop; for running several processes, then run without it to aggregate).

Inputs: the saved features of the 1,500 test-signer clips (`data\features_test_signers`, npz format) and the released weights.

Outputs: `demo\results_enrol_g1.txt`, the per-clip results (`data\enrol_g1_perclip`, npz format) and `data\enrol_g1_progress\`. These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `enrol_pilot.py`, `enrol_features_test_signers.py`, `reliability_eval.py`.

**`enrol_sweep.py`**: EXPLORATORY, POST-HOC fixed-lambda sweep of the enrolment method; the G1 verdict is not affected. Uses `enrol_pilot.py`'s `fit`, `apply` and `enrolment` as they are, with no leave-one-out lambda selection: every fixed lambda in 0.1, 1, 10, 100, 1000 for K in 10, 20, 40, 80, 10 draws each, on the 5 test signers. The word rule and the evaluation set are those of `enrol_g1.py`. Prints, per K and lambda, the per-signer and pooled top-1 and top-5 differences (enrolled minus baseline, percentage points) with 95% bootstrap intervals over clips, and two summary tables. There is no pass/fail decision. It takes about 45 minutes. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\enrol_sweep.py
```

Options: none.

Inputs: `data\features_test_signers` (npz format) and the released weights.

Output: `demo\results_enrol_sweep.txt`.

Imports from `demo\`: `enrol_pilot.py`, `reliability_eval.py`.

**`enrol_fixed_t.py`**: `enrol_pilot.fit` and `enrol_pilot.apply` copied unchanged except for one line of logic: the temperature is `T = exp(tau)`, with `tau` a free scalar starting at 0, instead of a free `T` that can become zero or negative (seen in 4 of the 1,000 fits of `enrol_sweep.py`). It is imported by `enrol_g1_fixed_t.py` and `enrol_sweep_fixed_t.py`, which call its `install()`; every fit then asserts that T is positive. Run on its own it prints the diff of the copy against the original source lines.

```powershell
.venv\Scripts\python.exe demo\enrol_fixed_t.py
```

Options: none.

Inputs: none. Outputs: none (prints only).

Imports from `demo\`: `enrol_pilot.py`.

**`enrol_g1_fixed_t.py`**: The G1 evaluation of `enrol_g1.py` rerun with the positive temperature of `enrol_fixed_t.py`, and nothing else changed (K 5, 10, 20; 10 draws; lambda grid and leave-one-out choice; word_key rule; same evaluation sets, bootstrap and G1 rule). The results file shows the original numbers (read from `results_enrol_g1.txt` and its saved units) beside the corrected ones, for every K, pooled and per signer, the lambda counts, the number of fits with T <= 0, a draw-by-draw comparison and both G1 decisions. Each (K, signer) unit is saved, so a stopped run resumes. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\enrol_g1_fixed_t.py
```

Options: `--part I/N` (run only every N-th unit, starting at I, then stop; run without it to aggregate). Needs the saved units of `enrol_g1.py` (`data\enrol_g1_progress\`).

Inputs: the saved features of the 1,500 test-signer clips (`data\features_test_signers`, npz format), the released weights, `demo\results_enrol_g1.txt`.

Outputs: `demo\results_enrol_g1_fixed_t.txt`, the per-clip results (`data\enrol_g1_fixed_t_perclip`, npz format) and `data\enrol_g1_fixed_t_progress\`. These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `enrol_g1.py`, `enrol_fixed_t.py`, `enrol_pilot.py`, `enrol_features_test_signers.py`, `reliability_eval.py`.

**`enrol_sweep_fixed_t.py`**: EXPLORATORY, POST-HOC rerun of `enrol_sweep.py` with the positive temperature of `enrol_fixed_t.py`; the G1 verdict is not affected. Every fit is also run with the original code on the same clips, so original and corrected results are compared fit by fit, and the recomputed original numbers are checked against `results_enrol_sweep.txt`. Each (K, signer) unit is saved, so a stopped run resumes. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\enrol_sweep_fixed_t.py
```

Options: `--part I/N` (run only every N-th unit, starting at I, then stop; run without it to aggregate).

Inputs: `data\features_test_signers` (npz format), the released weights, `demo\results_enrol_sweep.txt`.

Outputs: `demo\results_enrol_sweep_fixed_t.txt` and `data\enrol_sweep_fixed_t_progress\`. These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `enrol_sweep.py`, `enrol_fixed_t.py`, `enrol_pilot.py`, `reliability_eval.py`.

**`diag_p15.py`**: Diagnosis of one result of `results_enrol_sweep.txt`: signer P15, K=10, fixed lambda 100 and 1000. Prints, per draw, the top-1 difference, the enrolled words, the evaluation-set size and the norms of the fitted correction. Prints only.

```powershell
.venv\Scripts\python.exe demo\diag_p15.py
```

Options: none.

Inputs: `data\features_test_signers` (npz format) and the released weights. Outputs: none.

Imports from `demo\`: `enrol_sweep.py`, `enrol_pilot.py`, `reliability_eval.py`.

**`diag_negative_t.py`**: Confirms and scopes the negative fitted temperature behind the `diag_p15.py` result: prints the source of `enrol_pilot.fit` and `apply`, the accuracy of one fit with the fitted T, with its absolute value and with T = 1, and which of the 1,000 fits of `enrol_sweep.py` ended with T <= 0. It runs all 1,000 fits, about 15 minutes. Prints only.

```powershell
.venv\Scripts\python.exe demo\diag_negative_t.py
```

Options: none.

Inputs: `data\features_test_signers` (npz format) and the released weights. Outputs: none.

Imports from `demo\`: `enrol_sweep.py`, `enrol_pilot.py`, `reliability_eval.py`.

**`val_features.py`**: Computes the 256-d encoder features of the 1,000 validation-signer clips (the same code path as `val_logits.py`, plus the forward hook of `enrol_features_test_signers.py`; released weights, CPU, float64, batches of 50). Needed because the saved val file holds only logits. Checks that its logits equal the saved ones exactly and that top-1 is 660 of 1,000. Run it twice: the second run checks that the saved file has the same hash.

```powershell
.venv\Scripts\python.exe demo\val_features.py
```

Options: `--vocab PATH` (default: `vocab.json` in your Downloads folder; its SHA256 must be `e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db`).

Inputs: `data\val_calib\sample.csv`, the landmarks in `data\val_calib\poses\`, `data\features_val_calib` (npz format, for the comparison), `vocab.json`.

Output: `data\features_val_calib_feats` (npz format; keys `feats`, `clip_id`, `signer`). These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `dataset_local.py`, `live.py`, `reliability_eval.py`, `enrol_features_test_signers.py`, `val_logits.py`.

**`unlabeled_norm.py`**: EXPLORATORY, DEVELOPMENT SIGNERS ONLY; no decision. Label-free signer normalisation of the saved 256-d features, with the frozen FC. The reference mean and std come from the 1,000 val clips only. For each of the 5 test signers, N unlabeled clips (N 10, 20, 50, 100; 10 draws) give the signer's mean (variant A: shift to the reference mean) and, for N 50 and 100 only, std (variant B: shift and rescale); evaluation is on the signer's other clips. Reports baseline and adapted top-1 and top-5 and the paired difference with 95% bootstrap intervals over clips, per signer and pooled. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\unlabeled_norm.py
```

Options: none.

Inputs: `data\features_test_signers` and `data\features_val_calib_feats` (npz format), `data\features_val_calib` (npz format), the released weights.

Output: `demo\results_unlabeled_norm.txt`.

Imports from `demo\`: `enrol_g1.py`, `enrol_pilot.py`, `reliability_eval.py`.

**`handedness_diag.py`**: EXPLORATORY DIAGNOSTIC; no decision. For each of the 10 signers with at least 100 clips (5 val, 5 test), computes from the stored landmarks (raw, frames x 543 x 2) the path length of the left-labelled and the right-labelled hand (centroid of the 21 hand landmarks, shoulder-normalised, only frames where the hand is present) and classifies each clip as left-dominant, right-dominant (a path more than 1.25 times the other) or two-handed/ambiguous. Prints per signer the shares, the median left/right ratio, the share of frames with each hand detected, the baseline top-1 on the same clips, and two checks of what the left and right labels mean (printed with the source lines they come from). Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\handedness_diag.py
```

Options: none.

Inputs: the landmarks in `data\test_signers\poses\` and `data\val_calib\poses\`, `data\features_test_signers` and `data\features_val_calib` (npz format, for the baseline top-1), `data\test_signers_index.csv`, `demo\results_val_calibration.txt`.

Output: `demo\results_handedness_diag.txt`.

Imports from `demo\`: `dataset_local.py`, `reliability_eval.py`.

**`handedness_wrist.py`**: EXPLORATORY DIAGNOSTIC; no decision. `handedness_diag.py`'s measurement redone with the raw pose wrists (indices 15 and 16, over all frames where the wrist is present, shoulder-normalised) instead of the hand centroids, for the same 10 signers and with the same 1.25 rule. The mapping of the two wrists to the left and right labels is decided from the agreement of the hand centroids with the wrists and printed with its evidence. Prints per signer the shares, the median left/right ratio and the baseline top-1, and the Spearman correlation across the 10 signers between the share of left-dominant clips and the baseline top-1 (two-sided permutation p-value, 10,000 permutations, seed 42), for the wrist shares and for the earlier hand-centroid shares read from `results_handedness_diag.txt`. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\handedness_wrist.py
```

Options: none.

Inputs: the landmarks in `data\test_signers\poses\` and `data\val_calib\poses\`, `data\features_test_signers` and `data\features_val_calib` (npz format, for the baseline top-1), `data\test_signers_index.csv`, `demo\results_val_calibration.txt`, `demo\results_handedness_diag.txt`.

Output: `demo\results_handedness_wrist.txt`.

Imports from `demo\`: `handedness_diag.py`, `dataset_local.py`, `reliability_eval.py`.

**`mirror_tta.py`**: EXPLORATORY, DEVELOPMENT SIGNERS ONLY; no decision. Mirror test-time augmentation on the raw landmarks of the 10 signers with at least 100 clips (5 val, 5 test): x becomes 1 - x for every detected point, the pose pairs 2/5, 11/12, 13/14 and the two hand blocks are swapped, and the unchanged preprocess is applied. The raw x range goes outside 0 to 1 for points off the frame, which the results file states. Every clip is scored on the original and the mirrored landmarks with the released weights. Exactly three variants: V1 mirrored input only, V2 mean of both logits, V3 the version with the higher maximum softmax probability. Top-1 and top-5 differences from the baseline with 95% bootstrap intervals over clips, per signer, for two fixed groups and pooled, and how often V3 used the mirrored version. Each batch of 50 clips is saved, so a stopped run resumes; scoring takes about 35 minutes with 5 parts. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\mirror_tta.py
```

Options: `--part I/N` (score only every N-th of the 50 batches, starting at I, then stop; run without it to aggregate).

Inputs: the landmarks in `data\test_signers\poses\` and `data\val_calib\poses\`, `data\features_test_signers` and `data\features_val_calib` (npz format, clip order, labels and saved logits), the released weights, `data\test_signers_index.csv`, `demo\results_val_calibration.txt`.

Output: `demo\results_mirror_tta.txt` and `data\mirror_tta_progress\`. The progress folder stays local and is never committed, because it derives from participants' faces.

Imports from `demo\`: `dataset_local.py`, `live.py`, `reliability_eval.py`, `enrol_g1.py`, `handedness_diag.py`.

**`extract_sealed_signers.py`**: SEALED, EXTRACTION ONLY. Downloads and extracts landmarks for the 6 test signers not used elsewhere (P6, P9, P18, P22, P42, P47): 300 clips each, random with seed 42, no gloss twice per signer, none of the clips already extracted for the other sets. Same structure, storage (raw landmarks; the model input is only shape-checked, not saved) and self-checks as `extract_test_signers.py`, resumable per clip. The model is never loaded: no features, logits, accuracy or other model-dependent numbers are computed for these clips, and they stay that way until the sealed evaluation. Writes the index only if all self-checks pass.

```powershell
.venv\Scripts\python.exe demo\extract_sealed_signers.py
```

Options: `--vocab PATH` (path to `vocab.json`; the default is in the user's Downloads folder).

Inputs: `data\csv\test.csv`, `data\test_sample.csv`, `vocab.json`, the clip lists of the other extracted sets (for the overlap check).

Output: `data\sealed_signers_index.csv` (clip id, signer, gloss, class index) and `data\sealed_signers\` (videos and landmarks). These stay local and are never committed or shared, because the videos show participants' faces.

Imports from `demo\`: `download_test.py`, `extract_val_calib.py`, `dataset_local.py`.

**`mirror_confirm.py`**: PRE-REGISTERED CONFIRMATION, SEALED SIGNERS. Scores the 1,800 clips of the 6 sealed test signers on the original and the mirrored landmarks, using the functions of `mirror_tta.py`, and reports variant V2 only (mean of the two logits) against the baseline: top-1 and top-5 with 95% paired bootstrap intervals, per signer and pooled, and for the left-lean signers (wrist rule) against the others. The primary pass rule is a constant in the script, fixed before any sealed clip was scored: pooled top-1 gain of at least 2.0 points with the lower bound above 0. No clip or signer is excluded. It first checks `vocab.json`, the index and that the pipeline reproduces the saved results of 50 P15 clips. Each batch of 50 clips is saved, so a stopped run resumes. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\mirror_confirm.py
```

Options: `--vocab PATH` (path to `vocab.json`), `--part I/N` (score only every N-th of the 36 batches, starting at I, then stop; run without it to report).

Inputs: the landmarks in `data\sealed_signers\poses\`, `data\sealed_signers_index.csv`, `data\features_test_signers` and `data\test_signers\poses\` (for the reproduction check), `vocab.json`, the released weights.

Output: `demo\results_mirror_confirm.txt` and `data\mirror_confirm_progress\`. The progress folder stays local and is never committed, because it derives from participants' faces.

Imports from `demo\`: `mirror_tta.py`, `handedness_diag.py`, `handedness_wrist.py`, `dataset_local.py`, `extract_val_calib.py`, `reliability_eval.py`.

**`mirror_calibrate.py`**: calibration on the mirror-averaged (V2) logits; numbers only, no pass/fail gate, nothing is confirmed. Computes the mirrored logits of the 1,000 val clips, checks that 50 of them rescored without mirroring match the saved logits, fits T and the two thresholds on the val V2 logits with `calibrate_val.py`'s own function, then reports out-of-sample ECE and split-conformal coverage on the 5 test signers, the 6 sealed signers and all 11, next to the original-logits pipeline with `calibration_val.json`. Saves every 100 clips, so a stopped run resumes. Run it twice: the second run checks that the results file has the same hash. Needs `mirror_tta.py` and `mirror_confirm.py` to have run.

```powershell
.venv\Scripts\python.exe demo\mirror_calibrate.py
```

Inputs: `data\features_val_calib` and `data\features_test_signers` (npz format), the val landmarks, the saved batches in `data\mirror_tta_progress\` and `data\mirror_confirm_progress\`, `data\sealed_signers_index.csv`, `data\calibration_val.json`.

Output: `demo\results_mirror_calibrate.txt`, `data\calibration_val_mirror.json` and `data\mirror_calib_progress\`. The `data\` outputs stay local and are never committed. `demo\calibration.json` and `data\calibration_val.json` are only read.

Imports from `demo\`: `calibrate_val.py`, `conformal_g2.py`, `mirror_tta.py`, `mirror_confirm.py`, `dataset_local.py`, `reliability_eval.py`.

**`mirror_latency.py`**: Times the recogniser of `live_v2.py` with and without `--mirror` on the 163 demo clips (model forward only, and preprocessing + forward + calibration; camera and MediaPipe not timed), and lists top-1 and top-5 for both. Those clips are not an unseen-signer test, so the accuracy is not evidence. First checks that the mirror logits of 20 P15 clips match the saved ones. The first run writes the results file; a second run leaves it and checks that the accuracy numbers are the same. Takes about 6 minutes per run.

```powershell
.venv\Scripts\python.exe demo\mirror_latency.py
```

Inputs: `data\round_trip_results.csv`, `data\manasi_landmarks\`, `demo\calibration.json`, `data\calibration_val_mirror.json`, the test-signer landmarks and the saved batches of `mirror_tta.py`.

Output: `demo\results_mirror_latency.txt`.

Imports from `demo\`: `live_v2.py`, `mirror_tta.py`, `dataset_local.py`, `round_trip.py`.

**`freeze_v1.py`**: Records recogniser v1 without changing it. Writes `demo\RECOGNISER_V1.md` (file hashes and sizes, the three calibration files and which mode loads each, versions, run commands, the files `live_v2.py` loads, known gaps) and the golden logits of 20 demo clips (original and mirror-averaged), the reference for a later ONNX parity check. Neither is overwritten if a new run differs. `--verify` recomputes everything, prints OK or the differences, and exits 1 on a mismatch.

```powershell
.venv\Scripts\python.exe demo\freeze_v1.py
```

Options: `--verify`.

Inputs: the released weights, `vocab.json`, the calibration files, `data\round_trip_results.csv`, `data\manasi_landmarks\`, saved logits used as a check (`data\features_eval300`, the mirror confirmation batches, `data\round_trip_full.csv`).

Output: `demo\RECOGNISER_V1.md` and `data\v1_golden_logits` (npz format, local, never committed).

Imports from `demo\`: `live_v2.py`, `mirror_tta.py`, `model_local.py`, `enrol_features_test_signers.py`, `round_trip.py`.

**`export_onnx.py`**: Exports the frozen ST-GCN to `weights\stgcn_v1.onnx` (float32, input `pose` (batch, 2, 128, 27), output `logits` (batch, 2731), opset 17, `torch.export` based exporter; the older TorchScript one fails on the pooling size in `st_gcn.py`). The graph is the model only: preprocessing and mirroring stay outside. It stops if the weights differ from `RECOGNISER_V1.md` or the ONNX file already exists. The file holds the released weights, so it stays in `weights\` and is never committed.

The export needs extra packages. Keep the pins: newer `onnx` releases pull in a `protobuf` that breaks MediaPipe.

```powershell
uv pip install --python .venv\Scripts\python.exe onnx==1.22.0 onnxruntime==1.23.2 onnxscript==0.7.2 onnx-ir==1.2.0 protobuf==4.25.9 numpy==1.26.4
```

```powershell
.venv\Scripts\python.exe demo\export_onnx.py
```

Takes no arguments.

Inputs: the released weights, `demo\RECOGNISER_V1.md`, `data\gloss_list.txt`. Output: `weights\stgcn_v1.onnx`.

Imports from `demo\`: `model_local.py`.

**`onnx_parity.py`**: Gate G4: compares ONNX Runtime (CPU, float32) with the PyTorch float64 reference on the 20 golden clips (default and mirror-averaged) and the 163 demo clips, tolerance 1e-3 on logits, and times the ONNX model with 1 intra-op thread and the default. Latency is measured once, only on mains power, and reused on reruns, so the results file is the same each time.

```powershell
.venv\Scripts\python.exe demo\onnx_parity.py
```

Takes no arguments.

Inputs: `weights\stgcn_v1.onnx`, `data\round_trip_results.csv`, `data\manasi_landmarks\`, the golden logits (`data\v1_golden_logits`, npz format), `demo\calibration.json`, `demo\results_mirror_latency.txt`.

Output: `demo\results_onnx_parity.txt` and `data\onnx_timing.json` (local).

Imports from `demo\`: `export_onnx.py`, `freeze_v1.py`, `live_v2.py`, `mirror_tta.py`, `model_local.py`, `round_trip.py`.

**`preprocess_np.py`**: Numpy-only reference for the preprocessing in front of the ST-GCN, for the browser port: `preprocess(raw)` and `preprocess_mirrored(raw)` take raw landmarks `(T, 75, 2)` and return `(2, 128, 27)` float32. It is imported, not run. The steps, constants and edge cases are written out in `demo\PREPROCESS_SPEC.md`.

**`make_fixtures.py`**: Writes `demo\preprocess_fixture.json`: four SYNTHETIC inputs (seed 12345, nothing from any dataset) with the expected outputs of both functions, as test vectors for the port.

```powershell
.venv\Scripts\python.exe demo\make_fixtures.py
```

Takes no arguments.

Imports from `demo\`: `preprocess_np.py`.

**`preprocess_parity.py`**: Checks `preprocess_np.py` against the real torch path on the 163 demo clips (original and mirrored) and the fixtures, that the face points are ignored, and runs the ONNX model on numpy-preprocessed golden clips against the golden logits (tolerance 1e-3).

```powershell
.venv\Scripts\python.exe demo\preprocess_parity.py
```

Takes no arguments.

Inputs: `data\round_trip_results.csv`, `data\manasi_landmarks\`, the golden logits (`data\v1_golden_logits`, npz format), `weights\stgcn_v1.onnx`, `demo\preprocess_fixture.json`.

Output: `demo\results_preprocess_parity.txt`.

Imports from `demo\`: `export_onnx.py`, `live_v2.py`, `mirror_tta.py`, `preprocess_np.py`, `round_trip.py`.

**`export_raw75.py`**: For testing the JavaScript port (`web\`): writes the raw `(T, 75, 2)` landmarks and the `preprocess_np.py` outputs of the 20 golden clips to `data\web_check\`. LOCAL ONLY: real dataset landmarks, never committed.

```powershell
.venv\Scripts\python.exe demo\export_raw75.py
```

Takes no arguments.

Inputs: `data\round_trip_results.csv`, `data\manasi_landmarks\`. Output: `data\web_check\`.

Imports from `demo\`: `preprocess_np.py`, `round_trip.py`.

The port is `web\js\preprocess.js`; `cd web; node --test` checks it against the synthetic fixtures and, when `data\web_check\` exists, the 20 real clips (limit 1e-5). See `web\README.md`.

**`export_golden_json.py`**: Python side of the JavaScript model check: writes `data\web_check\golden_logits.json` with the golden default and V2 logits of the 20 golden clips and `live_v2.py`'s own top-5, confidence and "Unsure" flag. LOCAL ONLY, never committed. Run `export_raw75.py` first.

```powershell
.venv\Scripts\python.exe demo\export_golden_json.py
```

Takes no arguments.

Inputs: the golden logits (`data\v1_golden_logits`, npz format), `data\round_trip_results.csv`, `data\manasi_landmarks\`, `data\web_check\`, both calibration files, the released weights. Output: `data\web_check\golden_logits.json`.

Imports from `demo\`: `live_v2.py`, `round_trip.py`.

`web\js\model.js` runs the ONNX file with onnxruntime-web and applies `live_v2.py`'s decision rule; `cd web; node --test` checks it against these values and writes `web\test\results_web_parity.txt`. It needs `web\models\stgcn_v1.onnx` (a copy of `weights\stgcn_v1.onnx`) and `web\models\gloss_list.txt` (a copy of `data\gloss_list.txt`), both ignored by git, and the packages in `web\package.json` (`npm install` in `web\`, needs internet).

**`export_py_landmarks_json.py`**: For comparing browser MediaPipe with Python MediaPipe: writes the Python landmarks `(T, 75, 2)` of 10 test clips (from the existing files, nothing is extracted again) to `data\web_check\py_landmarks\` and lists their videos in `data\web_check\videos_to_pick.txt`. LOCAL ONLY, never committed.

```powershell
.venv\Scripts\python.exe demo\export_py_landmarks_json.py
```

Takes no arguments.

Inputs: `data\test_sample.csv`, `data\videos_test\`, `data\poses\`. Output: `data\web_check\`.

The browser side is `web\extract.html`, served by `node web\serve.mjs` (127.0.0.1 only); `web\test\compare_landmarks.mjs` compares the two and writes `web\test\results_landmark_compare.txt`. Steps in `web\README.md`.

**`export_py_landmarks_json.py --all`**: The same export for every clip with both a video in `data\videos_test\` and landmarks in `data\poses\`, to `data\web_check\py_landmarks_all\`; also creates the empty `data\web_check\browser_all\` for `web\batch.html`. Without `--all` the script does what it did before. LOCAL ONLY.

```powershell
.venv\Scripts\python.exe demo\export_py_landmarks_json.py --all
```

## Validation calibration

**`extract_val_calib.py`**: Downloads 1,000 clips of the 6 validation signers (about equal per signer, random with seed 42, none of the 300 test clips) and extracts their landmarks (6 download threads, 6 worker processes; needs internet). Resumable per clip.

```powershell
.venv\Scripts\python.exe demo\extract_val_calib.py
```

Takes no arguments.

Inputs: `data\csv\train.csv`, `val.csv`, `test.csv`, and `data\test_sample.csv`.

Outputs: `data\val_calib\videos\`, `data\val_calib\poses\`, `data\val_calib\sample.csv`. These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `download_test.py`, `extract_poses.py`.

**`calibrate_val.py`**: Refits temperature, `min_coverage` and `conf_threshold` with `calibrate.py`'s method on the 1,000 validation-signer clips, then scores the 300 test clips with the result (model on CPU, float64). Run it twice: the second run checks that the JSON hash is the same and writes the results file.

```powershell
.venv\Scripts\python.exe demo\calibrate_val.py
```

Takes no arguments.

Inputs: `data\val_calib\` (reads its `sample.csv`, `poses\` and `videos\`; that folder stays local and is never committed, because it derives from participants' faces), `data\csv\`, the saved features of the 300 test clips (`data\features_eval300`, npz format), `data\poses\`, and `demo\calibration.json` (read only).

Outputs: `data\calibration_val.json` and `demo\results_val_calibration.txt` (the second run only). It does not overwrite `demo\calibration.json`.

Imports from `demo\`: `dataset_local.py`, `live.py`, `reliability_eval.py`.

**`val_logits.py`**: Computes the logits of the 1,000 validation-signer clips of `calibrate_val.py` (released weights, CPU, float64, batches of 50, the code path of `enrol_features_test_signers.py`). Nothing is scaled. Checks that top-1 is 660 of 1,000. Run it twice: the second run checks that the saved file has the same hash.

```powershell
.venv\Scripts\python.exe demo\val_logits.py
```

Options: `--vocab PATH` (default: `vocab.json` in your Downloads folder; its SHA256 must be `e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db`).

Inputs: `data\val_calib\sample.csv`, the landmarks in `data\val_calib\poses\`, `data\csv\val.csv`, `vocab.json`.

Output: `data\features_val_calib` (npz format; keys `logits`, `true_idx`, `clip_id`, `signer`, in the order of `sample.csv`). These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `dataset_local.py`, `live.py`, `reliability_eval.py`, `enrol_features_test_signers.py`.

**`conformal_g2.py`**: G2: split-conformal word sets. The quantile is taken on the 1,000 validation-signer clips, with p = softmax(logits / T) and T from `data\calibration_val.json`; coverage and set size are measured on the 1,500 test-signer clips, which are never used for T or the quantile. Score 1 is `1 - p[true class]` (the decision uses it); the adaptive cumulative-probability score is only for comparing set sizes. Alpha 0.05, 0.10, 0.20; per signer (Wilson interval) and pooled (bootstrap over clips); empty sets are counted, and a second set of columns forces the top-1 class into them. Prints the G2 decision and the ECE condition. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\conformal_g2.py
```

Options: none.

Inputs: `data\features_val_calib` and `data\features_test_signers` (npz format), `data\calibration_val.json`, `data\features_eval300` (for the ECE condition).

Output: `demo\results_conformal_g2.txt`.

Imports from `demo\`: `calibrate_val.py`, `enrol_features_test_signers.py`, `reliability_eval.py`, `dataset_local.py`.

**`conformal_loso.py`**: EXPLORATORY leave-one-signer-out conformal; the G2 verdict is not affected. Pools the 1,000 val clips and the 1,500 test-signer clips; for each of the 10 signers with at least 100 clips, the quantile is taken on all other signers and the held-out signer is evaluated, with the method of `conformal_g2.py` (T from `data\calibration_val.json`, score `1 - p[true class]`, pure rule, alpha 0.05, 0.10, 0.20). The 5 val-signer folds are marked, because T was fitted on those clips; the 5 test-signer folds are clean. Prints per signer coverage (Wilson interval) and mean set size, then mean, standard deviation and minimum of the per-signer coverage. Run it twice: the second run checks that the results file has the same hash.

```powershell
.venv\Scripts\python.exe demo\conformal_loso.py
```

Options: none.

Inputs: `data\features_val_calib` and `data\features_test_signers` (npz format), `data\calibration_val.json`.

Output: `demo\results_conformal_loso.txt`.

Imports from `demo\`: `conformal_g2.py`, `enrol_features_test_signers.py`, `reliability_eval.py`.

## Test-signer clips and candidate scoring

**`extract_test_signers.py`**: Downloads 1,500 clips and extracts their landmarks: 300 for each of the 5 test signers with the most clips (ties: smaller Participant ID), random with seed 42, no gloss twice for one signer, none of the 300 clips of `data\test_sample.csv` (needs internet). Resumable per clip. Nothing is scored.

```powershell
.venv\Scripts\python.exe demo\extract_test_signers.py
```

Options: `--vocab PATH` (default: `vocab.json` in your Downloads folder; its SHA256 must be `e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db`).

Inputs: `data\csv\test.csv`, `data\test_sample.csv`, `vocab.json`.

Outputs: `data\test_signers\videos\`, `data\test_signers\poses\`, and `data\test_signers_index.csv` (columns `clip_id`, `signer`, `gloss`, `class_index`; written only if the self-checks pass). These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `download_test.py`, `extract_val_calib.py`, `dataset_local.py`.

**`enrol_features_test_signers.py`**: Computes the 256-d encoder features and the logits of the 1,500 test-signer clips, the way `enrol_features.py` did for the 300 (released weights, CPU, float64, batches of 50). Nothing is scaled or calibrated. Run it twice: the second run checks that the saved file has the same hash and writes the results file.

```powershell
.venv\Scripts\python.exe demo\enrol_features_test_signers.py
```

Options: `--vocab PATH` (default: `vocab.json` in your Downloads folder; its SHA256 must be `e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db`).

Inputs: `data\test_signers_index.csv`, the landmarks in `data\test_signers\poses\`, `data\csv\test.csv`, `vocab.json`.

Outputs: `data\features_test_signers` (npz format; keys `feats`, `logits`, `true_idx`, `clip_id`, `signer`, `word_key`, in the order of the index) and `demo\results_test_signers_baseline.txt` (second run only). These stay local and are never committed, because they derive from participants' faces.

Imports from `demo\`: `dataset_local.py`, `live.py`, `reliability_eval.py`, `round_trip.py`.

**`p5_score.py`**: Scores the preprocessed clips in `data\p5_in\` and picks up to 5 clips per word. The calibrated probability is that of the clip's own word, using the temperature in `demo\calibration_old_test300.json`. Prints seconds and clips per second for each scored chunk.

```powershell
.venv\Scripts\python.exe demo\p5_score.py
```

Options: `--vocab PATH` (default: `vocab.json` in your Downloads folder; its SHA256 is checked), `--repeat-check` (off by default; with it every chunk is scored twice and the two CSVs must have the same hash).

Inputs: the npz chunk files in `data\p5_in\` (keys `x`, `clip_id`, `gloss`, `split`, `signer`), `vocab.json`, `demo\calibration_old_test300.json`, the released weights, and `data\gloss_list.txt` (must equal `vocab.json`).

P5 uses the old temperature (T = 1.9848, `demo\calibration_old_test300.json`) on purpose, not the val-fitted one that live recognition now uses: `chunk_000` was scored with it, and the `p` values of different chunks are ranked together, so all of them must use one T. The script prints the T and file name at the start, stores them with the progress files and in `data\p5_candidates_meta.json`, and stops instead of resuming or overwriting if saved progress or the existing CSV was made with another T or cannot be confirmed.

Outputs: `data\p5_candidates.csv` (columns `gloss`, `rank`, `clip_id`, `p`, `split`, `signer`; no landmarks) and `data\p5_progress\` (per-chunk probabilities and predicted classes, so a stopped run resumes). These stay local and are never committed, because they derive from participants' faces. The chunk files in `data\p5_in\` are only read.

Imports from `demo\`: `model_local.py` (when it scores).

Selection rule, as the script prints it:

```text
SELECTION RULE (per word, up to 5 clips):
  1. val clips by p descending, then train clips by p descending (ties: clip_id), taking only signers
     not yet picked for this word.
  2. If still under 5, fill in the same order, now allowing repeat signers.
  A word with fewer than 5 clips keeps what exists. rank = order of picking.
```

## Train landmarks (pilot)

**`extract_train_landmarks.py`**: Extracts landmarks of the TRAIN clips, one video at a time: `download_test.fetch` (same RemoteZip code and URL as the test clips) into a fresh folder of the OS temp directory, `extract_poses.extract` (same function and MediaPipe options as the 300 test clips), then the video is deleted at once, also after a failure. Only the 75 points per frame are kept (pose 0:33, right hand 33:54, left hand 54:75, undetected = 0) as float32 `(T, 75, 2)`; `T` is the header frame count as for the test clips, and the decoded frame count is saved per clip. Chunks `chunk_XXXX.npz` of 500 clips hold integers and floats only (`clip_id` = row number in `train.csv`, `gloss_id` = position in `vocab.json`, `T`, `decoded`, `offsets`, `landmarks`). Resumable (clips in a finished chunk are skipped, chunks are written atomically); a failed clip is logged by row number and exception type, and tried again at the next run.

```powershell
.venv\Scripts\python.exe demo\extract_train_landmarks.py --limit 200 --seed 42 --workers 1 --out data\train_landmarks_pilot
.venv\Scripts\python.exe demo\extract_train_landmarks.py --verify 20 --out data\train_landmarks_pilot
.venv\Scripts\python.exe demo\extract_train_landmarks.py --workers 4
.venv\Scripts\python.exe demo\test_extract_train_landmarks.py
```

Options: `--workers N` (separate processes, each with its own MediaPipe), `--limit N` (random sample), `--seed` (default 42), `--out` (default `data\train_landmarks`), `--vocab PATH` (SHA256 checked as for `extract_test_signers.py`), `--verify N` (re-extract N saved clips and print the largest absolute difference).

Pilot (400 clips, estimate for all 40,154 is marked as such in `RESULTS_LOG.md`): 0 failures, about 0.05 MB per clip in the chunks. `data\train_landmarks*` is git-ignored (`data/`). The test uses fake data only.

## Clean install

Windows, PowerShell, from the repository root. Python 3.10.20 and the package versions below are those of the venv that recogniser v1 was frozen with (made with uv 0.11.29). These steps have not been run from scratch on a second machine. Do not use the root `requirements.txt`: it belongs to the original baselines and lists other versions.

1. Create the venv (needs [uv](https://docs.astral.sh/uv/)):

```powershell
uv venv --python 3.10.20 .venv
```

2. Install the packages:

```powershell
uv pip install --python .venv\Scripts\python.exe absl-py==2.5.1 attrs==26.1.0 certifi==2026.11.20 cffi==2.1.1 charset-normalizer==3.5.3 colorama==0.4.6 contourpy==1.3.2 cycler==0.12.1 filelock==4.1.0 flatbuffers==25.12.19 fonttools==4.65.0 fsspec==2026.9.0 idna==3.22 jax==0.6.2 jaxlib==0.6.2 Jinja2==3.1.6 kiwisolver==1.5.1 MarkupSafe==3.0.4 matplotlib==3.10.9 mediapipe==0.10.21 ml_dtypes==0.5.4 mpmath==1.3.0 networkx==3.4.2 numpy==1.26.4 opencv-contrib-python==4.11.0.86 opencv-python==4.11.0.86 opt_einsum==3.4.0 packaging==26.4 pillow==12.3.0 protobuf==4.25.9 pycparser==3.11 pyparsing==3.3.3 python-dateutil==3.0.0 remotezip==0.12.6 requests==2.34.2 scipy==1.15.3 sentencepiece==0.2.3 setuptools==84.2.1 six==1.17.0 sounddevice==0.5.6 sympy==1.14.0 torch==2.14.1 tqdm==4.70.1 typing_extensions==4.16.0 tzdata==2026.6 urllib3==2.8.0
```

3. Weights: from the official ASL Citizen release `checkpoints_v1`, https://github.com/microsoft/ASL-citizen-code/releases/tag/checkpoints_v1 . Download `stgcn_weights.zip` and unzip `ASL_citizen_stgcn_weights.pt` into `weights\`. Check the hash:

```powershell
Get-FileHash weights\ASL_citizen_stgcn_weights.pt -Algorithm SHA256
```

Expected: `b08d84afb5a0fdf4c723fd7be2db897b2490a921ccf538cff1b345f905934d68`

4. `data\gloss_list.txt`: neither it nor `vocab.json` is tracked in git, so build it. The first command downloads only the CSV files of the official ASL Citizen zip (internet needed), the second writes the list:

```powershell
.venv\Scripts\python.exe demo\list_zip.py
```

```powershell
.venv\Scripts\python.exe demo\build_gloss_list.py
```

Expected SHA256 of `data\gloss_list.txt` (Windows line endings): `ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6`

5. Run (a webcam is needed). Default mode, mirror off:

```powershell
.venv\Scripts\python.exe demo\live_v2.py
```

Mirror averaging:

```powershell
.venv\Scripts\python.exe demo\live_v2.py --mirror
```

The calibration files are in git: `demo\calibration.json` (default, val-fitted) and `demo\calibration_mirror.json` (`--mirror`). `demo\calibration_old_test300.json` is the superseded default. Do not run `calibrate.py` in a frozen copy: it overwrites `demo\calibration.json` with values fitted on the test clips.

## What must exist beforehand

Environment: the virtual environment in `.venv\`, plus the `ST-GCN\` folder (the model code is imported from it).

| Name | Needed by | How it is made |
|---|---|---|
| `weights\ASL_citizen_stgcn_weights.pt` | anything that runs the model | downloaded from the ASL-citizen-code releases page |
| `data\csv\train.csv`, `val.csv`, `test.csv` (ASL Citizen CSVs) | gloss list, dataset loader, round trips | `list_zip.py` |
| `data\zip_names.txt` | `download_test.py` | `list_zip.py` |
| `data\gloss_list.txt` | anything that runs the model | `build_gloss_list.py` |
| `data\videos_test\`, `data\test_sample.csv` | extraction, evaluation, replay | `download_test.py` |
| `data\poses\` | evaluation, calibration, features, replay | `extract_poses.py` |
| `data\pose_stats.csv` | `pose_report.py` | `extract_poses.py` |
| `data\demo_words.csv` | `replay.py`, `smoke_test.py`, `make_g4_candidates.py` | `make_demo_words.py` |
| `data\manasi_landmarks\` with `manifest.csv` | `round_trip.py`, `round_trip_full.py` | supplied from outside these scripts |
| `data\round_trip_results.csv` | `reliability_eval.py`, `round_trip_full.py` | `round_trip.py` |
| `demo\calibration.json` | `round_trip_full.py`, `round_trip_manasi.py`, `rank_candidates.py`; optional for `live_v2.py` | `calibrate.py` |
| `manasi_in\` with `sign_index.csv` | `round_trip_manasi.py` | supplied from outside these scripts |
| `candidates_in\` with one CSV | `rank_candidates.py` | supplied from outside these scripts |
| `data\features_eval300.npz` | `enrol_pilot.py`, `enrol_stats.py` | `enrol_features.py` |
| `demo\results_enrol_pilot_v1.txt` | `enrol_stats.py` | `enrol_pilot.py` |

`manasi_in\` and `candidates_in\` were not present when this file was written.

## Not included on purpose

ASL Citizen videos, landmarks, weights, result CSVs, verified dictionary JSONs.

## Licence note

ASL Citizen use is non-commercial research only. The data and modifications must not be distributed or hosted for others. This repo is private and must stay so. The ST-GCN code is from Microsoft's MIT-licensed repo (`LICENSE` is kept).

## Not for sharing

Never commit data, weights, clips, landmarks, `client_secret` or `.env` files.
