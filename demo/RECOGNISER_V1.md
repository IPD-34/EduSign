# Recogniser v1 (frozen record)

Written by `demo/freeze_v1.py`; check with `python demo/freeze_v1.py --verify`. It records, it does not change anything.

**Default mode = mirror OFF.** Mirror averaging is opt-in (`--mirror`).

## Run

```powershell
.venv\Scripts\python.exe demo\live_v2.py
```

```powershell
.venv\Scripts\python.exe demo\live_v2.py --mirror
```

## Files

| file | bytes | SHA256 |
|---|---|---|
| `weights/ASL_citizen_stgcn_weights.pt` | 30427241 | `b08d84afb5a0fdf4c723fd7be2db897b2490a921ccf538cff1b345f905934d68` |
| `~/Downloads/vocab.json` | 34264 | `e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db` |
| `data/gloss_list.txt` | 23337 | `ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6` |
| `demo/calibration.json` | 110 | `2c8263ddb75f2fc4338e79cfc0d93167ca826597d5bb6eff4b452b2df61ba565` |
| `demo/calibration_mirror.json` | 104 | `2eb0d7fcdd92acea6fdb7b7c3a2636b24a4f10cadb1e05cf169b9aa7b5c9e3dc` |
| `demo/calibration_old_test300.json` | 110 | `ec6baa8de598f2e17d859726f6c54521909d2738b5b6cabaa8b06f80d49a06e1` |
| `data/calibration_val.json` | 105 | `3493cee76ccc63266811d03e042eeced7d2502a9ce046836c4b6dbd608e0c418` |
| `data/calibration_val_mirror.json` | 104 | `2eb0d7fcdd92acea6fdb7b7c3a2636b24a4f10cadb1e05cf169b9aa7b5c9e3dc` |
| `demo/live_v2.py` | 18172 | `31713129d0699b108fe130729c4bebd4d862dce358b54e73a38f2e96db4d9778` |
| `demo/mirror_tta.py` | 15111 | `cf687d52442c4b3a5bc4836c0850a4a90ffb70219cd12a6b5c1c96b2ef029fb0` |
| `demo/freeze_v1.py` | 14753 | `cbaf8084e760b845b233e40b17cb67ca43dc84639cdd1120d2416ab56f0b4b86` |
| `.gitignore` | 6499 | `c071d1345a4215460e5cc551f84872ff97d2c43d86497acf52e90e3590304c88` |

`vocab.json` is not read by `live_v2.py`: it reads `data/gloss_list.txt`, which holds the same words in the same order.

## Calibration

| file | T | min_coverage | conf_threshold | loaded today by |
|---|---|---|---|---|
| `demo/calibration.json` | 1.9432105288925263 | 0.453 | 0.4862870460167455 | default mode (mirror off): val-fitted values |
| `demo/calibration_mirror.json` | 1.797464749219735 | 0.524 | 0.5598735598782504 | --mirror |
| `data/calibration_val.json` | 1.9432105288925263 | 0.453 | 0.4862870460167455 | not loaded (source of calibration.json) |
| `data/calibration_val_mirror.json` | 1.797464749219735 | 0.524 | 0.5598735598782504 | not loaded (source of calibration_mirror.json) |
| `demo/calibration_old_test300.json` | 1.9847993508825934 | 0.382 | 0.3685571024228167 | not loaded: SUPERSEDED default, fitted on the 300 test clips |

`min_coverage` is applied only with `--quality-gate`.

Superseded: default mode used `calibration_old_test300.json` (the former `demo/calibration.json`) until this freeze, and `--mirror` read `data/calibration_val_mirror.json` directly.

## Environment

- Python 3.10.20
- torch 2.14.1+cpu
- numpy 1.26.4
- mediapipe 0.10.21
- CPU: 13th Gen Intel(R) Core(TM) i5-13420H (12 logical processors)
- torch threads: 8; float64, CPU

## Files of this repository that `live_v2.py` loads

Found by running it on one saved clip in each mode. Not listed: Python and package files under `.venv` (MediaPipe's own model files are among them; they are loaded when the camera path starts), and `demo/replay.py`, which is loaded only with `--skeleton-only`.

| file | default | --mirror | in a fresh clone | SHA256 |
|---|---|---|---|---|
| `ST-GCN/architecture/fc.py` | yes | yes | yes, once committed | `222a47d366c8c236974210efc295a3d0f5f447a35c45ec4a58f88b0fdd845f5d` |
| `ST-GCN/architecture/graph_utils.py` | yes | yes | yes, once committed | `e0f878afe44604e3dbc2afab59a5c4791df91b86c42b8286309877d5bfe82ef9` |
| `ST-GCN/architecture/network.py` | yes | yes | yes, once committed | `4e4c348c6fd5fdc4caffb8fbf1351ef2b1e35a6d616b414fbbb5457e137cf518` |
| `ST-GCN/architecture/st_gcn.py` | yes | yes | yes, once committed | `e568a54c5b45e62e1562b360a0d06d846cc16e21d8be6aa9da9c5dc023d519cd` |
| `data/gloss_list.txt` | yes | yes | no (ignored) | `ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6` |
| `demo/calibration.json` | yes | no | yes, once committed | `2c8263ddb75f2fc4338e79cfc0d93167ca826597d5bb6eff4b452b2df61ba565` |
| `demo/calibration_mirror.json` | no | yes | yes, once committed | `2eb0d7fcdd92acea6fdb7b7c3a2636b24a4f10cadb1e05cf169b9aa7b5c9e3dc` |
| `demo/dataset_local.py` | yes | yes | yes, once committed | `b5bd68ebe12cf06a334aa94cb511251cc21d0bfe46c0b796381d5dd13ac4c6ac` |
| `demo/enrol_features_test_signers.py` | no | yes | yes, once committed | `52c860685acd7ec6cdb3e308d3a4e288bc06d6093692f5344f00bf9bb53b9bf6` |
| `demo/enrol_g1.py` | no | yes | yes, once committed | `bacd481c255b82f25240377f4466c97cf59b2909ed53801abc837b872da8232d` |
| `demo/enrol_pilot.py` | no | yes | yes, once committed | `8bd079213043812fdf754380157f469cbfaedbab5f7759b261be8fc294f475f3` |
| `demo/extract_poses.py` | yes | yes | yes, once committed | `96c7b8650da843c593c887496b9f1e732cf81f1355ae7403fce66477ff4b6e79` |
| `demo/g4_summary.py` | no | yes | yes, once committed | `42c6ba26e21cd6658ea588ce48e9d39084ddf28467aaa570f12e086b2bf180fe` |
| `demo/handedness_diag.py` | no | yes | yes, once committed | `8477c1ae163328b5d2a78e2d1e57d8b8e5c2c6dd9471bd3d3f045336392598cf` |
| `demo/live.py` | no | yes | yes, once committed | `9b839002a9f37649cd53e2c0197cbd06243394727f5f57ea337bbec951a79d9a` |
| `demo/live_v2.py` | yes | yes | yes, once committed | `31713129d0699b108fe130729c4bebd4d862dce358b54e73a38f2e96db4d9778` |
| `demo/mirror_tta.py` | no | yes | yes, once committed | `cf687d52442c4b3a5bc4836c0850a4a90ffb70219cd12a6b5c1c96b2ef029fb0` |
| `demo/model_local.py` | yes | yes | yes, once committed | `66980497a5bbff02c0ad9906f15fa91459d9a99c4ba541c47fa1b6e195d1c685` |
| `demo/reliability_eval.py` | no | yes | yes, once committed | `1a7b1efcae86e4abafe3287350c7799c1e24f77be2a73b5e86bd98d49a3a6028` |
| `demo/round_trip.py` | no | yes | yes, once committed | `7822655d06c105b538cff2c441958314ae21469294ffbb80642714e5d5dc8b2d` |
| `weights/ASL_citizen_stgcn_weights.pt` | yes | yes | no (ignored) | `b08d84afb5a0fdf4c723fd7be2db897b2490a921ccf538cff1b345f905934d68` |

## Golden logits

`data/v1_golden_logits.npz` (local, never committed), SHA256 `779d16785dc4ddb6567719b86833ac19ea19d631589a21e5929aea73ffcc8bf8`.
Arrays: `clip_id`, `logits_original`, `logits_mirrored`, `logits_v2` (20 x 2731, float64). Reference for the later ONNX parity check (G4, tolerance 1e-3).

Clips: the first 20 rows of `data/round_trip_results.csv`, in order. SHA256 of their newline-joined ids: `049bb6ddc1ded12f050942f6428e298b79ddabf94c69c69a8745d2cb7db7a117`.

## Known gaps (reported, not fixed)

**(a) Does a fresh clone have every file `--mirror` needs? NO.** Excluded by ignore rules: `data/gloss_list.txt`, `weights/ASL_citizen_stgcn_weights.pt` (how to get them: "Clean install" in `demo/README.md`). Files marked "yes, once committed" still have to be committed; this record does not check that.
**(b) Is the default calibration the val-fitted one of the reported numbers? YES.** `demo/calibration.json`: T = 1.9432105288925263. `data/calibration_val.json`: T = 1.9432105288925263.
**(c) Does the `--mirror` confidence threshold differ from the default one? YES.** `--mirror`: 0.5598735598782504. Default: 0.4862870460167455.

## Self-checks

- PASS: vocab.json SHA256 equals e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db
- PASS: data/gloss_list.txt (the word list live_v2 loads) equals vocab.json's list, in order
- PASS: live_v2's calibration files are demo/calibration.json (default) and demo/calibration_mirror.json (--mirror)
- PASS: demo/calibration.json carries the values of data/calibration_val.json
- PASS: demo/calibration_mirror.json is a byte copy of data/calibration_val_mirror.json
- PASS: V2 golden logits equal (original + mirrored) / 2 of the two passes exactly
- PASS: all 20 clips: top-5 softmax probabilities of the default logits reproduce data/round_trip_full.csv (saved probabilities, not logits), max abs diff 4.9e-11 < 1e-9
- PASS: saved logits exist for 1 of the 20 clips in data/features_eval300.npz and 1 in data/mirror_confirm_progress (mirror confirmation)
- PASS: row 17: default logits against data/features_eval300.npz, max abs diff 9.2e-14 < 1e-9
- PASS: row 20: default logits against the mirror confirmation's saved logits, max abs diff 8.5e-14; V2 against its saved V2, 5.7e-14 (both < 1e-9)
