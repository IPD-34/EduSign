# Results log

Date is the file's last-write time. SHA256 is of the file as it was when this log was written.

| date | script | command | output file | SHA256 | key numbers |
|---|---|---|---|---|---|
| 2026-12-11 22:16 | `evaluate.py` | `.venv\Scripts\python.exe demo\evaluate.py` | `demo\results_eval300.txt` | `546e8592e98f669aadc8733981ffd18274506bfbbeb52455eb5c5a9abfa79794` | top-1   61.00%  [55.33, 66.33]  (183/300)<br>top-5   83.33%  [79.00, 87.67]  (250/300)<br>top-10  91.00%  [87.67, 94.00]  (273/300) |
| 2026-12-11 22:21 | `gate_g3.py` | `.venv\Scripts\python.exe demo\gate_g3.py` | `demo\results_gate_g3.txt` | `f26e81b06be846f05650c07529c622928b3014fdfd030d532168b8619cb8fd96` | top-1 match, capture path vs batch: 95/100 = 95.0%<br>top-1 correct: capture path 63/100, batch 64/100<br>landmarks identical to saved poses: 89/100<br>GATE G3: PASS |
| 2026-12-12 11:37 | `reliability_eval.py` | `.venv\Scripts\python.exe demo\reliability_eval.py` | `demo\results_reliability.txt` | `2694f3bf5c171011bb4a1e4b1e4d82b0053757e3e6933287c1d64fea5b77ba56` | baseline: top-1 183/300 = 61.00%, top-5 250/300 = 83.33%<br>difference B - baseline -1.33 points [-4.33, +1.33]<br>before (T=1): ECE (15 bins) 0.1973, NLL 2.3416<br>after (cross-fitted): ECE (15 bins) 0.0601, NLL 1.7549<br>verified words 146, unverified words 17 |
| 2026-12-13 13:39 | `enrol_pilot.py` | `.venv\Scripts\python.exe demo\enrol_pilot.py` | `demo\results_enrol_pilot_v1.txt` | `36f0a9c64fa111cd7950c3324711d037a48279bc480847a2170f31fd829af31e` | K = 5<br>top-1 -0.57 points, top-5 +0.00 points<br>K = 10<br>top-1 -0.43 points, top-5 +0.32 points<br>Note: Week 1 pilot, low power (about 27 clips per signer); not the G1 gate; do not quote outside the team. |
| 2026-12-13 14:59 | `enrol_stats.py` | `.venv\Scripts\python.exe demo\enrol_stats.py` | `demo\results_enrol_pilot_stats.txt` | `6bf075bb8a54eeab3ea0fb75355afa2dd14835eaf983a5167eb743fc6debf163` | K = 5<br>pooled mean difference top-1: -0.60 [-1.36, -0.04]<br>pooled mean difference top-5: -0.03 [-0.38, +0.36]<br>K = 10<br>pooled mean difference top-1: -0.38 [-1.05, +0.00]<br>pooled mean difference top-5: +0.20 [-0.11, +0.78]<br>Note: Week 1 pilot, low power (about 27 clips per signer); not the G1 gate; do not quote outside the team. |
| 2026-12-12 11:17 | `calibrate.py` | `.venv\Scripts\python.exe demo\calibrate.py` | `demo\calibration.json` | `ec6baa8de598f2e17d859726f6c54521909d2738b5b6cabaa8b06f80d49a06e1` | "temperature": 1.9847993508825934<br>"min_coverage": 0.382<br>"conf_threshold": 0.3685571024228167 |

`calibrate.py` fits its values on the same 300 clips that they are scored on (in-sample).
