# EduSign data card

Generated from repository manifests and documentation on 2026-12-04. This card contains no sentence text, references, clips, or pose data.

## Manifest inventory

Counts are data rows excluding the CSV header. Article and signer counts are distinct non-empty values in the corresponding manifest. Hashes are SHA-256 values after normalising line endings to LF (`\n`).

| Manifest | Rows | Articles | Signers | SHA-256 (LF) |
|---|---:|---:|---:|---|
| `manifests/train.csv` | 52,860 | 199 | 35 | `5052e40fd9709a304ec6e6c88d09aa4de1568e9b4408e558ea604c31342f1190` |
| `manifests/val.csv` | 4,432 | 25 | 12 | `c6b9f517f2136f1fda6718ba4e271a48b8e51ff788c736a5819a123c8b38e85a` |
| `manifests/test.csv` | 6,506 | 26 | 32 | `5375a06b9aa5adcb7c0d3acdd811ca585ba80f0284ec7191e45efbd3e2643b7b` |
| `manifests/strict.csv` | 468 | 4 | 2 | `79b09d04414b3d2c3ded85689b36898ceac8253118910ad72117f245cc9be4ed` |
| `manifests/eval300.csv` | 300 | 24 | 27 | `28f54e204aad35b5a71ef3eb407962deb6e2ef5ed451af44a3ab6851c867cb71` |
| `manifests/train_500.csv` | 500 | 161 | 32 | `77350787a0ac004fe2c3cfbe3dbf55602bb23fb536c27438ebb00f78343124ae` |
| `manifests/train_1k.csv` | 1,000 | 182 | 35 | `de09e7ba92860089605bba2f75c59904d20aec1fa4f6c825e958f5f9ca844b5f` |
| `manifests/train_2k.csv` | 2,000 | 192 | 35 | `e0169d07a6dde01a2947a7c647f864445d10bacda9eca84bef997a16395c9793` |
| `manifests/train_3k.csv` | 3,000 | 195 | 35 | `13c3cf69c2c78dc28c8e7afe5b63e943c82a3b052a00f9ca33c2aa31e7b57d99` |
| `manifests/edge_text_flags.csv` | 64,266 | 254 | 37 | `64f320b9a6dfc6b0eb6e2988063adc4b36a4969bd7dd99ed80d74cc82aa43f1f` |
| `manifests/edge_candidates_test.csv` | 200 | 26 | 26 | `7891ee87dedc2dea61da029d711d1035fd683fa8ae6b5375f50381d1f4091db6` |
| `manifests/edge_eval300_pose_flags.csv` | 300 | 24 | 27 | `81f65be39b53bbc69b730e3f9f18b43c105fb140d3157ca8aff436463b6d03fe` |
| `manifests/c1_isolated_subset.csv` | 1,000 | n/a (WLASL, no articles) | 51 | `50858b33dae539926b16c6c828412f41f630ab2ccf0f1195ad7db009416344ce` |

## Construction and filtering

- Source: repository-local manifest inputs and code-generated outputs. No source data is copied into this card.
- Main split: article-disjoint, seed 42, with the code’s 80/10/10 article partition. The resulting clip counts are shown above.
- Strict split: all clips by signers P1 and P27; 468 clips across 4 articles. Every clip from those signers and every clip from any article containing them is removed from `train.csv`. The strict articles are required not to overlap validation or test.
- Nested training subsets: the original train list is sorted and shuffled once with seed 42; strict clips are skipped from that shuffled sequence and the first 500/1,000/2,000/3,000 remaining clips are taken. The filtered list is not reshuffled.
- `eval300.csv`: 300 clips sampled without replacement from the test split with seed 42.
- Filename/input validation: the manifest builder requires the expected clip filename pattern, a non-empty signer, and unique clip IDs. Invalid or duplicate inputs stop generation.
- Additional clip filters in `make_manifests.py`: none. In particular, no duration, FPS, word-count, or sentence-length filter is applied there.
- Edge manifests: derived from the split manifests. Text flags are derived without changing the base splits; edge candidates sample up to 50 test clips per flag with seed 42. Pose flags are derived from `clip_stats.csv`, written during extraction (`data/make_pose_flags.py`), using unvalidated heuristic thresholds. No additional base-dataset filter is applied.
- RTMW extraction: no additional dataset filter is documented. The extractor resumes existing outputs, caps each clip at 256 frames, and records failures; it does not silently treat failed clips as valid.

## Processing and checks

### RTMW speed and extraction

The following values are reported in repository documentation and were not re-run while creating this card.

- Kaggle Tesla T4, uncapped: reported mean 14.68 s/clip over 20 clips; both detector and pose sessions used CUDA. This exceeded the 5 s/clip rule, so the reported training cap is 3,000 clips.
- Kaggle Tesla T4, 256-frame cap: reported mean 8.39 s/clip over 20 clips. This is not directly comparable with the uncapped result.
- Kaggle two-GPU test: reported approximate 1.84x wall-clock speed-up; the test used only 8 clips per shard and should be re-measured for a definitive result.
- Reported 1k extraction: `eval300` 300/300 found and bad=0; `train_1k` 1,000/1,000 found and bad=0. Reported elapsed extraction times were 1,424 s and 4,546 s respectively, excluding model load and the first clip. Provider and GPU-utilisation output was not retained, so CUDA use for that run is unverified here.
- Reported 3k projection: about 3.8 h extraction plus about 0.7 h fetching. This is an estimate, not a measurement.

### Pose validation

Reported local check for 171 available `train_3k` clips: `bad=0`; 62 files had coordinate-range warnings; across them, 117 out-of-range points had score >= 0.3. These figures were supplied as prior project results and were not independently re-run while creating this card.

The validator fails NaN/infinite values and frame-count mismatches. It warns, rather than fails, for x outside [-0.15, 1.1] or y outside [-0.25, 1.6]. Scores are not assumed to be bounded by 1.

### Overlay validation

Reported manual visual inspection of 5 clips passed: keypoints were observed on the signer’s hands and face, with no observed mirroring or global offset. This was not independently re-run while creating this card.

## Known issues and limitations

- The Kaggle speed and 1k extraction numbers are reported documentation values, not current-machine reruns; the two-GPU speed-up is explicitly approximate.
- All 3,000 train_3k poses were extracted on Colab (T4) into 40 chunk zips and passed check_poses.py per chunk; pose IDs in the zips hash-match manifests/train_3k.csv (3,000 unique, 0 missing, 0 extra, 0 partial zips; reported, not re-run locally). Coordinate-range warnings were not totalled across chunks.
- The strict set is signer-disjoint for P1 and P27 relative to the other generated splits, but it contains only two signers and four articles. Generalisation beyond these signers is unverified.
- ASL Citizen was not found locally. The C1 isolated subset (manifests/c1_isolated_subset.csv: 100 WLASL words x 10 clips, 3 confirm + 7 test, signer-disjoint per word, seed 42) uses WLASL only, because only 2 words have 20 or more existing videos.
- Coordinate-range warnings are retained for investigation and do not by themselves indicate invalid extraction.
- The data card does not establish model quality, signer generalisation, browser deployment feasibility, or legal clearance beyond the documented licence constraints; those items remain unverified unless separately reported.

## Licence and handling limits

ASL STEM Wiki clips and their derivatives, including extracted poses, are restricted by the applicable Microsoft non-commercial research licence as documented in the repository. Do not commit, redistribute, upload, or share clips, poses, sentence text, or reference data. Keep restricted material in local ignored paths and regenerate it from permitted identifiers when required. The project’s commercial and patent-use implications remain unverified and require supervisor/legal review.
