# EduSign data card

Generated from repository manifests and documentation on 2026-12-07. This card contains no sentence text, references, clips, or pose data.

## Manifest inventory

Counts are data rows excluding the CSV header. Article and signer counts are distinct non-empty values in the corresponding manifest. Hashes are SHA-256 values after normalising line endings to LF (`\n`).

| Manifest | Rows | Articles | Signers | SHA-256 (LF) |
|---|---:|---:|---:|---|
| `manifests/train.csv` | 52,526 | 198 | 34 | `611f7e1927be635edb99a434072a63fe02b9215d38201e31c9c58ac8a23b66a3` |
| `manifests/val.csv` | 4,432 | 25 | 12 | `c6b9f517f2136f1fda6718ba4e271a48b8e51ff788c736a5819a123c8b38e85a` |
| `manifests/test.csv` | 6,506 | 26 | 32 | `5375a06b9aa5adcb7c0d3acdd811ca585ba80f0284ec7191e45efbd3e2643b7b` |
| `manifests/strict.csv` | 561 | 5 | 3 | `7abfc00e49a9c756bde1fdff8ae67451e5f952b378e54b46dabcba1cc01dee69` |
| `manifests/eval300.csv` | 300 | 24 | 27 | `28f54e204aad35b5a71ef3eb407962deb6e2ef5ed451af44a3ab6851c867cb71` |
| `manifests/train_500.csv` | 500 | 160 | 31 | `c287c9b291f9e6594c5a523c4b451aa7a1706d7af47c0ecf421f1dcf3dfc50c1` |
| `manifests/train_1k.csv` | 1,000 | 181 | 34 | `1800399fce27c82a922447ced30881822b6045595ed464303621b9252d820403` |
| `manifests/train_2k.csv` | 2,000 | 191 | 34 | `74bd65eb32f704b99e5e9b9889a20810c76438d48f89598edf79bbdcf81f2657` |
| `manifests/train_3k.csv` | 3,000 | 194 | 34 | `22a2baf021407a8214002f0bd5eebada6aa8a50afea0aedc7b4e547ef9d40804` |
| `manifests/edge_text_flags.csv` | 64,025 | 254 | 37 | `8c893631d42e0e377747e9b3627791df0a387ad487d8035f54f77f6cce798fcb` |
| `manifests/edge_candidates_test.csv` | 200 | 26 | 26 | `7891ee87dedc2dea61da029d711d1035fd683fa8ae6b5375f50381d1f4091db6` |
| `manifests/edge_eval300_pose_flags.csv` | 300 | 24 | 27 | `81f65be39b53bbc69b730e3f9f18b43c105fb140d3157ca8aff436463b6d03fe` |
| `manifests/c1_isolated_subset.csv` | 1,000 | n/a (WLASL, no articles) | 51 | `50858b33dae539926b16c6c828412f41f630ab2ccf0f1195ad7db009416344ce` |
| `manifests/stress_eval.csv` | 500 | 20 | 21 | `037ad89b0c2eabf355eb4c64bae7b2fdd911b710d19767bfc2df5408674d2210` |
| `manifests/duplicate_sentences.csv` | 1,625 | 229 | n/a (no signer column) | `dc76493af8e44ee1e7139bf348ceb68bcb262749d1837bb1bef3f62a8bbb5689` |

## Construction and filtering

- Source: repository-local manifest inputs and code-generated outputs. No source data is copied into this card.
- Main split: article-disjoint, seed 42, with the code’s 80/10/10 article partition. The resulting clip counts are shown above.
- Strict split: all clips by signers P1, P27 and P31; 561 clips across 5 articles. Every clip from those signers and every clip from any article containing them is removed from `train.csv`. P31's article also contains clips by another signer; those 241 clips appear in no split. The strict articles are required not to overlap validation or test, and `val.csv`, `test.csv` and `eval300.csv` are unchanged by the P31 addition.
- Nested training subsets: the original train list is sorted and shuffled once with seed 42; clips removed from `train.csv` (strict-signer clips and the clips in strict articles) are skipped from that shuffled sequence and the first 500/1,000/2,000/3,000 remaining clips are taken. The filtered list is not reshuffled.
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
- Colab T4, measured: the 3k set took about 10.7 s per clip including fetch and check (40 chunks of 75); the Week 6 set (756 clips, 11 chunks) took about 150 minutes, about 11.9 s per clip. These are reported run times, not re-run.

### Pose validation

Reported local check for 171 available `train_3k` clips: `bad=0`; 62 files had coordinate-range warnings; across them, 117 out-of-range points had score >= 0.3. These figures were supplied as prior project results and were not independently re-run while creating this card. The full 3k set was checked per chunk on Colab; see Known issues.

The validator fails NaN/infinite values and frame-count mismatches. It warns, rather than fails, for x outside [-0.15, 1.1] or y outside [-0.25, 1.6]. Scores are not assumed to be bounded by 1.

### Overlay validation

Reported manual visual inspection of 5 clips passed: keypoints were observed on the signer’s hands and face, with no observed mirroring or global offset. This was not independently re-run while creating this card.

## Stress set

`manifests/stress_eval.csv` lists 100 eval300 clips (sampled with seed 42) x 5 degradations = 500 clips: fps15, res360, dark (brightness x0.4), blur (9x9 Gaussian kernel) and crop (centred 75%). All degradation parameters are untuned heuristics (`data/make_stress_set.py`). The degraded clips were generated locally and their poses were extracted on Colab (T4) in 5 chunks of 100. `check_poses.py` passed on each chunk (500 found, 0 missing, 0 bad; reported, not re-run locally). Coordinate-range warnings occurred in 246 files, with 166 points with score >= 0.3 in total. The degraded clips and their poses are derivatives of licensed data and are never committed.

## C1 term sets (Week 5)

Built by `data/make_c1_terms.py` from the sentence text in `local/videos.csv`. The manifests hold IDs and counts only.

| Manifest | Rows | SHA-256 (LF) |
|---|---:|---|
| `manifests/c1_terms_test.csv` | 591 | `056f07dddf7f166a29db51f0ae7fe60d9ac9fb945156c6c58562acb0f0583c87` |
| `manifests/c1_term_stats_test.csv` | 50 | `360ad6ca24bd0e3efbbd1219c5a85dd0fe2d4d73c5e715b6c5d6092fc9311325` |
| `manifests/c1_terms_dev.csv` | 243 | `f3ef30c251ce97acd958605de44352a4f0a95fec1eaf6281e35bdbf29af81093` |
| `manifests/c1_term_stats_dev.csv` | 20 | `8eb694efc7adddac978504ffb5f97beb3f0d9ef87934abd1aa4b046060f559cc` |

Counts: the test set has 50 terms, 441 test clips and 150 confirmation clips; the dev set has 20 terms, 183 test clips and 60 confirmation clips. Hashes and row counts were computed from the files when this section was written.

Selection rules as implemented in the script:
- Tokens are lowercase alphabetic runs of at least 4 letters, counted once per clip. The 2,000 most frequent tokens by clip count in `train.csv` sentences are excluded.
- Eval clips come from `test.csv` (test set) or `val.csv` (dev set). The confirmation pool is the clips in `train.csv` that are not in `train_3k.csv`.
- A term is a candidate if it occurs in at least 5 eval clips, 2 distinct eval signers and 2 distinct eval articles, and in at least 3 pool clips. Dev terms may not be in the test terms file.
- Per term, with seed 42 and clip IDs sorted before sampling: up to 10 eval clips (role `test`) and up to 3 pool clips (role `confirmation`). Confirmation clips are disjoint from the chosen eval clips by clip ID and article ID and prefer signers not among the term's eval clips.
- Term IDs are T001... (test) and D001... (dev) over the alphabetically sorted terms. The stats files count the clips chosen into the manifest.

The term words are not in the repository: the ID-to-term mapping is kept in local-only files and shared directly.

Limitations: the clips are whole sentences, so embeddings of a clip mix the neighbouring signs with the term. The terms have not been reviewed for fingerspelling or for multiple signs by an ASL-fluent reviewer; the script does not assess either.

## Week 6: strict and edge pose sets

| Manifest | Rows | SHA-256 (LF) |
|---|---:|---|
| `manifests/strict_stats_by_signer.csv` | 3 | `63201356683e75182170e285de53e4bafef48cc3bb3708f4ffb6257a1561eff7` |
| `manifests/strict_stats_by_article.csv` | 5 | `9c52ed78bc804cb2ee2a1509d7c044ea43503c8d4bcefbd2c77cd778b00fea42` |
| `manifests/strict_stats_by_signer_article.csv` | 5 | `34015700d706e7f41b0546a81f84e36db9419d3adfac986629b1b6b82034f479` |
| `manifests/week6_pose_clips.csv` | 756 | `731bcbd73e629ee585c483c325e31ba0a926a75aca4a193f9a858a4c4a1df336` |
| `manifests/edge_week6_pose_flags.csv` | 756 | `8dcbc79b2f6483d7a42f89965ddf425c13e172f0683573ea4e034ea6eed7cee7` |

Hashes and row counts were computed from the files when this section was written.

- Strict set: 561 clips, 3 signers, 5 articles, 18,098.7 s in total. P27 has 79% of the clips and 85% of the duration, and P1 has only 25 clips, so per-signer results are noisy.
- Edge candidates (`manifests/edge_candidates_test.csv`): 200 rows, 195 unique clips, 50 per flag (`has_acronym`, `has_digit`, `long_sentence`, `short_sentence`).
- `week6_pose_clips.csv` lists the 756 clips (561 strict + 195 edge) for pose extraction.
- Poses for all 756 clips were extracted on Colab (T4) in chunks of 75. `check_poses.py` passed and was re-run locally on all 756 poses: expected=756 found=756 missing=0 bad=0 extra=0, out-of-range warnings in 396 files with 55 points at score >= 0.3. The pose ID-set hash is `71381e040d808479`.
- The poses are not in the repository. They are shared with P2 on the written approval of 5 Dec 2026.

Pose flags for the Week 6 sets (`manifests/edge_week6_pose_flags.csv`, written by `data/make_pose_flags.py` from the Colab `clip_stats.csv` files; counts of clips):

| Flag | strict (561) | edge (195) | all (756) |
|---|---:|---:|---:|
| `long_clip` | 267 | 43 | 310 |
| `short` | 12 | 34 | 46 |
| `no_person_frames` | 6 | 6 | 12 |
| `multi_person` | 290 | 24 | 314 |
| `hand_dropout` | 30 | 26 | 56 |
| `left_dominant` | 90 | 53 | 143 |
| `nonstandard_fps` | 93 | 51 | 144 |
| `nonstandard_resolution` | 0 | 0 | 0 |

- The flags are untuned heuristics (thresholds as in `data/make_pose_flags.py`) and have not been checked against labels or human review.
- `multi_person` fires on 290 of 561 strict clips (51.7%), against 13.7% on eval300. The extractor keeps the largest detected box and does not check that it is the signer.
- The fps mode (30) was computed from these 756 clips only, not from the 1,300-row stats file used for eval300. fps ranges from 14.97 to 62.5.
- `left_dominant` is an unvalidated motion proxy (left wrist path length above 1.5 times the right), not a handedness label.
- Frame cap (poses with exactly 256 frames, meaning the original clip was longer than 256 frames and was capped at the Uni-Sign limit; counted locally from `local/poses_week6`, where all 561 strict and 195 edge poses were found): strict 510 of 561 (90.9%), edge 134 of 195 (68.7%). Poses for eval300, train_3k and stress were only partly present on the analysis machine, so they are not reported here.


## Frozen manifests (Week 7)

- Freeze date: 2026-12-07. `manifests/SHA256SUMS` lists the 24 manifests with their SHA-256 (LF-normalised), one line per file, sorted by name. SHA-256 (LF) of `manifests/SHA256SUMS` itself: `45922fda81ca0c964f48b568f6376d28a58d1096da3e7f1cdc24bbc15d67030e` (computed when this section was written).
- Verify: `python data/freeze_manifests.py check` (exit 1 on any missing, extra or changed file). `tests/data/test_frozen_manifests.py` runs the same check, so CI enforces it.
- Rebuild check: `data/make_manifests.py --videos <videos.csv> --out <folder>` rebuilds the nine split manifests into another folder, and `tests/data/test_rebuild.py` compares them with the committed files byte for byte (LF-normalised). It needs `local/videos.csv` and is skipped in CI.
- `manifests/SHA256SUMS` is pinned to LF line endings by `.gitattributes`.
- Rule: any manifest change needs `python data/freeze_manifests.py write`, a row in `docs/decision_log.md` and a note to P2.

## Reproduce (Week 8)

One command rebuilds every frozen manifest into a temp folder (nothing in `manifests/` is written), in dependency order, and compares each file's LF-normalised SHA-256 with `manifests/SHA256SUMS`:

```
uv run --project env_pose python data/rebuild_all.py
```

Optional inputs: `--wlasl-root <WLASL folder>`, `--term-lists <folder with c1_terms_test.txt and c1_terms_dev.txt>` (default `local`), `--stats local/clip_stats.csv local/week6_stats`, `--videos` (default `local/videos.csv`). Each file prints `OK`, `MISMATCH`, `SKIPPED (needs <input>)` or `FAILED`; exit code 1 on any `MISMATCH` or `FAILED`, 0 otherwise (a `SKIPPED` optional input is not an error). Only IDs, names and counts are printed.

| Files | Step | Needs |
|---|---|---|
| train, val, test, strict, eval300, train_500, train_1k, train_2k, train_3k (9) | make_manifests | `local/videos.csv` only |
| edge_text_flags, edge_candidates_test (2) | make_edge_flags | `local/videos.csv` only |
| strict_stats_by_signer, strict_stats_by_article, strict_stats_by_signer_article (3) | make_strict_stats | `local/videos.csv` only |
| duplicate_sentences (1) | find_duplicate_sentences | `local/videos.csv` only |
| week6_pose_clips (1) | make_week6_pose_clips | `local/videos.csv` only (rebuilt strict and edge candidates) |
| stress_eval (1) | make_stress_set `--manifest-only` | `local/videos.csv` only (rebuilt eval300; no clips needed) |
| c1_terms_test, c1_term_stats_test (2) | make_c1_terms | `local/c1_terms_test.txt` |
| c1_terms_dev, c1_term_stats_dev (2) | make_c1_terms | `local/c1_terms_test.txt` and `local/c1_terms_dev.txt` |
| edge_eval300_pose_flags (1) | make_pose_flags | `--stats local/clip_stats.csv` |
| edge_week6_pose_flags (1) | make_pose_flags | `--stats local/week6_stats` (chunk CSVs) |
| c1_isolated_subset (1) | make_c1_subset | `--wlasl-root` (WLASL_v0.3.json and videos) |

SHA-256 (LF) of the local-only term lists (the words are never in the repo):
- `local/c1_terms_test.txt`: `7af3db5ea1a9876becb9605043d953968598cb04d902339fe309ca0f0f7d11b6`
- `local/c1_terms_dev.txt`: `ad0a61a6b87574b505591d4e69fafb1b2dce1ee7d0cb7c5e5c3b51113e3af910`

Fresh machine:
1. Clone the repo.
2. `uv sync --project env_pose`
3. Place the dataset's `videos.csv` at `local/videos.csv` (git-ignored).
4. Run the command above.
5. Expect 17 `OK` and 7 `SKIPPED` with `videos.csv` alone: 16 files need only `videos.csv`, plus `stress_eval.csv`, which rebuilds from the rebuilt eval300 manifest. The 7 skipped are the two C1 term sets (4 files), the two pose-flag files, and `c1_isolated_subset`. With the term lists, stats and WLASL folder supplied, expect 24 `OK`.

## Duplicate sentences (Week 7)

`manifests/duplicate_sentences.csv` (1,625 rows) lists clips whose sentence also occurs in another article. It holds integer group ids and no text (built by `data/find_duplicate_sentences.py`).

- The 64,025 clips have 57,381 distinct normalised sentences. Normalisation: NFKC, lowercase, punctuation to space, whitespace collapsed.
- 412 groups span 2 or more articles. Clips in such groups per split: train 1,360, val 102, test 151, strict 12, eval300 10.
- Eval clips whose sentence also appears in train: val 85, test 140 (2.2% of 6,506), strict 12, eval300 9.
- Splits are article-disjoint, not sentence-disjoint. Duplicates are identified but not removed. Overlap is measured against all of train, not train_3k.

## Known issues and limitations

- The Kaggle speed and 1k extraction numbers are reported documentation values, not current-machine reruns; the two-GPU speed-up is explicitly approximate.
- The train_3k poses were extracted on Colab (T4) into 40 chunk zips and passed check_poses.py per chunk; before the strict-set change, pose IDs in the zips hash-matched the then-current manifests/train_3k.csv (3,000 unique, 0 missing, 0 extra, 0 partial zips; reported, not re-run locally). After P31 was added to the strict set, 17 clips of train_3k were replaced; their poses were extracted on Colab (T4) into extra_17.zip and check_poses.py passed (17 found, 0 bad). Every clip in the new manifests/train_3k.csv now has a saved pose (0 missing; reported, not re-run locally). Coordinate-range warnings were not totalled across chunks.
- The strict set is signer-disjoint for P1, P27 and P31 relative to the other generated splits, but it contains only three signers and five articles. Generalisation beyond these signers is unverified.
- ASL Citizen was not found locally. The C1 isolated subset (manifests/c1_isolated_subset.csv: 100 WLASL words x 10 clips, 3 confirm + 7 test, signer-disjoint per word, seed 42) uses WLASL only, because only 2 words have 20 or more existing videos.
- Coordinate-range warnings are retained for investigation and do not by themselves indicate invalid extraction.
- The data card does not establish model quality, signer generalisation, browser deployment feasibility, or legal clearance beyond the documented licence constraints; those items remain unverified unless separately reported.

## Licence and handling limits

ASL STEM Wiki clips and their derivatives, including extracted poses, are restricted by the applicable Microsoft non-commercial research licence as documented in the repository. Never commit clips, poses, sentence text or reference data to this repository. Sharing outside the repository is governed by the written approval below. Keep restricted material in local ignored paths and regenerate it from permitted identifiers when required. The project’s commercial and patent-use implications remain unverified and require supervisor/legal review.

Poses for the Week 6 strict and edge sets (756 clips) were shared with P2 only, through a private Drive folder, on the written approval of 5 Dec 2026 (see `docs/decision_log.md`). The Microsoft licence restricts sharing of the data and derivatives. A written approval dated 5 December 2026 (paper copy, held by the project team, not stored in this repository) permits the project team to share the data and derivatives, including poses, in any venue; this is as stated by the data owner (P1). Current practice: poses are shared only as private datasets built from manifest ids, and videos, sentence text, references and term lists are never committed. Nothing from the restricted data is in the repository.
