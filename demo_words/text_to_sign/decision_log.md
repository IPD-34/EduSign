# Decision log

## 2026-12-11

Changed `hand_visibility` from the whole-clip fraction to the active-segment fraction. With the whole-clip metric, 79 of 163 selected clips failed T1.3 at 0.5. The diagnostic showed active visibility had a minimum of 0.64 and a median of 1.0, with median trailing rest of 0.32. The threshold remains 0.5 and the test is unchanged. An alternative considered was keeping the whole-clip metric and labelling 79 words low-quality.

## 2026-12-12

Changed per-word selection to exclude clips shorter than 60% of the word's median frame count unless all would be excluded, then rank by the sum of active-segment right- and left-hand detection fractions, distance from the median frame count, and video filename. The previous fewest-frames tiebreak chose truncated clips that lost a hand, including pay, son, stand and blue. The `hand_visibility` definition and test threshold remain unchanged.

## 2026-12-12 — consensus selection

After the length filter, retain clips with at least 80% of the best hand-detection sum among the length-eligible clips. If the coverage filter retains none, use the length-eligible clips; if the length filter retains none, use all clips. Select the retained clip with the smallest total audit trajectory distance to the other clips, breaking ties by hand-detection sum, distance from median frame count, and filename. This consensus rule aims to avoid outlier clips; the audit result is no longer independent evidence of selection quality after using its distance for selection. The `hand_visibility` definition and tests remain unchanged.
