# Decision log

## 2026-12-11

Changed `hand_visibility` from the whole-clip fraction to the active-segment fraction. With the whole-clip metric, 79 of 163 selected clips failed T1.3 at 0.5. The diagnostic showed active visibility had a minimum of 0.64 and a median of 1.0, with median trailing rest of 0.32. The threshold remains 0.5 and the test is unchanged. An alternative considered was keeping the whole-clip metric and labelling 79 words low-quality.
