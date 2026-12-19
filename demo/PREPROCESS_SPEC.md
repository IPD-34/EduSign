# Preprocessing in front of the ST-GCN (reference for the browser port)

Reference code: `demo/preprocess_np.py` (numpy only). Test vectors: `demo/preprocess_fixture.json` (synthetic).
The Python original is `dataset_local.preprocess`; the mirror step is `mirror_tta.mirror`.

## Input

- Array `(T, 75, 2)`, float64, T >= 1 frames, last axis (x, y). z and visibility are not used.
- Point indices: pose 0:33 (MediaPipe Pose numbering), right hand 33:54, left hand 54:75. "33:54" means 33 up to 53.
  The hands are MediaPipe Holistic's `right_hand_landmarks` and `left_hand_landmarks`, in their 21-joint order.
- x is divided by the image width, y by the image height (MediaPipe normalised coordinates). Values may lie outside [0, 1].
- An undetected part (the whole pose, or a whole hand) is all zeros in that frame.
- The full extraction has 543 points per frame; 75:543 is the face and is never used.
- The camera image given to MediaPipe is NOT flipped. Only the on-screen preview is mirrored.

## Gate (live recognition only, before preprocessing)

If every value of points 33:75 is zero in every frame (no hand at all), the answer is "no sign detected" and the model is not run.
`preprocess` itself has no such gate.

## Steps

1. Length. Let T be the number of recorded frames.
2. If T > 128, drop frames:
   `increment = 128 / T; total = 0; kept = []; for i in 0..T-1: total += increment; if total > len(kept): kept.append(i)`,
   then keep at most the first 128 of `kept`. Use 64-bit floats and add in exactly this order. No interpolation.
3. If T < 128, append (128 - T) all-zero frames at the END. This happens BEFORE normalisation, so the zero frames enter step 4.
4. Shoulder normalisation, over all 128 frames (padded and undetected frames included), with A = point 11 and B = point 12:
   - centre = (1/128) * sum over frames of (B + A) / 2        (a 2-vector)
   - d = (1/128) * sum over frames of sqrt((Ax - Bx)^2 + (Ay - By)^2)
   - if d != 0: every point p of every frame becomes (p - centre) * (1 / d); x and y use the same d.
   - if d == 0: nothing is changed (no centring either).
   Undetected points and padded frames are NOT kept at zero: when d != 0 they become -centre / d.
5. Select 27 points, in this order:
   - model 0..6, pose:        raw 0, 2, 5, 11, 12, 13, 14
   - model 7..16, LEFT hand:  raw 54, 58, 59, 62, 63, 66, 67, 70, 71, 74
   - model 17..26, RIGHT hand: raw 33, 37, 38, 41, 42, 45, 46, 49, 50, 53
   (hand joints 0, 4, 5, 8, 9, 12, 13, 16, 17, 20 of each hand). Note that the left hand comes first here, although it comes second in the input.
6. Reorder axes from (frame, point, xy) to (xy, frame, point).

## Output

`(2, 128, 27)`: channel 0 = x, channel 1 = y. float32 for ONNX (compute in float64, cast at the end); the PyTorch reference uses float64.
ONNX model: input `pose` `(batch, 2, 128, 27)` float32, output `logits` `(batch, classes)` float32.

## Mirror step (only for mirror averaging, "V2")

Applied to the RAW input, before step 1:

1. A point is detected if x != 0 or y != 0.
2. Detected points: x -> 1 - x. Undetected points: x stays 0. y is unchanged.
3. Swap the pose points 2 and 5, 11 and 12, 13 and 14. No other pose points are swapped.
4. Swap the whole hands: points 33:54 <-> 54:75, joint order unchanged.

V2 logits = (logits of the original input + logits of the mirrored input) / 2, averaged before the softmax.

## Edge cases

- Zero points: treated as ordinary values by steps 3 to 6; only the mirror step and the live gate look for zeros.
- No hands in any frame: live answers "no sign detected"; `preprocess` still returns a tensor if the pose is there.
- No shoulders in any frame: d = 0, so the values are passed through unchanged.
- Shoulders missing in some frames: those zeros pull the centre towards (0, 0) and are part of d.
- T < 128: centre and d are averages that include the padded frames, so both shrink as T gets smaller and the values grow.
- T = 1: one real frame and 127 zero frames. centre = (its shoulder midpoint) / 128 and d = (its shoulder distance) / 128.
- T > 128: no padding; only the kept frames enter step 4.
- T = 128: neither step 2 nor step 3.

## To test in week 10: Python MediaPipe against browser MediaPipe

Nothing here has been checked in a browser.

- Which API and model: Python uses legacy Holistic (default model complexity, static_image_mode off, detection confidence 0.5,
  default tracking confidence). A browser Holistic may be a different model or API with different accuracy.
- Coordinate range: normalised by width and height as above, or pixels; values outside [0, 1].
- Aspect ratio and orientation: x and y are normalised separately, so a portrait or differently cropped video changes the shapes.
- Undetected parts: the browser may return an empty list or null. They must be written as zeros, never skipped or carried over.
- Left and right: whether "left hand" means the signer's left in both, and the same pose indices for left and right.
- Video flip: the model must get the unflipped camera frames, even if the preview is mirrored by CSS or canvas.
- Frame rate and dropped frames: they set T, and T changes the result through steps 2 to 4. Python processes every recorded frame.
- Tracker state: Python starts a new tracker for each recording.
- Recording length cap: the live script stops at a fixed number of frames (MAX_BUFFER in `live_v2.py`); decide the browser's rule.
- Numbers: the step 2 accumulation and the step 4 sums in 64-bit floats; compare tensors with a small tolerance.
