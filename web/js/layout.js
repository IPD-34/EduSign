// One MediaPipe Holistic result -> one frame (75, 2) in the layout of demo/PREPROCESS_SPEC.md, by the rule of
// extract_poses.extract_frame: pose 0:33, right hand 33:54, left hand 54:75, normalised x and y only; a part that
// was not detected stays zero. The face is not kept.
export const POINTS = 75;
export const PARTS = [["poseLandmarks", 0, 33], ["rightHandLandmarks", 33, 21], ["leftHandLandmarks", 54, 21]];

export function frameFromResults(results) {
  const frame = Array.from({ length: POINTS }, () => [0, 0]);
  for (const [name, start, count] of PARTS) {
    const landmarks = results[name];
    if (!landmarks) continue;
    for (let i = 0; i < count; i++) frame[start + i] = [landmarks[i].x, landmarks[i].y];
  }
  return frame;
}
