// Preprocessing in front of the ST-GCN: the JavaScript port of demo/preprocess_np.py (see demo/PREPROCESS_SPEC.md).
// raw: Float32Array or Float64Array of length T*75*2, row-major (T, 75, 2): pose 0:33, right hand 33:54,
// left hand 54:75, (x, y), undetected points are zeros.
// Returns a Float32Array of length 2*128*27, row-major (2, 128, 27). Arithmetic is float64; the cast is at the end.

export const MAX_FRAMES = 128;
export const POINTS = 75;
export const RIGHT_HAND_START = 33;
export const LEFT_HAND_START = 54;
export const HAND_SIZE = 21;
export const SHOULDER_A = 11;
export const SHOULDER_B = 12;
export const HAND_JOINTS = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20];
export const KEPT_POSE = [0, 2, 5, 11, 12, 13, 14];
export const KEPT = [                                   // the 27 model keypoints: pose, LEFT hand, RIGHT hand
  ...KEPT_POSE,
  ...HAND_JOINTS.map((j) => LEFT_HAND_START + j),
  ...HAND_JOINTS.map((j) => RIGHT_HAND_START + j),
];
export const MIRROR_POSE_PAIRS = [[2, 5], [11, 12], [13, 14]];

const FRAME = POINTS * 2;                               // numbers per frame

function checkInput(raw, T) {
  if (!Number.isInteger(T) || T < 0 || raw.length !== T * FRAME) {
    throw new RangeError(`expected ${T} * ${POINTS} * 2 numbers, got ${raw.length}`);
  }
}

// x -> 1 - x on detected points, pose pairs swapped, whole hands swapped; returns a new Float64Array
function mirror(raw, T) {
  const out = Float64Array.from(raw);
  const swap = (a, b) => {                              // two points of one frame, by offset
    for (let k = 0; k < 2; k++) {
      const kept = out[a + k];
      out[a + k] = out[b + k];
      out[b + k] = kept;
    }
  };
  for (let t = 0; t < T; t++) {
    const base = t * FRAME;
    for (let p = 0; p < POINTS; p++) {
      const i = base + 2 * p;
      out[i] = out[i] !== 0 || out[i + 1] !== 0 ? 1 - out[i] : 0;
    }
    for (const [a, b] of MIRROR_POSE_PAIRS) swap(base + 2 * a, base + 2 * b);
    for (let j = 0; j < HAND_SIZE; j++) swap(base + 2 * (RIGHT_HAND_START + j), base + 2 * (LEFT_HAND_START + j));
  }
  return out;
}

// indices of the frames kept from a clip longer than MAX_FRAMES; the order of the additions matters
export function framesKept(length) {
  const increment = Math.min(MAX_FRAMES / length, 1);
  let total = 0;
  const kept = [];
  for (let i = 0; i < length; i++) {
    total += increment;
    if (total > kept.length) kept.push(i);
  }
  return kept.slice(0, MAX_FRAMES);
}

export function preprocess(raw, T) {
  checkInput(raw, T);
  const indices = T > MAX_FRAMES ? framesKept(T) : Array.from({ length: T }, (_, i) => i);
  const frames = T < MAX_FRAMES ? MAX_FRAMES : indices.length;
  const a = new Float64Array(frames * FRAME);           // zero frames at the end, BEFORE normalisation
  indices.forEach((source, t) => {
    for (let i = 0; i < FRAME; i++) a[t * FRAME + i] = raw[source * FRAME + i];
  });

  let sumX = 0;
  let sumY = 0;
  let sumDist = 0;
  for (let t = 0; t < frames; t++) {
    const first = t * FRAME + 2 * SHOULDER_A;
    const second = t * FRAME + 2 * SHOULDER_B;
    sumX += (a[second] + a[first]) / 2;
    sumY += (a[second + 1] + a[first + 1]) / 2;
    const dx = a[first] - a[second];
    const dy = a[first + 1] - a[second + 1];
    sumDist += Math.sqrt(dx * dx + dy * dy);
  }
  const centreX = sumX / frames;
  const centreY = sumY / frames;
  const meanDist = sumDist / frames;
  if (meanDist !== 0) {                                 // otherwise neither centred nor scaled
    const scale = 1 / meanDist;
    for (let i = 0; i < a.length; i += 2) {
      a[i] = (a[i] - centreX) * scale;
      a[i + 1] = (a[i + 1] - centreY) * scale;
    }
  }

  const V = KEPT.length;
  const out = new Float32Array(2 * frames * V);
  for (let c = 0; c < 2; c++) {
    for (let t = 0; t < frames; t++) {
      for (let k = 0; k < V; k++) out[(c * frames + t) * V + k] = a[t * FRAME + 2 * KEPT[k] + c];
    }
  }
  return out;
}

export function preprocessMirrored(raw, T) {
  checkInput(raw, T);
  return preprocess(mirror(raw, T), T);
}
