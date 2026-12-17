// The ONNX model behind the decision rule of demo/live_v2.py. Works in a browser and in Node; the caller supplies the
// model (bytes or a URL), the calibration object and the word list. In a browser without a bundler the bare name
// "onnxruntime-web" needs an import map.
//
// The rule, from demo/live_v2.py:
//   :61-62, :128-129  no value of the hand points 33:75 is non-zero in any frame -> "no sign detected", no model call
//   :122              mirror: logits = (logits(original) + logits(mirrored)) / 2, before the softmax
//   :131              probs = softmax(logits / temperature)
//   :132              top 5 by descending probability
//   :254              confidence = probability of the first
//   :144              unsure = confidence < conf_threshold
// min_coverage (:143) applies only with --quality-gate, which is off by default, and is not used here.
import * as ort from "onnxruntime-web";
import { preprocess, preprocessMirrored } from "./preprocess.js";

const SHAPE = [2, 128, 27];
const SIZE = 2 * 128 * 27;
const POINTS = 75;
const HANDS_FROM = 33;

function hasHand(raw, T) {
  for (let t = 0; t < T; t++) {
    for (let i = 2 * (t * POINTS + HANDS_FROM); i < 2 * (t + 1) * POINTS; i++) {
      if (raw[i] !== 0) return true;
    }
  }
  return false;
}

function softmax(logits, temperature) {                 // float64
  const scaled = Float64Array.from(logits, (v) => v / temperature);
  let top = -Infinity;
  for (const v of scaled) if (v > top) top = v;
  let sum = 0;
  for (let i = 0; i < scaled.length; i++) {
    scaled[i] = Math.exp(scaled[i] - top);
    sum += scaled[i];
  }
  for (let i = 0; i < scaled.length; i++) scaled[i] /= sum;
  return scaled;
}

export async function createModel(onnxBytesOrUrl) {
  const source = onnxBytesOrUrl instanceof ArrayBuffer ? new Uint8Array(onnxBytesOrUrl) : onnxBytesOrUrl;
  const session = await ort.InferenceSession.create(source, { executionProviders: ["wasm"] });

  // input: batch * 2 * 128 * 27 numbers; resolves to a Float32Array of batch * classes logits
  async function logits(inputFloat32, batch) {
    if (!(inputFloat32 instanceof Float32Array) || inputFloat32.length !== batch * SIZE) {
      throw new RangeError(`expected a Float32Array of ${batch} * ${SIZE} numbers`);
    }
    const out = await session.run({ pose: new ort.Tensor("float32", inputFloat32, [batch, ...SHAPE]) });
    return out.logits.data;
  }

  // raw: (T, 75, 2) landmarks, as for preprocess. calibration: {temperature, conf_threshold}, or null as when
  // live_v2.py has no calibration file (temperature 1, never unsure). glosses: words in class order.
  async function recognise(raw, T, { mirror = false, calibration = null, glosses }) {
    if (!hasHand(raw, T)) {
      return { noSign: true, top5: [], confidence: null, unsure: false, logits: null };
    }
    let mean;
    if (mirror) {
      const pair = new Float32Array(2 * SIZE);
      pair.set(preprocess(raw, T), 0);
      pair.set(preprocessMirrored(raw, T), SIZE);
      const both = await logits(pair, 2);               // one batch of 2
      const classes = both.length / 2;
      mean = Float64Array.from({ length: classes }, (_, i) => (both[i] + both[classes + i]) / 2);
    } else {
      mean = Float64Array.from(await logits(preprocess(raw, T), 1));
    }
    if (mean.length !== glosses.length) throw new RangeError(`${glosses.length} words for ${mean.length} classes`);
    const probs = softmax(mean, calibration ? calibration.temperature : 1);
    const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, 5);
    const top5 = order.map((i) => ({ gloss: glosses[i], prob: probs[i] }));
    const confidence = top5[0].prob;
    const unsure = calibration ? confidence < calibration.conf_threshold : false;
    return { noSign: false, top5, confidence, unsure, logits: mean };
  }

  return { logits, recognise, release: () => session.release() };
}
