// The logic of live.html without any browser API: recording buffer, state machine, the (T, 75, 2) raw array, the "no sign"
// rule, the centre crop and the answer lines. Behaviour of demo/live_v2.py; the layout is that of extract.html (layout.js).
import { frameFromResults, POINTS } from "./layout.js";

export const MAX_BUFFER = 234;            // live_v2.py MAX_BUFFER: the recording stops by itself at this many frames
export const WARMUP_FRAMES = 15;          // live_v2.py WARMUP_FRAMES: camera frames discarded once at start
export const ASPECT = 4 / 3;              // live_v2.py ASPECT: width / height of the crop the model gets
export const NO_SIGN = "no sign detected";
export const HANDS_FROM = 33;             // points 33:75 are the two hands

export const State = Object.freeze({ IDLE: "idle", RECORDING: "recording", PROCESSING: "processing", RESULT: "result" });

// Events: "space" (the key), "full" (the buffer is full), "done" (the answer is ready), "failed", "reset".
// idle and result both mean READY in live_v2.py: SPACE starts a recording. SPACE is ignored while processing.
export function nextState(state, event) {
  if (event === "reset") return State.IDLE;
  switch (state) {
    case State.IDLE:
    case State.RESULT:
      return event === "space" ? State.RECORDING : state;
    case State.RECORDING:
      return event === "space" || event === "full" ? State.PROCESSING : state;
    case State.PROCESSING:
      if (event === "done") return State.RESULT;
      return event === "failed" ? State.IDLE : state;
    default:
      throw new RangeError(`unknown state ${state}`);
  }
}

// Landmarks only, never an image. captured: camera frames taken in; frames: one (75, 2) per frame processed so far.
export class Recording {
  constructor() {
    this.captured = 0;
    this.frames = [];
  }

  // a camera frame was taken in; true when the buffer is full and the recording must stop (live_v2.py :296)
  capture() {
    this.captured += 1;
    return this.captured >= MAX_BUFFER;
  }

  // results: one Holistic result object (poseLandmarks, rightHandLandmarks, leftHandLandmarks); a part not detected stays zero
  addResult(results) {
    this.frames.push(frameFromResults(results));
  }

  get processed() {
    return this.frames.length;
  }

  get latest() {
    return this.frames.length ? this.frames[this.frames.length - 1] : null;
  }

  // the (T, 75, 2) array as one flat Float64Array, the input of preprocess() and createModel().recognise()
  toRaw() {
    const T = this.frames.length;
    const raw = new Float64Array(T * POINTS * 2);
    this.frames.forEach((frame, t) => frame.forEach(([x, y], i) => {
      raw[2 * (t * POINTS + i)] = x;
      raw[2 * (t * POINTS + i) + 1] = y;
    }));
    return { raw, T };
  }

  handFrames() {
    return this.frames.filter(frameHasHand).length;
  }

  hasHand() {
    return this.frames.some(frameHasHand);
  }
}

export const frameHasHand = (frame) => frame.slice(HANDS_FROM).some(([x, y]) => x !== 0 || y !== 0);

// live_v2.py has_hand: no non-zero value in the hand points of any frame (also true for no frames) -> no sign
export const noSign = (recording) => !recording.hasHand();

export function selectCalibration(mirror, calibrations) {
  return mirror ? calibrations.mirror : calibrations.default;
}

// Python's round(): halves go to the even number
const roundHalfEven = (x) => {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
};

// live_v2.py center_crop: the largest centred ASPECT region of the frame, as {x, y, width, height}
export function centerCrop(width, height) {
  const cropWidth = roundHalfEven(height * ASPECT);
  if (width > cropWidth) return { x: Math.floor((width - cropWidth) / 2), y: 0, width: cropWidth, height };
  const cropHeight = roundHalfEven(width / ASPECT);
  if (height > cropHeight) return { x: 0, y: Math.floor((height - cropHeight) / 2), width, height: cropHeight };
  return { x: 0, y: 0, width, height };
}

// live_v2.py answer_lines (without the quality gate): [{ text, kind }], kind: nosign | unsure | top1 | other
export function answerLines(result, calibration) {
  if (result.noSign) return [{ text: NO_SIGN, kind: "nosign" }];
  const unsure = result.confidence < calibration.conf_threshold;
  const lines = unsure ? [{ text: "Unsure", kind: "unsure" }] : [];
  result.top5.forEach(({ gloss, prob }, i) => {
    lines.push({ text: `${i + 1}. ${gloss}  ${(100 * prob).toFixed(0)}%`, kind: i === 0 && !unsure ? "top1" : "other" });
  });
  return lines;
}

// ---- the frame queue, as live_v2.py: every camera frame goes in, one worker takes them out in order
export class FrameQueue {
  constructor() {
    this.items = [];
  }

  push(item) {
    this.items.push(item);
  }

  shift() {
    return this.items.shift();
  }

  get length() {
    return this.items.length;
  }
}

// Takes items out of the queue one after another, in order, and hands each to handle() exactly once. Returns when stopped()
// is true and the queue is empty (so after the stop the backlog is processed to the end). wait() is a short pause.
export async function drain(queue, { stopped, handle, wait }) {
  for (;;) {
    if (!queue.length) {
      if (stopped()) return;
      await wait();
      continue;
    }
    await handle(queue.shift());
  }
}

// Counts for the status line: no images. Missed frames are camera frames the browser presented between two callbacks
// (metadata.presentedFrames of requestVideoFrameCallback), that is frames the page never got a callback for.
export class Diagnostics {
  constructor() {
    this.callbacks = 0;
    this.captured = 0;
    this.missed = 0;
    this.handed = 0;
    this.msTotal = 0;
    this.msMax = 0;
    this.lastPresented = null;
  }

  // one callback while recording; captured: whether the frame was put in the queue
  onCallback(presentedFrames, captured) {
    this.callbacks += 1;
    if (captured) this.captured += 1;
    if (Number.isFinite(presentedFrames) && this.lastPresented !== null && presentedFrames > this.lastPresented + 1) {
      this.missed += presentedFrames - this.lastPresented - 1;
    }
    if (Number.isFinite(presentedFrames)) this.lastPresented = presentedFrames;
  }

  onProcessed(milliseconds) {
    this.handed += 1;
    this.msTotal += milliseconds;
    this.msMax = Math.max(this.msMax, milliseconds);
  }

  get skipped() {
    return this.callbacks - this.captured;
  }

  line(trackFrameRate) {
    const fps = Number.isFinite(trackFrameRate) ? `${trackFrameRate.toFixed(1)} fps` : "not reported";
    const mean = this.handed ? (this.msTotal / this.handed).toFixed(0) : "-";
    return `camera track ${fps} | callbacks ${this.callbacks} | frames queued ${this.captured}, skipped by the page ${this.skipped}, ` +
      `missed between callbacks ${this.missed} | handed to MediaPipe ${this.handed} | MediaPipe per frame mean ${mean} ms, max ${this.handed ? this.msMax.toFixed(0) : "-"} ms`;
  }
}
