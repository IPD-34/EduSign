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

// ---- capture off the main thread (capture_worker.js)
export const FALLBACK_WARNING = "This browser cannot read camera frames in a worker thread. Frames are taken by callbacks " +
  "and WILL BE DROPPED while MediaPipe is busy: the recording has fewer frames than the camera delivers, unlike demo/live_v2.py.";

// The ways to get camera frames, in the order they are tried:
//   "track"    (a) the camera track is transferred to the worker, which makes the MediaStreamTrackProcessor (needs it in the worker)
//   "readable" (b) the page makes the MediaStreamTrackProcessor and transfers its `readable` stream to the worker (needs it on the page)
//   "callback" (c) requestVideoFrameCallback on the page: frames are dropped while MediaPipe is busy
export const CAPTURE_LABEL = { track: "(a)", readable: "(b)", callback: "(c)" };

export function capturePlan({ workerHasProcessor, mainHasProcessor }) {
  const plan = [];
  if (workerHasProcessor === true) plan.push("track");
  if (mainHasProcessor === true) plan.push("readable");
  plan.push("callback");
  return plan;
}

// Tries the paths of the plan in order with tryPath(path) -> Promise<true | false>; the first that returns exactly true wins.
// "callback" is never tried: it is what is left when every other path failed.
export async function firstWorking(plan, tryPath) {
  for (const path of plan) {
    if (path === "callback") break;
    if (await tryPath(path) === true) return path;
  }
  return "callback";
}

// Why the worker paths were not used: text only. info = { mainTypeof, workerTypeof, workerError, attempts: { track, readable } }
// where an attempt is { status: "ok" | "failed", name, message }; no attempt means it was not tried.
export function captureCause({ mainTypeof, workerTypeof, workerError, attempts = {} }) {
  const lines = [`MediaStreamTrackProcessor: on the page ${mainTypeof}, in the worker ${workerTypeof ?? "unknown (the worker did not start)"}`];
  if (workerError) lines.push(`worker: ${workerError}`);
  const describe = (path, label, needs) => {
    const attempt = attempts[path];
    if (!attempt) return `${label}: not tried, ${needs}`;
    return attempt.status === "ok" ? `${label}: worked` : `${label}: failed, ${attempt.name}: ${attempt.message}`;
  };
  lines.push(describe("track", "(a) camera track transferred to the worker", "MediaStreamTrackProcessor is not defined in the worker"));
  lines.push(describe("readable", "(b) processor stream transferred to the worker", "MediaStreamTrackProcessor is not defined on the page"));
  return lines.join("\n");
}

// Inside the worker: which camera frames become part of the recording. Frames before start() and after stop() are dropped;
// the frame that makes `cap` is sent and ends the recording (live_v2.py: the buffer is full at MAX_BUFFER).
export class CaptureGate {
  constructor(cap = MAX_BUFFER) {
    this.cap = cap;
    this.recording = false;
    this.sent = 0;
  }

  start() {
    this.recording = true;
    this.sent = 0;
  }

  stop() {
    this.recording = false;
  }

  // one camera frame arrived: { send, full }
  onFrame() {
    if (!this.recording) return { send: false, full: false };
    this.sent += 1;
    const full = this.sent >= this.cap;
    if (full) this.recording = false;
    return { send: true, full };
  }
}

// Counts for the status line: no images. mode: "track" or "readable" (frames come from capture_worker.js) or "callback" (the fallback).
// Missed frames are camera frames the browser presented between two requestVideoFrameCallback calls (metadata.presentedFrames):
// frames the page never got a callback for. In worker mode they are display frames only; the recording does not depend on them.
export class Diagnostics {
  constructor(mode = "callback", note = "") {
    this.mode = mode;
    this.note = note;                // text only, e.g. why path (a) failed before (b) worked
    this.callbacks = 0;
    this.captured = 0;
    this.workerFrames = 0;
    this.missed = 0;
    this.handed = 0;
    this.msTotal = 0;
    this.msMax = 0;
    this.lastPresented = null;
    this.beganAt = null;             // performance.now() values given by the page: SPACE to start, SPACE (or the cap) to stop
    this.endedAt = null;
  }

  begin(now) { this.beganAt = now; }

  end(now) { this.endedAt = now; }

  // seconds of the recording so far, or its length once it has stopped; null before it began
  seconds(now) {
    return this.beganAt === null ? null : ((this.endedAt ?? now) - this.beganAt) / 1000;
  }

  // one display callback while recording; captured: whether the frame was put in the queue (callback mode only)
  onCallback(presentedFrames, captured = false) {
    this.callbacks += 1;
    if (captured) this.captured += 1;
    if (Number.isFinite(presentedFrames) && this.lastPresented !== null && presentedFrames > this.lastPresented + 1) {
      this.missed += presentedFrames - this.lastPresented - 1;
    }
    if (Number.isFinite(presentedFrames)) this.lastPresented = presentedFrames;
  }

  // a frame arrived from the worker and was put in the queue
  onWorkerFrame() {
    this.workerFrames += 1;
    this.captured += 1;
  }

  onProcessed(milliseconds) {
    this.handed += 1;
    this.msTotal += milliseconds;
    this.msMax = Math.max(this.msMax, milliseconds);
  }

  get skipped() {
    return this.mode === "callback" ? this.callbacks - this.captured : 0;
  }

  line(trackFrameRate, now = undefined) {
    const seconds = now === undefined ? null : this.seconds(now);
    const duration = seconds === null ? "" : ` | recording ${seconds.toFixed(1)} s`;
    const fps = Number.isFinite(trackFrameRate) ? `${trackFrameRate.toFixed(1)} fps` : "not reported";
    const mean = this.handed ? (this.msTotal / this.handed).toFixed(0) : "-";
    const mediapipe = `handed to MediaPipe ${this.handed} | MediaPipe per frame mean ${mean} ms, max ${this.handed ? this.msMax.toFixed(0) : "-"} ms`;
    if (this.mode !== "callback") {
      const way = this.mode === "track" ? "(a): camera track transferred to a worker thread" : "(b): MediaStreamTrackProcessor stream transferred to a worker thread";
      return `capture path ${way} | camera track ${fps} | frames from the worker ${this.workerFrames}, queued ${this.captured} | ` +
        `display callbacks ${this.callbacks}, missed between callbacks ${this.missed} (display only) | ${mediapipe}${duration}${this.note ? ` | ${this.note}` : ""}`;
    }
    return `capture path (c): callbacks (frames are dropped while MediaPipe is busy) | camera track ${fps} | callbacks ${this.callbacks} | ` +
      `frames queued ${this.captured}, skipped by the page ${this.skipped}, missed between callbacks ${this.missed} | ${mediapipe}${duration}${this.note ? ` | ${this.note}` : ""}`;
  }
}

// ---- the order of a recording: frames are only queued while recording; MediaPipe starts after the stop
// The page's wiring around it (bitmaps, Holistic) is in live.js. beginProcessing(recording, queue) is called exactly once per
// recording, at the stop; before that nothing is processed. Frames that are still arriving after the stop (the worker's last ones)
// go to the same queue until finish() says every frame has arrived.
export class RecordingFlow {
  constructor({ beginProcessing }) {
    this.beginProcessing = beginProcessing;
    this.recording = null;
    this.queue = new FrameQueue();
    this.stopped = false;            // every frame of the recording has arrived: the drain may end when the queue is empty
    this.recordingEnded = true;      // the stop was pressed (or the cap was reached)
    this.capped = false;
  }

  start() {
    this.recording = new Recording();
    this.queue = new FrameQueue();
    this.stopped = false;
    this.recordingEnded = false;
    this.capped = false;
  }

  // a frame (a bitmap or a promise of one) from the capture. "dropped": not taken, the caller must close it.
  // "queued": taken. "full": taken, and it was the 234th: the recording must stop now (the caller calls stop(true)).
  accept(item) {
    if (!this.recording || this.stopped) return "dropped";
    this.queue.push(item);
    const full = this.recording.capture();
    return full && !this.recordingEnded ? "full" : "queued";             // the caller then calls stop(true)
  }

  // false when there is no running recording; otherwise MediaPipe starts on what is queued
  stop(full = false) {
    if (!this.recording || this.recordingEnded) return false;
    this.recordingEnded = true;
    this.capped = full;
    this.beginProcessing(this.recording, this.queue);
    return true;
  }

  finish() {
    this.stopped = true;
  }
}

// shown when the 234-frame cap ended the recording: "recording full, about 7.8 s at 30 fps: stopped"
export function capMessage(fps, cap = MAX_BUFFER) {
  if (!Number.isFinite(fps) || fps <= 0) return `recording full (${cap} frames): stopped`;
  return `recording full, about ${(cap / fps).toFixed(1)} s at ${Math.round(fps)} fps: stopped`;
}

// ---- releasing what a mounted page holds (camera tracks, worker, MediaPipe, model, listeners, bitmaps)
// Steps are added as the resources are made and run once, by dispose(), in ascending `order` (the order of adding within one order).
// A step that is added after dispose() has run is run at once, so a resource that arrives late (a camera that was being asked for)
// is released too. dispose() twice returns the same promise. A step that throws does not stop the others; its message is kept in `failures`.
export class Lifecycle {
  constructor() {
    this.steps = [];
    this.disposed = false;
    this.promise = null;
    this.failures = [];
  }

  add(step, order = 0) {
    if (this.disposed) return this.run(step);
    this.steps.push({ step, order });
    return undefined;
  }

  async run(step) {
    try {
      await step();
    } catch (error) {
      this.failures.push(String(error && error.message || error));
    }
  }

  dispose() {
    if (this.promise) return this.promise;
    this.disposed = true;
    const steps = this.steps.splice(0).map((s, i) => ({ ...s, i })).sort((a, b) => a.order - b.order || a.i - b.i);
    this.promise = (async () => {
      for (const { step } of steps) await this.run(step);
    })();
    return this.promise;
  }
}

// ---- plain words for the user: errors, missing browser features, buttons, status

// What went wrong and one thing to do about it. stage: where it happened ("camera", "model", "mediapipe", anything else).
// Only the error's name is used (a camera error name such as NotAllowedError); its message text is never shown.
export function describeFailure(stage, error) {
  const name = String((error && error.name) || "Error");
  if (stage === "camera") {
    if (name === "NotAllowedError" || name === "SecurityError") {
      return { kind: "permission", message: "The camera is blocked: this page was not allowed to use it.",
        action: "Allow the camera for this page (the camera icon in the address bar), then click Start camera." };
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return { kind: "no-camera", message: "No camera was found.", action: "Connect a camera, then click Start camera." };
    }
    if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
      return { kind: "in-use", message: "The camera could not be started: another app or tab may be using it.",
        action: "Close the other app or tab that uses the camera, then click Start camera." };
    }
  } else if (stage === "model") {
    return { kind: "model", message: "The sign recognition model could not be loaded.",
      action: "Check that the local server is still running, then click Start camera to try again." };
  } else if (stage === "mediapipe") {
    return { kind: "mediapipe", message: "Hand tracking could not be loaded.",
      action: "Reload the page (Ctrl+Shift+R) and click Start camera again." };
  }
  return { kind: "other", message: `Something went wrong (${name}).`, action: "Reload the page and try again." };
}

// env: { getUserMedia, webAssembly, worker } as booleans; returns the names of what is missing
export function missingFeatures({ getUserMedia, webAssembly, worker } = {}) {
  const missing = [];
  if (getUserMedia !== true) missing.push("camera access (getUserMedia)");
  if (webAssembly !== true) missing.push("WebAssembly");
  if (worker !== true) missing.push("Web Workers");
  return missing;
}

export function describeMissing(missing) {
  return { kind: "features", message: `This browser cannot run this page: it lacks ${missing.join(", ")}.`,
    action: "Open this page in a current version of Chrome or Edge." };
}

// the three buttons. canStart: Start camera may be clicked (not yet started, nothing missing); ready: camera, hand tracking and
// model are ready; hasOutput: there is an answer, a count or an error to clear.
export function controlStates({ canStart, ready, state, hasOutput }) {
  const busy = state === State.RECORDING || state === State.PROCESSING;
  return {
    start: { disabled: canStart !== true },
    record: { label: state === State.RECORDING ? "Stop" : "Record", disabled: ready !== true || state === State.PROCESSING },
    clear: { disabled: busy || hasOutput !== true },
  };
}

// the short line that screen readers announce: it changes only when the state does (the running seconds are in the progress line)
export function statusText({ ready, state }) {
  if (!ready) return "Warming up the camera...";
  if (state === State.RECORDING) return "Recording";
  if (state === State.PROCESSING) return "Analysing";
  return "Ready: press Record or SPACE";
}
