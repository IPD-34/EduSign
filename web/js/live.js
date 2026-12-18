// live.html: webcam -> Holistic -> raw (T, 75, 2) -> model.js, as demo/live_v2.py. The logic is in live_logic.js.
// Camera frames are only held in memory until Holistic has seen them; nothing is stored, downloaded or sent.
import * as ort from "onnxruntime-web";
import { createModel } from "./model.js";
import {
  FALLBACK_WARNING, MAX_BUFFER, WARMUP_FRAMES, Diagnostics, RecordingFlow, State, answerLines, capMessage, captureCause, capturePlan, centerCrop, drain, firstWorking,
  nextState,
  selectCalibration,
} from "./live_logic.js";

ort.env.wasm.wasmPaths = "/ort/";

// The same options as holistic_extract.js (live_v2.py uses the same make_holistic as the extraction). A test compares them.
const OPTIONS = {
  selfieMode: false,              // the camera image is not flipped
  modelComplexity: 1,
  smoothLandmarks: true,
  enableSegmentation: false,
  smoothSegmentation: true,
  refineFaceLandmarks: false,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
};

const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13],
  [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const POSE = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [15, 17], [15, 19], [15, 21],
  [16, 18], [16, 20], [16, 22], [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10]];
const PARTS = [[0, POSE, "#00c800"], [33, HAND, "#ff8c00"], [54, HAND, "#0078ff"]];   // pose, right hand, left hand

const element = (id) => document.getElementById(id);
const [video, canvas, statusLine, answerBox, countsLine, diagLine, warningLine, noticeLine, view] =
  ["video", "canvas", "status", "answer", "counts", "diag", "warning", "notice", "view"].map(element);
const context = canvas.getContext("2d");

const flow = new RecordingFlow({
  // MediaPipe starts here, at the stop, and not before: while recording the frames are only queued
  beginProcessing: (recording, queue) => { app.work = worker(recording, queue).then(() => analyse(), (error) => fail(error)); },
});
const app = { state: State.IDLE, diag: null, track: null, worker: null, path: "callback", note: "", recordingId: 0, stopTimer: null, model: null, glosses: null, calibrations: null,
  spare: null, warm: 0, ready: false, crop: null, stoppedAt: 0, shown: "" };

const say = (text, recording = false) => { statusLine.textContent = text; statusLine.className = recording ? "recording" : ""; };
const json = async (url) => (await fetch(url)).json();

// one fresh Holistic per recording, as live_v2.py: made in advance so SPACE starts at once
function newHolistic() {
  return (async () => {
    const holistic = new window.Holistic({ locateFile: (name) => `mediapipe/${name}` });
    holistic.setOptions(OPTIONS);
    const box = { holistic, latest: null };
    holistic.onResults((results) => { box.latest = results; });
    await holistic.initialize();
    return box;
  })();
}

async function load() {
  say("loading the model and MediaPipe...");
  const [onnx, words, d, m] = await Promise.all([
    fetch("models/stgcn_v1.onnx").then((r) => r.arrayBuffer()),
    fetch("models/gloss_list.txt").then((r) => r.text()),
    json("demo/calibration.json"),
    json("demo/calibration_mirror.json"),
  ]);
  app.glosses = words.split(/\r?\n/).filter((w) => w !== "");
  app.calibrations = { default: d, mirror: m };
  app.model = await createModel(onnx);
  app.spare = newHolistic();
  await app.spare;
}

// ---- drawing (display only: the model never sees the mirrored or the drawn picture)
// The camera picture is the <video> element itself (the browser plays it, so it stays smooth while this page is busy); this canvas lies
// on top and only holds the skeleton. Skeleton only: the video is hidden (class on #view) and the skeleton is drawn on black.
function draw() {
  context.clearRect(0, 0, canvas.width, canvas.height);
  const skeleton = element("skeleton").checked;
  view.classList.toggle("skeleton", skeleton);
  const frame = flow.recording?.latest;
  if (!skeleton || !frame) return;
  for (const [start, connections, colour] of PARTS) {
    const points = frame.slice(start, start + (start === 0 ? 33 : 21));
    if (!points.some(([x, y]) => x !== 0 || y !== 0)) continue;           // part not detected in this frame
    context.strokeStyle = colour;
    context.fillStyle = colour;
    context.lineWidth = 2;
    for (const [a, b] of connections) {
      context.beginPath();
      context.moveTo(points[a][0] * canvas.width, points[a][1] * canvas.height);
      context.lineTo(points[b][0] * canvas.width, points[b][1] * canvas.height);
      context.stroke();
    }
    if (start !== 0) for (const [x, y] of points) context.fillRect(x * canvas.width - 2, y * canvas.height - 2, 4, 4);
  }
}

function refreshText() {
  const { recording } = flow;
  const { state } = app;
  const now = performance.now();
  if (!app.ready) say("Camera warming up...");
  else if (state === State.RECORDING) say(`RECORDING ${app.diag.seconds(now).toFixed(1)} s, ${recording.captured}/${MAX_BUFFER} frames`, true);
  else if (state === State.PROCESSING) say(`Analysing... ${flow.queue.length} frames left (${Math.floor((now - app.stoppedAt) / 1000)} s)`);
  else say("SPACE: start / stop");
  if (app.diag) diagLine.textContent = app.diag.line(app.track?.getSettings().frameRate, now);
  if (recording && (state === State.RECORDING || state === State.PROCESSING)) {
    countsLine.textContent = `frames recorded ${recording.captured}, processed ${recording.processed}, with a hand ${recording.handFrames()}`;
  }
}

// ---- recording
async function worker(recording, queue) {
  let box = await app.spare;
  app.spare = newHolistic();                                              // the next recording's, ready in the background
  try {
    await drain(queue, {
      stopped: () => flow.stopped,
      wait: () => new Promise((resolve) => setTimeout(resolve, 5)),
      handle: async (pending) => {
        const bitmap = await pending;
        try {
          box.latest = null;
          const began = performance.now();
          await box.holistic.send({ image: bitmap });
          app.diag.onProcessed(performance.now() - began);
          if (!box.latest) throw new Error("no result for a frame");
          recording.addResult(box.latest);
        } finally {
          bitmap.close();
        }
      },
    });
  } finally {
    for (const pending of queue.items.splice(0)) (await pending).close();
    await box.holistic.close();
  }
}

// ---- capture in a worker thread (capture_worker.js); without it the callback path below, which drops frames while MediaPipe is busy
// a frame (or a promise of one) goes to the queue; a frame that is not taken is closed
function give(item) {
  const open = app.state === State.RECORDING || app.state === State.PROCESSING;
  const result = open ? flow.accept(item) : "dropped";
  if (result === "dropped") Promise.resolve(item).then((bitmap) => bitmap.close());
  return result;
}

function onWorkerMessage({ data }) {
  if (data.type === "error") {
    flow.finish();
    return fail(new Error(`camera worker: ${data.message}`));
  }
  if (data.id !== app.recordingId) return data.bitmap?.close();                    // a message of an earlier recording
  if (data.type === "frame") {
    const result = give(data.bitmap);
    if (result !== "dropped") app.diag.onWorkerFrame();
    if (result === "full") stop(true);                                             // the buffer is full
  } else if (data.type === "full") {
    stop(true);
  } else if (data.type === "stopped") {
    clearTimeout(app.stopTimer);
    flow.finish();                                                                 // every frame of the recording has arrived
  }
}

// Tries (a) the camera track transferred to the worker, then (b) the MediaStreamTrackProcessor readable stream made here and
// transferred to the worker, in that order (capturePlan / firstWorking). Resolves to { worker, path, note, cause }; worker is null for
// path (c), the callback fallback. cause is text only: the real error names and messages of the failed attempts.
async function startCaptureWorker(track) {
  const info = { mainTypeof: typeof MediaStreamTrackProcessor, workerTypeof: undefined, workerError: "", attempts: {} };
  const fallback = (worker) => {
    if (worker) worker.terminate();
    return { worker: null, path: "callback", note: "", cause: captureCause(info) };
  };
  let worker;
  try {
    worker = new Worker("js/capture_worker.js", { type: "module" });
  } catch (error) {
    info.workerError = `${error.name}: ${error.message}`;
    return fallback(null);
  }
  // the next message of the worker; a worker error or silence for `ms` is reported as a message too
  const next = (ms) => new Promise((resolve) => {
    const timer = setTimeout(() => resolve({ type: "timeout" }), ms);
    worker.onmessage = ({ data }) => { clearTimeout(timer); resolve(data); };
    worker.onerror = (event) => { clearTimeout(timer); resolve({ type: "worker-error", message: event.message || "the worker script could not be loaded or crashed" }); };
  });
  const ready = await next(5000);
  if (ready.type !== "ready") {
    info.workerError = ready.type === "timeout" ? "the worker did not start within 5 s" : ready.message;
    return fallback(worker);
  }
  info.workerTypeof = ready.processor;
  const plan = capturePlan({ workerHasProcessor: ready.processor === "function", mainHasProcessor: info.mainTypeof === "function" });
  const attempt = async (path) => {
    const result = { status: "failed", name: "Error", message: "" };
    info.attempts[path] = result;
    let clone;
    try {
      clone = track.clone();                                                       // the picture on the page keeps the original
      if (path === "track") {
        worker.postMessage({ type: "init", track: clone }, [clone]);
      } else {
        const { readable } = new MediaStreamTrackProcessor({ track: clone });
        worker.postMessage({ type: "init-readable", readable }, [readable]);
      }
    } catch (error) {
      if (clone) clone.stop();
      result.name = error.name;
      result.message = error.message;
      return false;
    }
    const reply = await next(5000);
    if (reply.type === "reading") {
      result.status = "ok";
      return true;
    }
    result.name = reply.type === "error" ? reply.name : reply.type === "timeout" ? "Timeout" : "WorkerError";
    result.message = reply.type === "timeout" ? "no frames from the worker within 5 s" : reply.message;
    return false;
  };
  const path = await firstWorking(plan, attempt);
  if (path === "callback") return fallback(worker);
  worker.onmessage = onWorkerMessage;
  worker.onerror = () => { flow.finish(); fail(new Error("the camera worker stopped")); };
  const failedA = info.attempts.track?.status === "failed" ? info.attempts.track : null;
  return { worker, path, note: failedA ? `(a) failed: ${failedA.name}: ${failedA.message}` : "", cause: "" };
}

function takeFrame(presentedFrames) {
  const { crop } = app;
  const result = give(createImageBitmap(video, crop.x, crop.y, crop.width, crop.height));   // a copy of this frame, closed after use
  app.diag.onCallback(presentedFrames, true);
  if (result === "full") stop(true);
}

function start() {
  flow.start();
  app.diag = new Diagnostics(app.path, app.note);
  app.diag.begin(performance.now());
  clearTimeout(app.stopTimer);
  app.recordingId += 1;
  noticeLine.textContent = "";
  if (app.worker) app.worker.postMessage({ type: "start", id: app.recordingId });
  app.state = nextState(app.state, "space");
  answerBox.textContent = "";
}

// full: the 234-frame cap ended the recording. MediaPipe starts here, on the queued frames, in order.
function stop(full = false) {
  if (app.state !== State.RECORDING) return;
  app.state = nextState(app.state, "space");
  app.stoppedAt = performance.now();
  app.diag.end(app.stoppedAt);
  noticeLine.textContent = full ? capMessage(app.track?.getSettings().frameRate) : "";
  if (app.worker) {
    app.worker.postMessage({ type: "stop" });                                      // answered by "stopped" after the last frame
    app.stopTimer = setTimeout(() => flow.finish(), 3000);
  } else {
    flow.finish();
  }
  flow.stop(full);
}

async function analyse() {
  const { recording } = flow;
  const mirror = element("mirror").checked;
  const calibration = selectCalibration(mirror, app.calibrations);
  const { raw, T } = recording.toRaw();
  const result = await app.model.recognise(raw, T, { mirror, calibration, glosses: app.glosses });
  answerBox.replaceChildren(...answerLines(result, calibration).map(({ text, kind }) => {
    const line = document.createElement("div");
    line.textContent = text;
    line.className = kind;
    return line;
  }));
  const seconds = ((performance.now() - app.stoppedAt) / 1000).toFixed(1);
  countsLine.textContent = `frames recorded ${recording.captured}, with a hand ${recording.handFrames()}` +
    ` (coverage ${(recording.handFrames() / Math.max(1, recording.processed)).toFixed(2)}), ${mirror ? "mirror averaging, " : ""}stop to answer ${seconds} s`;
  app.state = nextState(app.state, "done");
}

function fail(error) {
  app.state = nextState(app.state, "failed");
  for (const pending of flow.queue.items.splice(0)) Promise.resolve(pending).then((bitmap) => bitmap.close());   // frames nobody will process
  answerBox.textContent = `STOPPED: ${error.message || error}`;
}

document.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  event.preventDefault();                                                // not a click on a focused checkbox
  if (!app.ready || event.repeat) return;
  if (app.state === State.RECORDING) stop();
  else if (app.state === State.IDLE || app.state === State.RESULT) start();
});
document.addEventListener("keyup", (event) => { if (event.code === "Space") event.preventDefault(); });

// ---- camera
element("camera").addEventListener("click", async () => {
  element("camera").disabled = true;
  try {
    if (!app.model) await load();
    say("starting the camera...");
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    await video.play();
    app.crop = centerCrop(video.videoWidth, video.videoHeight);
    canvas.width = app.crop.width;
    canvas.height = app.crop.height;
    app.track = video.srcObject.getVideoTracks()[0];
    Object.assign(app, await startCaptureWorker(app.track));
    warningLine.replaceChildren(...(app.worker ? [] : [FALLBACK_WARNING, ...app.cause.split("\n")]).map((text) => {
      const line = document.createElement("div");
      line.textContent = text;
      return line;
    }));
    const tick = (now, metadata) => {
      video.requestVideoFrameCallback(tick);                            // first: an error must not stop the camera loop
      if (!app.ready) {
        app.warm += 1;
        if (app.warm >= WARMUP_FRAMES) app.ready = true;                 // the first camera frames are discarded
      } else if (app.state === State.RECORDING) {
        if (app.worker) app.diag.onCallback(metadata?.presentedFrames);               // display only: the worker supplies the frames
        else takeFrame(metadata?.presentedFrames);
      }
    };
    video.requestVideoFrameCallback(tick);
  } catch (error) {
    say(`STOPPED: ${error.name}: ${error.message}`);
    element("camera").disabled = false;
  }
});

say(`press "Start camera"`);
setInterval(() => { if (app.track) { draw(); refreshText(); } }, 100);   // a timer, not camera callbacks: the picture and the text do not depend on them
