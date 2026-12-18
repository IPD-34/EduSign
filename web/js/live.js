// live.html: webcam -> Holistic -> raw (T, 75, 2) -> model.js, as demo/live_v2.py. The logic is in live_logic.js.
// Camera frames are only held in memory until Holistic has seen them; nothing is stored, downloaded or sent.
import * as ort from "onnxruntime-web";
import { createModel } from "./model.js";
import {
  MAX_BUFFER, WARMUP_FRAMES, Diagnostics, FrameQueue, Recording, State, answerLines, centerCrop, drain, nextState, selectCalibration,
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
const [video, canvas, statusLine, answerBox, countsLine, diagLine] = ["video", "canvas", "status", "answer", "counts", "diag"].map(element);
const context = canvas.getContext("2d");

const app = { state: State.IDLE, recording: null, queue: new FrameQueue(), diag: null, track: null, stopped: false, model: null, glosses: null, calibrations: null,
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
function draw() {
  const { crop } = app;
  context.fillStyle = "#000";
  context.fillRect(0, 0, canvas.width, canvas.height);
  if (!element("skeleton").checked) context.drawImage(video, crop.x, crop.y, crop.width, crop.height, 0, 0, canvas.width, canvas.height);
  const frame = app.recording?.latest;
  if (!element("skeleton").checked || !frame) return;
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
  const { recording, state } = app;
  if (!app.ready) say("Camera warming up...");
  else if (state === State.RECORDING) say(`RECORDING ${recording.captured}/${MAX_BUFFER}`, true);
  else if (state === State.PROCESSING) say(`Analysing... ${app.queue.length} frames left (${Math.floor((performance.now() - app.stoppedAt) / 1000)} s)`);
  else say("SPACE: start / stop");
  if (app.diag) diagLine.textContent = app.diag.line(app.track?.getSettings().frameRate);
  if (recording && (state === State.RECORDING || state === State.PROCESSING)) {
    countsLine.textContent = `frames recorded ${recording.captured}, processed ${recording.processed}, with a hand ${recording.handFrames()}`;
  }
}

// ---- recording
async function worker(recording) {
  let box = await app.spare;
  app.spare = newHolistic();                                              // the next recording's, ready in the background
  try {
    await drain(app.queue, {
      stopped: () => app.stopped,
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
    for (const pending of app.queue.items.splice(0)) (await pending).close();
    await box.holistic.close();
  }
}

function takeFrame(presentedFrames) {
  const { crop, recording } = app;
  app.queue.push(createImageBitmap(video, crop.x, crop.y, crop.width, crop.height));    // a copy of this frame, closed after use
  app.diag.onCallback(presentedFrames, true);
  if (recording.capture()) stop();
}

function start() {
  app.recording = new Recording();
  app.queue = new FrameQueue();
  app.diag = new Diagnostics();
  app.stopped = false;
  app.state = nextState(app.state, "space");
  answerBox.textContent = "";
  app.work = worker(app.recording).then(() => analyse(), (error) => fail(error));
}

function stop() {
  if (app.state !== State.RECORDING) return;
  app.state = nextState(app.state, "space");
  app.stopped = true;
  app.stoppedAt = performance.now();
}

async function analyse() {
  const { recording } = app;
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
    const tick = (now, metadata) => {
      video.requestVideoFrameCallback(tick);                            // first: a drawing error must not stop the camera loop
      draw();
      if (!app.ready) {
        app.warm += 1;
        if (app.warm >= WARMUP_FRAMES) app.ready = true;                 // the first camera frames are discarded
      } else if (app.state === State.RECORDING) {
        takeFrame(metadata?.presentedFrames);
      }
      refreshText();
    };
    video.requestVideoFrameCallback(tick);
  } catch (error) {
    say(`STOPPED: ${error.name}: ${error.message}`);
    element("camera").disabled = false;
  }
});

say(`press "Start camera"`);
setInterval(() => { if (app.ready) refreshText(); }, 200);           // the text does not depend on camera frames
