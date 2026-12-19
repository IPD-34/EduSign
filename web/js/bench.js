// bench.html: speed and size in this browser (see BENCHMARK.md). One page load = one report, as plain text on the page.
// Nothing is saved, downloaded or sent; no frame is stored or shown; the video name is not in the report.
import * as ort from "onnxruntime-web";
import { createModel } from "./model.js";
import { frameTimes } from "./mp4.js";
import { frameFromResults } from "./layout.js";
import { selectCalibration } from "./live_logic.js";
import { buildReport, requestedThreads, seededFloats, sizesFrom, sum, summary } from "./bench_stats.js";

ort.env.wasm.wasmPaths = "/ort/";
// Set before the first session is made (model.js makes it). Only 1, 2 and 4 are asked for; no value: onnxruntime-web chooses.
const threadsRequested = requestedThreads(location.search);
if (threadsRequested !== null) ort.env.wasm.numThreads = threadsRequested;

// The same options as holistic_extract.js and live.js (a test compares them).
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

const SIZE = 2 * 128 * 27;        // the model input of one clip
const WARMUP = 5;
const RUNS = 50;
const FRAMES = 60;                // timed frames after the first
const SEED = 42;

const element = (id) => document.getElementById(id);
const [fileInput, runButton, selectButton, statusLine, reportBox, video] = ["file", "run", "select", "status", "report", "video"].map(element);
const say = (text) => { statusLine.textContent = text; };
const json = async (url) => (await fetch(url)).json();
const timed = async (work) => {
  const began = performance.now();
  const value = await work();
  return { ms: performance.now() - began, value };
};
const once = (target, name) => new Promise((done, fail) => {
  const timer = setTimeout(() => fail(new Error(`no "${name}" event within 20 s`)), 20000);
  target.addEventListener(name, () => { clearTimeout(timer); done(); }, { once: true });
  target.addEventListener("error", () => { clearTimeout(timer); fail(new Error("the browser cannot play this video")); }, { once: true });
});

function sharedMemory() {
  try {
    return new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer instanceof SharedArrayBuffer;
  } catch {
    return false;
  }
}

async function run(file) {
  const d = {
    userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated: window.crossOriginIsolated === true,
    sharedArrayBuffer: typeof SharedArrayBuffer === "function", sharedMemory: sharedMemory(), threadsRequested,
  };
  d.threadsAvailable = d.crossOriginIsolated && d.sharedArrayBuffer && d.sharedMemory;

  say("reading the video...");
  const { count, starts, ends } = frameTimes(await file.arrayBuffer());
  d.frameCount = count;
  d.videoSeconds = ends[count - 1];
  const loaded = once(video, "loadeddata");
  const url = URL.createObjectURL(file);
  video.src = url;
  await loaded;

  say("fetching the model...");
  const fetched = await timed(async () => (await fetch("models/stgcn_v1.onnx")).arrayBuffer());
  d.fetchOnnx = fetched.ms;
  const [words, defaultCalibration, mirrorCalibration] = await Promise.all([
    fetch("models/gloss_list.txt").then((r) => r.text()), json("demo/calibration.json"), json("demo/calibration_mirror.json"),
  ]);
  const glosses = words.split(/\r?\n/).filter((w) => w !== "");
  const calibrations = { default: defaultCalibration, mirror: mirrorCalibration };

  say("loading the model into onnxruntime-web...");
  const loadedModel = await timed(() => createModel(fetched.value));
  const model = loadedModel.value;
  d.loadModel = loadedModel.ms;
  d.threadsUsed = ort.env.wasm.numThreads;

  for (const batch of [1, 2]) {
    say(`model inference, batch ${batch}...`);
    const input = seededFloats(batch * SIZE, SEED);
    for (let i = 0; i < WARMUP; i++) await model.logits(input, batch);
    const times = [];
    for (let i = 0; i < RUNS; i++) times.push((await timed(() => model.logits(input, batch))).ms);
    d[`batch${batch}`] = summary(times);
  }

  say("creating MediaPipe Holistic...");
  const created = await timed(async () => {
    const holistic = new window.Holistic({ locateFile: (name) => `mediapipe/${name}` });
    holistic.setOptions(OPTIONS);
    await holistic.initialize();
    return holistic;
  });
  const holistic = created.value;
  d.createHolistic = created.ms;
  let latest = null;
  holistic.onResults((results) => { latest = results; });

  // every frame of the video, one after another: frame 1 is the cold first frame, the next 60 are the per-frame figures;
  // the sum over all frames is the extraction. Only holistic.send is timed; the seeking is not (it is in the wall time).
  const raw = [];
  const sends = [];
  const wallBegan = performance.now();
  for (let i = 0; i < count; i++) {
    say(`MediaPipe, frame ${i + 1} of ${count}...`);
    const seeked = once(video, "seeked");
    video.currentTime = (starts[i] + ends[i]) / 2;       // the middle of frame i
    await seeked;
    latest = null;
    const sent = await timed(() => holistic.send({ image: video }));
    if (!latest) throw new Error(`no result for frame ${i}`);
    sends.push(sent.ms);
    raw.push(frameFromResults(latest));
  }
  d.extractWall = performance.now() - wallBegan;
  d.extractSend = sum(sends);
  d.firstFrame = sends[0];
  d.frames = summary(sends.slice(1, 1 + FRAMES));
  await holistic.close();
  video.removeAttribute("src");
  video.load();
  URL.revokeObjectURL(url);

  // frames ready -> the final answer: flatten, preprocess, model, softmax, top 5 (model.recognise), default then mirror
  const answered = {};
  for (const mode of ["default", "mirror"]) {
    say(`final answer, ${mode}...`);
    const begin = performance.now();
    const result = await model.recognise(Float64Array.from(raw.flat(2)), count, { mirror: mode === "mirror", calibration: selectCalibration(mode === "mirror", calibrations), glosses });
    answered[mode] = { ms: performance.now() - begin, noSign: result.noSign };
  }
  d.answerDefault = answered.default.ms;
  d.answerMirror = answered.mirror.ms;
  d.answerNote = answered.default.noSign || answered.mirror.noSign
    ? "No hand was detected in the picked video, so the model was not called: pick a video with a signer's hands in it; the two answer times are not meaningful."
    : "";
  await model.release();

  d.sizes = sizesFrom(performance.getEntriesByType("resource"), location.origin);
  return d;
}

fileInput.addEventListener("change", () => {
  runButton.disabled = !fileInput.files.length;
  say(fileInput.files.length ? "ready: click Run the benchmark" : "choose a video");
});
selectButton.addEventListener("click", () => window.getSelection().selectAllChildren(reportBox));
runButton.addEventListener("click", async () => {
  runButton.disabled = true;
  fileInput.disabled = true;
  reportBox.textContent = "";
  try {
    const data = await run(fileInput.files[0]);
    reportBox.textContent = buildReport(data);
    selectButton.disabled = false;
    say("done: click Select the report, then copy it (Ctrl+C)");
  } catch (error) {
    say(`STOPPED: ${error.name}: ${error.message}`);
  }
});
