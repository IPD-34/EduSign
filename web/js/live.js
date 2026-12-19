// Sign to text: webcam -> Holistic -> raw (T, 75, 2) -> model.js, as demo/live_v2.py. The logic is in live_logic.js.
// mountSignToText(container, options) puts the page in `container` and returns { destroy() }; live.html and app.html both use it.
// Camera frames are only held in memory until Holistic has seen them; nothing is stored, downloaded or sent.
import * as ort from "onnxruntime-web";
import { createModel } from "./model.js";
import {
  FALLBACK_WARNING, MAX_BUFFER, WARMUP_FRAMES, Diagnostics, Lifecycle, RecordingFlow, State, answerLines, capMessage, captureCause, capturePlan,
  centerCrop, controlStates, describeFailure, describeMissing, drain, firstWorking, missingFeatures, nextState, selectCalibration, statusText,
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

// the order in which destroy() releases things (Lifecycle): first what feeds frames in, last the page itself
const FEED = 10;                  // listeners, timers, camera tracks, capture worker
const QUEUE = 20;                 // queued bitmaps, and waiting for the recording that is being analysed
const MEDIAPIPE = 30;
const MODEL = 40;
const DOM = 50;

// the markup of the page; classes only (a host page may hold other things), no inline styles or handlers (the CSP)
function build(container) {
  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const check = (label, text) => {
    const input = make("input");
    input.type = "checkbox";
    const wrapper = make("label");
    wrapper.append(input, ` ${text}`);
    return { input, wrapper };
  };
  const root = make("div", "sign-to-text");
  const intro = make("p");
  const space = () => make("strong", "", "SPACE");
  intro.append("Everything runs in this browser. The camera picture is never stored, saved or sent anywhere: only the landmark numbers " +
    "of the current recording are kept in memory. Press ", space(), " to start recording and ", space(), " again to stop. Keep this tab visible.");
  const mirror = check("mirror", "mirror averaging (uses the mirror calibration)");
  const skeleton = check("skeleton", "skeleton only (hide the camera picture)");
  const options = make("p");
  options.append(mirror.wrapper, skeleton.wrapper);
  const button = (text, label) => {
    const node = make("button", "", text);
    node.type = "button";
    node.setAttribute("aria-label", label);
    return node;
  };
  const camera = button("Start camera", "Start camera");
  const record = button("Record", "Record or stop recording (the same as SPACE)");
  const clear = button("Clear result", "Clear result");
  const buttons = make("p", "stt-buttons");
  buttons.append(camera, record, clear);
  const tip = make("p", "stt-tip", "Press Record just before you sign and Stop just after: 2 to 3 seconds works best.");
  const view = make("div", "stt-view");
  view.setAttribute("role", "group");
  view.setAttribute("aria-label", "Camera picture");
  const video = make("video");
  video.muted = true;
  video.playsInline = true;
  video.setAttribute("aria-label", "Camera picture");
  const canvas = make("canvas");
  canvas.width = 640;
  canvas.height = 480;
  canvas.setAttribute("aria-hidden", "true");
  view.append(video, canvas);
  const live = (node, role) => {                                  // announced by screen readers when its text changes
    node.setAttribute("role", role);
    node.setAttribute("aria-live", role === "alert" ? "assertive" : "polite");
    return node;
  };
  const ui = {
    root, mirror: mirror.input, skeleton: skeleton.input, camera, record, clear, view, video, canvas,
    notice: make("p", "stt-notice"), warning: make("p", "stt-warning"), error: live(make("p", "stt-error"), "alert"),
    status: live(make("pre", "stt-status", "Press Start camera"), "status"), progress: make("pre", "stt-progress"),
    answer: live(make("pre", "stt-answer"), "status"), counts: make("pre"), diag: make("pre"),
  };
  root.append(intro, options, buttons, tip, view, ui.notice, ui.warning, ui.error, ui.status, ui.progress, ui.answer, ui.counts, ui.diag);
  container.replaceChildren(root);
  return ui;
}

export function mountSignToText(container, options = {}) {       // options: none defined yet
  if (typeof window.Holistic !== "function") {
    throw new Error("mediapipe/holistic.js is not loaded: put <script src=\"mediapipe/holistic.js\"></script> in the page before mounting");
  }
  const life = new Lifecycle();
  const ui = build(container);
  life.add(() => ui.root.remove(), DOM);                          // only its own markup: the host may already show something else
  const { video, canvas } = ui;
  const context = canvas.getContext("2d");

  const flow = new RecordingFlow({
    // MediaPipe starts here, at the stop, and not before: while recording the frames are only queued
    beginProcessing: (recording, queue) => { app.work = worker(recording, queue).then(() => analyse(), (error) => fail(error)); },
  });
  const app = { state: State.IDLE, diag: null, track: null, worker: null, path: "callback", note: "", recordingId: 0, stopTimer: null, model: null, glosses: null,
    calibrations: null, spare: null, spareStep: false, starting: false, warm: 0, ready: false, crop: null, stoppedAt: 0, work: null, rvfc: null };

  const say = (text, recording = false) => {                         // the live region: written only when the words change
    if (ui.status.textContent !== text) ui.status.textContent = text;
    ui.status.className = recording ? "stt-status recording" : "stt-status";
  };
  const json = async (url) => (await fetch(url)).json();
  const listen = (target, type, handler) => {                     // every listener is removed by destroy()
    target.addEventListener(type, handler);
    life.add(() => target.removeEventListener(type, handler), FEED);
  };
  const closeBitmap = (pending) => Promise.resolve(pending).then((bitmap) => bitmap.close(), () => {});

  // one fresh Holistic per recording, as live_v2.py: made in advance so SPACE starts at once
  function newHolistic() {
    return (async () => {
      const holistic = new window.Holistic({ locateFile: (name) => `mediapipe/${name}` });
      holistic.setOptions(OPTIONS);
      const box = { holistic, latest: null };
      holistic.onResults((results) => { box.latest = results; });
      try {
        await holistic.initialize();
      } catch (error) {
        await holistic.close().catch(() => {});
        throw error;
      }
      return box;
    })();
  }

  async function loadModel() {
    say("Loading the model...");
    const [onnx, words, d, m] = await Promise.all([
      fetch("models/stgcn_v1.onnx").then((r) => r.arrayBuffer()),
      fetch("models/gloss_list.txt").then((r) => r.text()),
      json("demo/calibration.json"),
      json("demo/calibration_mirror.json"),
    ]);
    app.glosses = words.split(/\r?\n/).filter((w) => w !== "");
    app.calibrations = { default: d, mirror: m };
    const model = await createModel(onnx);
    life.add(() => model.release(), MODEL);                       // also when the page was destroyed while the model loaded
    app.model = model;
  }

  async function loadTracking() {
    say("Loading hand tracking...");
    app.spare = newHolistic();
    try {
      await app.spare;
    } catch (error) {
      app.spare = null;                                           // a second click on Start camera tries again
      throw error;
    }
    if (!app.spareStep) {
      app.spareStep = true;
      life.add(async () => { const box = await app.spare?.catch(() => null); if (box) await box.holistic.close(); }, MEDIAPIPE);
    }
  }

  // ---- drawing (display only: the model never sees the mirrored or the drawn picture)
  // The camera picture is the <video> element itself (the browser plays it, so it stays smooth while this page is busy); this canvas lies
  // on top and only holds the skeleton. Skeleton only: the video is hidden (class on the view) and the skeleton is drawn on black.
  function draw() {
    context.clearRect(0, 0, canvas.width, canvas.height);
    const skeleton = ui.skeleton.checked;
    ui.view.classList.toggle("skeleton", skeleton);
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

  const hasOutput = () => ui.answer.textContent !== "" || ui.counts.textContent !== "" || ui.error.textContent !== "";
  const features = missingFeatures({
    getUserMedia: typeof navigator.mediaDevices?.getUserMedia === "function", webAssembly: typeof WebAssembly === "object", worker: typeof Worker === "function",
  });

  function updateControls() {
    const states = controlStates({ canStart: !features.length && !app.starting && !app.track, ready: app.ready, state: app.state, hasOutput: hasOutput() });
    ui.camera.disabled = states.start.disabled;
    ui.record.disabled = states.record.disabled;
    if (ui.record.textContent !== states.record.label) ui.record.textContent = states.record.label;
    ui.clear.disabled = states.clear.disabled;
  }

  function showError(failure) {
    ui.error.replaceChildren(...[failure.message, failure.action].map((text) => {
      const line = document.createElement("div");
      line.textContent = text;
      return line;
    }));
  }

  function refreshText() {
    const { recording } = flow;
    const { state } = app;
    const now = performance.now();
    say(statusText({ ready: app.ready, state }), app.ready && state === State.RECORDING);
    if (state === State.RECORDING) ui.progress.textContent = `${app.diag.seconds(now).toFixed(1)} s, ${recording.captured}/${MAX_BUFFER} frames`;
    else if (state === State.PROCESSING) ui.progress.textContent = `Analysing ${flow.queue.length} frames left (${Math.floor((now - app.stoppedAt) / 1000)} s)`;
    else ui.progress.textContent = "";
    if (app.diag) ui.diag.textContent = app.diag.line(app.track?.getSettings().frameRate, now);
    if (recording && (state === State.RECORDING || state === State.PROCESSING)) {
      ui.counts.textContent = `frames recorded ${recording.captured}, processed ${recording.processed}, with a hand ${recording.handFrames()}`;
    }
  }

  // ---- recording
  async function worker(recording, queue) {
    const box = await app.spare;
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
    const open = !life.disposed && (app.state === State.RECORDING || app.state === State.PROCESSING);
    const result = open ? flow.accept(item) : "dropped";
    if (result === "dropped") closeBitmap(item);
    return result;
  }

  function onWorkerMessage({ data }) {
    if (life.disposed) return data.bitmap?.close();                                // a message that was on its way when the page was destroyed
    if (data.type === "error") {
      flow.finish();
      return fail(new Error(`camera worker: ${data.message}`));
    }
    if (data.id !== app.recordingId) return data.bitmap?.close();                  // a message of an earlier recording
    if (data.type === "frame") {
      const result = give(data.bitmap);
      if (result !== "dropped") app.diag.onWorkerFrame();
      if (result === "full") stop(true);                                           // the buffer is full
    } else if (data.type === "full") {
      stop(true);
    } else if (data.type === "stopped") {
      clearTimeout(app.stopTimer);
      flow.finish();                                                               // every frame of the recording has arrived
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
    life.add(() => worker.terminate(), FEED);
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
      if (life.disposed) return false;
      let clone;
      try {
        clone = track.clone();                                                     // the picture on the page keeps the original
        life.add(() => clone.stop(), FEED);                                        // path (b) keeps it here; a transferred one is the worker's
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
    ui.notice.textContent = "";
    if (app.worker) app.worker.postMessage({ type: "start", id: app.recordingId });
    app.state = nextState(app.state, "space");
    ui.answer.textContent = "";
  }

  // full: the 234-frame cap ended the recording. MediaPipe starts here, on the queued frames, in order.
  function stop(full = false) {
    if (app.state !== State.RECORDING) return;
    app.state = nextState(app.state, "space");
    app.stoppedAt = performance.now();
    app.diag.end(app.stoppedAt);
    ui.notice.textContent = full ? capMessage(app.track?.getSettings().frameRate) : "";
    if (app.worker) {
      app.worker.postMessage({ type: "stop" });                                    // answered by "stopped" after the last frame
      app.stopTimer = setTimeout(() => flow.finish(), 3000);
    } else {
      flow.finish();
    }
    flow.stop(full);
  }

  async function analyse() {
    const { recording } = flow;
    const mirror = ui.mirror.checked;
    const calibration = selectCalibration(mirror, app.calibrations);
    const { raw, T } = recording.toRaw();
    const result = await app.model.recognise(raw, T, { mirror, calibration, glosses: app.glosses });
    ui.answer.replaceChildren(...answerLines(result, calibration).map(({ text, kind }) => {
      const line = document.createElement("div");
      line.textContent = text;
      line.className = kind;
      return line;
    }));
    const seconds = ((performance.now() - app.stoppedAt) / 1000).toFixed(1);
    ui.counts.textContent = `frames recorded ${recording.captured}, with a hand ${recording.handFrames()}` +
      ` (coverage ${(recording.handFrames() / Math.max(1, recording.processed)).toFixed(2)}), ${mirror ? "mirror averaging, " : ""}stop to answer ${seconds} s`;
    app.state = nextState(app.state, "done");
  }

  function fail(error) {
    app.state = nextState(app.state, "failed");
    for (const pending of flow.queue.items.splice(0)) closeBitmap(pending);          // frames nobody will process
    showError(describeFailure("recording", error));
  }

  // Record / Stop and SPACE do the same; Clear result empties what is shown (not while recording or analysing)
  function toggle() {
    if (!app.ready) return;
    if (app.state === State.RECORDING) stop();
    else if (app.state === State.IDLE || app.state === State.RESULT) start();
  }

  function clearResult() {
    if (app.state === State.RECORDING || app.state === State.PROCESSING) return;
    for (const node of [ui.answer, ui.counts, ui.notice, ui.error, ui.diag, ui.progress]) node.replaceChildren();
    app.diag = null;
    flow.recording = null;
    app.state = nextState(app.state, "reset");
  }

  // SPACE records, unless a button or a checkbox has the focus: then it presses that control (keyboard use). A mouse click gives
  // the focus up again, so SPACE still records after clicking a checkbox.
  const ownsSpace = (target) => target instanceof HTMLButtonElement || (target instanceof HTMLInputElement && target.type === "checkbox");
  listen(document, "keydown", (event) => {
    if (event.code !== "Space" || ownsSpace(event.target)) return;
    event.preventDefault();
    if (event.repeat) return;
    toggle();
  });
  listen(document, "keyup", (event) => { if (event.code === "Space" && !ownsSpace(event.target)) event.preventDefault(); });
  listen(ui.root, "click", (event) => {
    const focused = document.activeElement;
    if (event.detail > 0 && focused && ui.root.contains(focused) && ownsSpace(focused)) focused.blur();
  });
  listen(ui.record, "click", toggle);
  listen(ui.clear, "click", clearResult);

  // ---- camera
  listen(ui.camera, "click", async () => {
    app.starting = true;
    ui.error.replaceChildren();
    updateControls();
    let stage = "model";
    try {
      if (!app.model) await loadModel();
      if (life.disposed) return;
      stage = "mediapipe";
      if (!app.spare) await loadTracking();
      if (life.disposed) return;
      stage = "camera";
      say("Starting the camera...");
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      life.add(() => stream.getTracks().forEach((t) => t.stop()), FEED);          // at once if the page was destroyed while asking
      if (life.disposed) return;
      life.add(() => { video.pause(); video.srcObject = null; }, FEED);
      video.srcObject = stream;
      await video.play();
      if (life.disposed) return;
      app.crop = centerCrop(video.videoWidth, video.videoHeight);
      canvas.width = app.crop.width;
      canvas.height = app.crop.height;
      app.track = stream.getVideoTracks()[0];
      Object.assign(app, await startCaptureWorker(app.track));
      if (life.disposed) return;
      ui.warning.replaceChildren(...(app.worker ? [] : [FALLBACK_WARNING, ...app.cause.split("\n")]).map((text) => {
        const line = document.createElement("div");
        line.textContent = text;
        return line;
      }));
      const tick = (now, metadata) => {
        if (life.disposed) return;
        app.rvfc = video.requestVideoFrameCallback(tick);                  // first: an error must not stop the camera loop
        if (!app.ready) {
          app.warm += 1;
          if (app.warm >= WARMUP_FRAMES) app.ready = true;                 // the first camera frames are discarded
        } else if (app.state === State.RECORDING) {
          if (app.worker) app.diag.onCallback(metadata?.presentedFrames);               // display only: the worker supplies the frames
          else takeFrame(metadata?.presentedFrames);
        }
      };
      life.add(() => { if (app.rvfc !== null) video.cancelVideoFrameCallback(app.rvfc); }, FEED);
      app.rvfc = video.requestVideoFrameCallback(tick);
    } catch (error) {
      if (life.disposed) return;
      app.starting = false;                                                // Start camera works again
      say("Not started");
      showError(describeFailure(stage, error));
    }
  });

  if (features.length) { showError(describeMissing(features)); say("Not available in this browser"); }
  const timer = setInterval(() => { updateControls(); if (app.track) { draw(); refreshText(); } }, 100);   // a timer, not camera callbacks: the picture and the text do not depend on them
  life.add(() => clearInterval(timer), FEED);
  life.add(async () => {                                                  // bitmaps still queued, and the recording that is being analysed
    flow.finish();
    clearTimeout(app.stopTimer);
    for (const pending of flow.queue.items.splice(0)) await closeBitmap(pending);
    if (app.work) await app.work.catch(() => {});
  }, QUEUE);

  // Stops every camera track, terminates the capture worker, closes every MediaPipe instance and queued bitmap, releases the model,
  // removes the listeners and the markup. Safe to call again; resolves when the recording being analysed has let go too.
  const destroy = () => life.dispose();
  return { destroy };
}
