// live_logic.js: buffer to raw array, zero fill, the no-sign rule, states, and a replay through preprocess.js.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  MAX_BUFFER, NO_SIGN, Recording, State, answerLines, centerCrop, nextState, noSign, selectCalibration,
} from "../js/live_logic.js";
import { preprocess, preprocessMirrored } from "../js/preprocess.js";

const part = (count, base) => Array.from({ length: count }, (_, i) => ({ x: base + i, y: -(base + i), z: 5, visibility: 1 }));
const full = (k) => ({ poseLandmarks: part(33, 100 * k), rightHandLandmarks: part(21, 200 * k), leftHandLandmarks: part(21, 300 * k) });

test("the raw array is (T, 75, 2): pose 0:33, right hand 33:54, left hand 54:75", () => {
  const rec = new Recording();
  rec.addResult(full(1));
  rec.addResult(full(2));
  const { raw, T } = rec.toRaw();
  assert.equal(T, 2);
  assert.equal(raw.length, 2 * 75 * 2);
  const at = (t, i) => [raw[2 * (t * 75 + i)], raw[2 * (t * 75 + i) + 1]];
  for (const [t, k] of [[0, 1], [1, 2]]) {
    for (let i = 0; i < 33; i++) assert.deepEqual(at(t, i), [100 * k + i, -(100 * k + i)]);
    for (let i = 0; i < 21; i++) assert.deepEqual(at(t, 33 + i), [200 * k + i, -(200 * k + i)]);
    for (let i = 0; i < 21; i++) assert.deepEqual(at(t, 54 + i), [300 * k + i, -(300 * k + i)]);
  }
});

test("a part that was not detected stays zero, in its own frame only", () => {
  const rec = new Recording();
  rec.addResult({ poseLandmarks: part(33, 1), leftHandLandmarks: part(21, 3) });       // no right hand
  rec.addResult(full(2));
  rec.addResult({});                                                                    // nothing at all
  const { raw } = rec.toRaw();
  const frame = (t) => Array.from(raw.subarray(2 * 75 * t, 2 * 75 * (t + 1)));
  assert.ok(frame(0).slice(2 * 33, 2 * 54).every((v) => v === 0));
  assert.deepEqual(frame(0).slice(2 * 54, 2 * 54 + 2), [3, -3]);
  assert.deepEqual(frame(1).slice(2 * 33, 2 * 33 + 2), [200 * 2, -200 * 2]);
  assert.ok(frame(2).every((v) => v === 0));
});

test("no sign: no hand point in any frame, also for no frames; one hand frame is enough", () => {
  const rec = new Recording();
  assert.equal(noSign(rec), true);
  rec.addResult({ poseLandmarks: part(33, 1) });
  rec.addResult({});
  assert.equal(noSign(rec), true);
  assert.equal(rec.handFrames(), 0);
  rec.addResult({ rightHandLandmarks: part(21, 7) });
  assert.equal(noSign(rec), false);
  assert.equal(rec.handFrames(), 1);
  assert.equal(rec.processed, 3);
});

test("the buffer is full at MAX_BUFFER captured frames (live_v2.py: 234), and not before", () => {
  const rec = new Recording();
  for (let i = 1; i < MAX_BUFFER; i++) assert.equal(rec.capture(), false, `frame ${i}`);
  assert.equal(rec.capture(), true);
  assert.equal(MAX_BUFFER, 234);
});

test("state machine: idle -> recording -> processing -> result -> recording", () => {
  const walk = (state, events) => events.reduce((s, e) => nextState(s, e), state);
  assert.equal(walk(State.IDLE, ["space"]), State.RECORDING);
  assert.equal(walk(State.IDLE, ["space", "space"]), State.PROCESSING);
  assert.equal(walk(State.IDLE, ["space", "full"]), State.PROCESSING);
  assert.equal(walk(State.IDLE, ["space", "space", "space"]), State.PROCESSING, "SPACE is ignored while processing");
  assert.equal(walk(State.IDLE, ["space", "space", "done"]), State.RESULT);
  assert.equal(walk(State.IDLE, ["space", "space", "done", "space"]), State.RECORDING, "a new recording from the result");
  assert.equal(walk(State.IDLE, ["space", "space", "failed"]), State.IDLE);
  assert.equal(walk(State.IDLE, ["done", "full", "failed"]), State.IDLE, "events that do not apply change nothing");
  assert.equal(walk(State.RECORDING, ["done"]), State.RECORDING);
  assert.equal(walk(State.PROCESSING, ["reset"]), State.IDLE);
  assert.throws(() => nextState("sleeping", "space"), RangeError);
});

test("calibration: the mirror file only with mirror averaging", () => {
  const cals = { default: { name: "d" }, mirror: { name: "m" } };
  assert.equal(selectCalibration(false, cals).name, "d");
  assert.equal(selectCalibration(true, cals).name, "m");
});

test("centre crop as live_v2.py center_crop (4:3)", () => {
  assert.deepEqual(centerCrop(640, 480), { x: 0, y: 0, width: 640, height: 480 });
  assert.deepEqual(centerCrop(1280, 720), { x: 160, y: 0, width: 960, height: 720 });
  assert.deepEqual(centerCrop(480, 640), { x: 0, y: 140, width: 480, height: 360 });
  assert.deepEqual(centerCrop(6, 100), { x: 0, y: 48, width: 6, height: 4 }, "Python round(4.5) is 4");
});

test("answer lines: no sign, Unsure below the threshold, percentages", () => {
  const cal = { conf_threshold: 0.5 };
  const top5 = [["A", 0.61], ["B", 0.2], ["C", 0.1], ["D", 0.05], ["E", 0.04]].map(([gloss, prob]) => ({ gloss, prob }));
  assert.deepEqual(answerLines({ noSign: true }, cal), [{ text: NO_SIGN, kind: "nosign" }]);
  const sure = answerLines({ noSign: false, top5, confidence: 0.61 }, cal);
  assert.deepEqual(sure.map((l) => l.kind), ["top1", "other", "other", "other", "other"]);
  assert.equal(sure[0].text, "1. A  61%");
  const unsure = answerLines({ noSign: false, top5, confidence: 0.49 }, cal);
  assert.deepEqual(unsure.slice(0, 2).map((l) => l.kind), ["unsure", "other"]);
  assert.equal(unsure.length, 6);
});

// a result object for one raw frame: a part is "detected" when any of its values is non-zero
const asResults = (frame) => {
  const make = (from, count) => (frame.slice(from, from + count).some(([x, y]) => x !== 0 || y !== 0)
    ? frame.slice(from, from + count).map(([x, y]) => ({ x, y, z: 0, visibility: 1 })) : undefined);
  return { poseLandmarks: make(0, 33), rightHandLandmarks: make(33, 21), leftHandLandmarks: make(54, 21) };
};

test("replay of the synthetic fixture frames: same raw array, same (2, 128, 27) tensors, default and mirrored", (t) => {
  const fixture = JSON.parse(readFileSync(new URL("../../demo/preprocess_fixture.json", import.meta.url), "utf8"));
  assert.equal(fixture.synthetic, true);
  for (const c of fixture.cases) {
    const rec = new Recording();
    for (const frame of c.input) rec.addResult(asResults(frame));
    const { raw, T } = rec.toRaw();
    assert.equal(T, c.input_shape[0]);
    assert.deepEqual(Array.from(raw), c.input.flat(2), `${c.name}: raw array`);
    assert.equal(noSign(rec), c.name.includes("no_hands"), `${c.name}: no-sign rule`);
    for (const [label, run, key] of [["default", preprocess, "preprocess"], ["mirrored", preprocessMirrored, "preprocess_mirrored"]]) {
      const got = run(raw, T);
      const expected = c[key].flat(2);
      let worst = 0;
      for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i] - expected[i]));
      t.diagnostic(`${c.name} ${label}: max abs difference ${worst.toExponential(2)}`);
      assert.equal(got.length, 2 * 128 * 27);
      assert.ok(worst < 1e-5, `${c.name} ${label}: ${worst}`);
    }
  }
});

// ---- the frame queue and the drain (live_v2.py: every frame goes in, a worker processes them in order)
import { CaptureGate, Diagnostics, FALLBACK_WARNING, FrameQueue, Lifecycle, RecordingFlow, capMessage, controlStates, describeFailure, describeMissing, missingFeatures, statusText, captureCause, capturePlan, drain, firstWorking } from "../js/live_logic.js";

const pause = () => new Promise((resolve) => setTimeout(resolve, 0));

test("queue: frames come out in the order they went in", () => {
  const queue = new FrameQueue();
  for (let i = 0; i < 5; i++) queue.push(i);
  assert.equal(queue.length, 5);
  assert.deepEqual([queue.shift(), queue.shift(), queue.shift()], [0, 1, 2]);
  assert.equal(queue.length, 2);
});

test("cap: a recording that takes in a frame per camera tick stops itself at 234 and queues exactly 234", () => {
  const rec = new Recording();
  const queue = new FrameQueue();
  let state = nextState(State.IDLE, "space");
  for (let tick = 0; tick < 500; tick++) {                    // 500 camera frames, more than the buffer holds
    if (state !== State.RECORDING) break;                     // as the page: frames are taken only while recording
    queue.push(tick);
    if (rec.capture()) state = nextState(state, "full");
  }
  assert.equal(state, State.PROCESSING);
  assert.equal(rec.captured, MAX_BUFFER);
  assert.equal(queue.length, MAX_BUFFER);
  assert.deepEqual(queue.items.slice(0, 3), [0, 1, 2]);
  assert.equal(queue.items[MAX_BUFFER - 1], MAX_BUFFER - 1);
});

test("drain: a backlog is processed fully, in order, each frame once, also when it was stopped long before", async () => {
  const queue = new FrameQueue();
  for (let i = 0; i < 300; i++) queue.push(i);
  const seen = [];
  await drain(queue, { stopped: () => true, wait: pause, handle: async (item) => { await pause(); seen.push(item); } });
  assert.equal(queue.length, 0);
  assert.deepEqual(seen, Array.from({ length: 300 }, (_, i) => i));
  assert.equal(new Set(seen).size, seen.length, "a frame was processed twice");
});

test("drain: frames that arrive while it works are taken too; it ends only after the stop and an empty queue", async () => {
  const queue = new FrameQueue();
  const seen = [];
  let stopped = false;
  let next = 0;
  const producer = (async () => {                              // the camera: a frame now and then, slower than the worker
    for (; next < 40; next++) {
      queue.push(next);
      if (next % 3 === 0) await pause();
    }
    stopped = true;                                            // SPACE: the stop
  })();
  await drain(queue, { stopped: () => stopped, wait: pause, handle: async (item) => { await pause(); await pause(); seen.push(item); } });
  await producer;
  assert.equal(queue.length, 0);
  assert.deepEqual(seen, Array.from({ length: 40 }, (_, i) => i));
});

test("drain: it waits while the queue is empty and not stopped", async () => {
  const queue = new FrameQueue();
  let waits = 0;
  const seen = [];
  await drain(queue, {
    stopped: () => waits >= 3,
    wait: async () => { waits += 1; if (waits === 2) queue.push("late"); },
    handle: async (item) => { seen.push(item); },
  });
  assert.deepEqual(seen, ["late"]);
});

test("drain: an error in handle() stops it and leaves the rest in the queue for the caller to close", async () => {
  const queue = new FrameQueue();
  for (let i = 0; i < 5; i++) queue.push(i);
  await assert.rejects(drain(queue, { stopped: () => true, wait: pause, handle: async (item) => { if (item === 2) throw new Error("boom"); } }), /boom/);
  assert.deepEqual(queue.items, [3, 4]);
});

test("diagnostics: counts only; frames the browser presented between two callbacks are 'missed'", () => {
  const d = new Diagnostics();
  for (const presented of [10, 11, 13, 14, 18]) d.onCallback(presented, true);      // gaps: one frame, then three
  assert.equal(d.callbacks, 5);
  assert.equal(d.captured, 5);
  assert.equal(d.skipped, 0);
  assert.equal(d.missed, 4);
  d.onCallback(undefined, false);                                                    // no metadata, not queued
  assert.equal(d.skipped, 1);
  assert.equal(d.missed, 4);
  [80, 120, 100].forEach((ms) => d.onProcessed(ms));
  assert.equal(d.handed, 3);
  const line = d.line(30);
  assert.match(line, /^capture path \(c\): callbacks .* \| camera track 30\.0 fps \| callbacks 6 \| frames queued 5, skipped by the page 1, missed between callbacks 4 \| handed to MediaPipe 3 \| MediaPipe per frame mean 100 ms, max 120 ms$/);
  assert.match(new Diagnostics().line(undefined), /not reported.*callbacks 0.*mean - ms, max - ms/);
});

// ---- capture in a worker: the gate that runs inside capture_worker.js, the choice of path, the counters
test("gate: frames before start and after stop are dropped; the 234th frame is sent and ends the recording", () => {
  const gate = new CaptureGate();
  assert.deepEqual(gate.onFrame(), { send: false, full: false }, "before start");
  gate.start();
  const results = Array.from({ length: 300 }, () => gate.onFrame());
  assert.equal(results.filter((r) => r.send).length, MAX_BUFFER);
  assert.equal(results.findIndex((r) => r.full), MAX_BUFFER - 1, "the 234th camera frame is the last one");
  assert.ok(results.slice(MAX_BUFFER).every((r) => !r.send), "nothing after the cap");
  assert.equal(gate.sent, MAX_BUFFER);
  gate.start();                                                       // a new recording starts again from zero
  assert.equal(gate.onFrame().send, true);
  assert.equal(gate.sent, 1);
  gate.stop();
  assert.deepEqual(gate.onFrame(), { send: false, full: false }, "after stop");
});

test("gate and queue: every camera frame between start and stop arrives once, in order", () => {
  const gate = new CaptureGate();
  const queue = new FrameQueue();
  for (let frame = 0; frame < 20; frame++) {
    if (frame === 5) gate.start();
    if (frame === 17) gate.stop();
    if (gate.onFrame().send) queue.push(frame);
  }
  assert.deepEqual(queue.items, Array.from({ length: 12 }, (_, i) => i + 5));
});

test("capture plan: (a) track transfer needs the processor in the worker, (b) readable transfer needs it on the page, (c) is always last", () => {
  assert.deepEqual(capturePlan({ workerHasProcessor: true, mainHasProcessor: true }), ["track", "readable", "callback"]);
  assert.deepEqual(capturePlan({ workerHasProcessor: false, mainHasProcessor: true }), ["readable", "callback"]);
  assert.deepEqual(capturePlan({ workerHasProcessor: true, mainHasProcessor: false }), ["track", "callback"]);
  assert.deepEqual(capturePlan({ workerHasProcessor: false, mainHasProcessor: false }), ["callback"]);
  assert.deepEqual(capturePlan({}), ["callback"]);
  assert.deepEqual(capturePlan({ workerHasProcessor: "function", mainHasProcessor: 1 }), ["callback"], "only true counts");
  assert.match(FALLBACK_WARNING, /WILL BE DROPPED/);
});

test("path choice: the first path that works wins, in the order a, b, c; a later path is not tried once one worked", async () => {
  const run = async (plan, works) => {
    const tried = [];
    const path = await firstWorking(plan, async (p) => { tried.push(p); return works[p]; });
    return { path, tried };
  };
  const all = ["track", "readable", "callback"];
  assert.deepEqual(await run(all, { track: true, readable: true }), { path: "track", tried: ["track"] });
  assert.deepEqual(await run(all, { track: false, readable: true }), { path: "readable", tried: ["track", "readable"] });
  assert.deepEqual(await run(all, { track: false, readable: false }), { path: "callback", tried: ["track", "readable"] });
  assert.deepEqual(await run(["readable", "callback"], { readable: true }), { path: "readable", tried: ["readable"] });
  assert.deepEqual(await run(["callback"], {}), { path: "callback", tried: [] }, "the callback path is never 'tried'");
  assert.deepEqual(await run(all, { track: "yes", readable: 1 }), { path: "callback", tried: ["track", "readable"] }, "only true counts");
});

test("the cause text names the real errors and where MediaStreamTrackProcessor exists", () => {
  const text = captureCause({
    mainTypeof: "function", workerTypeof: "undefined", workerError: "",
    attempts: { readable: { status: "failed", name: "DataCloneError", message: "could not be cloned" } },
  });
  assert.equal(text, [
    "MediaStreamTrackProcessor: on the page function, in the worker undefined",
    "(a) camera track transferred to the worker: not tried, MediaStreamTrackProcessor is not defined in the worker",
    "(b) processor stream transferred to the worker: failed, DataCloneError: could not be cloned",
  ].join("\n"));
  const none = captureCause({ mainTypeof: "undefined", workerTypeof: undefined, workerError: "the worker did not start within 5 s" });
  assert.match(none, /in the worker unknown \(the worker did not start\)\nworker: the worker did not start within 5 s\n/);
  assert.match(none, /\(b\) .*: not tried, MediaStreamTrackProcessor is not defined on the page$/);
  assert.match(captureCause({ mainTypeof: "function", workerTypeof: "function", attempts: { track: { status: "ok" } } }), /\(a\) .*: worked/);
});

test("diagnostics, worker paths: the worker's frames are the queued frames; missed callbacks are display only; the path is named", () => {
  const d = new Diagnostics("track");
  for (let i = 0; i < 150; i++) d.onWorkerFrame();
  for (const presented of [10, 15, 20]) d.onCallback(presented);                      // few display callbacks, as in a busy page
  assert.equal(d.workerFrames, 150);
  assert.equal(d.captured, 150);
  assert.equal(d.skipped, 0);
  assert.equal(d.missed, 8);
  d.onProcessed(80);
  const tail = "camera track 30\\.0 fps \\| frames from the worker 150, queued 150 \\| display callbacks 3, missed between callbacks 8 \\(display only\\) \\| handed to MediaPipe 1 \\| MediaPipe per frame mean 80 ms, max 80 ms";
  assert.match(d.line(30), new RegExp(`^capture path \\(a\\): camera track transferred to a worker thread \\| ${tail}$`));
  const b = new Diagnostics("readable", "(a) failed: DataCloneError: x");
  for (let i = 0; i < 150; i++) b.onWorkerFrame();
  for (const presented of [10, 15, 20]) b.onCallback(presented);
  b.onProcessed(80);
  assert.match(b.line(30), new RegExp(`^capture path \\(b\\): MediaStreamTrackProcessor stream transferred to a worker thread \\| ${tail} \\| \\(a\\) failed: DataCloneError: x$`));
});

// ---- the state flow: queue while recording, MediaPipe only after the stop
// A stand-in for the page's wiring: handle() is "MediaPipe" and records what it was given and when.
function harness() {
  const log = [];                                   // events in time order
  const handled = [];
  let drained = null;
  const flow = new RecordingFlow({
    beginProcessing: (recording, queue) => {
      log.push("begin processing");
      drained = drain(queue, {
        stopped: () => flow.stopped,
        wait: () => new Promise((resolve) => setTimeout(resolve, 1)),
        handle: async (frame) => { log.push(`mediapipe ${frame}`); handled.push(frame); recording.addResult({}); },
      });
    },
  });
  return { flow, log, handled, done: () => drained };
}

test("flow: while recording frames are only queued; MediaPipe is not called before the stop", async () => {
  const { flow, log, handled } = harness();
  flow.start();
  for (let i = 0; i < 40; i++) assert.equal(flow.accept(i), "queued");
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(flow.queue.length, 40);
  assert.equal(flow.recording.captured, 40);
  assert.deepEqual(log, [], "no processing and no MediaPipe call yet");
  assert.deepEqual(handled, []);
});

test("flow: after the stop the backlog is drained in order, then the frames that were still arriving, each once; then it ends", async () => {
  const { flow, log, handled, done } = harness();
  flow.start();
  for (let i = 0; i < 30; i++) flow.accept(i);
  assert.equal(flow.stop(), true);
  assert.equal(flow.stop(), false, "a second stop does nothing: processing starts once");
  assert.equal(log[0], "begin processing");
  for (let i = 30; i < 35; i++) assert.equal(flow.accept(i), "queued", "the worker's last frames arrive after the stop");
  await new Promise((resolve) => setTimeout(resolve, 20));
  flow.finish();
  assert.equal(flow.accept(99), "dropped", "nothing after every frame has arrived");
  await done();
  assert.deepEqual(handled, Array.from({ length: 35 }, (_, i) => i), "same order as the camera");
  assert.equal(log.filter((e) => e === "begin processing").length, 1);
  assert.equal(log.indexOf("begin processing"), 0, "before the stop nothing was logged");
  assert.equal(flow.recording.processed, 35);
  assert.equal(flow.queue.length, 0);
});

test("flow: the 234th frame answers 'full'; the stop with full=true marks the recording as capped and starts processing", async () => {
  const { flow, handled, done } = harness();
  flow.start();
  const answers = [];
  for (let i = 0; i < 234; i++) answers.push(flow.accept(i));
  assert.equal(answers.filter((a) => a === "full").length, 1);
  assert.equal(answers[233], "full");
  assert.equal(flow.capped, false, "not capped until the caller stops it");
  assert.equal(flow.stop(true), true);
  assert.equal(flow.capped, true);
  flow.finish();
  await done();
  assert.equal(handled.length, 234);
  assert.deepEqual(handled, Array.from({ length: 234 }, (_, i) => i));
  flow.start();                                      // the next recording starts clean
  assert.equal(flow.capped, false);
  assert.equal(flow.queue.length, 0);
  assert.equal(flow.accept("x"), "queued");
});

test("flow: a frame before any recording, or a stop before start, does nothing", () => {
  const { flow, log } = harness();
  assert.equal(flow.accept(1), "dropped");
  assert.equal(flow.stop(), false);
  assert.deepEqual(log, []);
});

test("the cap message", () => {
  assert.equal(capMessage(30), "recording full, about 7.8 s at 30 fps: stopped");
  assert.equal(capMessage(29.97), "recording full, about 7.8 s at 30 fps: stopped");
  assert.equal(capMessage(60), "recording full, about 3.9 s at 60 fps: stopped");
  assert.equal(capMessage(undefined), "recording full (234 frames): stopped");
});

test("diagnostics: the recording duration, running while recording, fixed after the stop", () => {
  const d = new Diagnostics("readable");
  assert.equal(d.seconds(5000), null);
  assert.doesNotMatch(d.line(30, 5000), /recording \d/);
  d.begin(1000);
  assert.equal(d.seconds(3500), 2.5);
  assert.match(d.line(30, 3500), /\| recording 2\.5 s$/);
  d.end(8800);
  assert.equal(d.seconds(99999), 7.8);
  assert.match(d.line(30, 99999), /\| recording 7\.8 s$/);
  assert.match(new Diagnostics("callback").line(30), /MediaPipe per frame mean - ms, max - ms$/, "no duration without begin");
});

// ---- mount / destroy: the release steps
test("lifecycle: dispose runs every step once, in order of `order`, and a second dispose does nothing more", async () => {
  const life = new Lifecycle();
  const ran = [];
  life.add(() => ran.push("model"), 40);
  life.add(() => ran.push("track"), 10);
  life.add(() => ran.push("worker"), 10);
  life.add(async () => { await new Promise((resolve) => setTimeout(resolve, 5)); ran.push("queue"); }, 20);
  const first = life.dispose();
  assert.equal(life.disposed, true);
  assert.equal(life.dispose(), first, "the same promise");
  await first;
  await life.dispose();
  assert.deepEqual(ran, ["track", "worker", "queue", "model"], "adding order within one order, async steps awaited");
  assert.deepEqual(life.failures, []);
});

test("lifecycle: a resource that arrives after destroy (a camera being asked for) is released at once", async () => {
  const life = new Lifecycle();
  await life.dispose();
  const stopped = [];
  life.add(() => stopped.push("late camera"), 10);
  await new Promise((resolve) => setTimeout(resolve, 1));
  assert.deepEqual(stopped, ["late camera"]);
});

test("lifecycle: a step that throws does not stop the others, and the failure is kept as text", async () => {
  const life = new Lifecycle();
  const ran = [];
  life.add(() => { throw new Error("already stopped"); }, 10);
  life.add(() => ran.push("worker"), 10);
  life.add(() => ran.push("model"), 40);
  await life.dispose();
  assert.deepEqual(ran, ["worker", "model"]);
  assert.deepEqual(life.failures, ["already stopped"]);
});

test("lifecycle: a second mount has its own Lifecycle; destroying the first does not touch it", async () => {
  const a = new Lifecycle();
  const b = new Lifecycle();
  const stopped = [];
  a.add(() => stopped.push("a"));
  b.add(() => stopped.push("b"));
  await a.dispose();
  assert.deepEqual(stopped, ["a"]);
  assert.equal(b.disposed, false);
  await b.dispose();
  assert.deepEqual(stopped, ["a", "b"]);
});

// ---- plain words: errors, missing features, buttons, status
test("describeFailure: every camera case has its own message and one action", () => {
  const named = (name) => describeFailure("camera", { name, message: "raw text that must not be shown" });
  for (const name of ["NotAllowedError", "SecurityError"]) {
    assert.equal(named(name).kind, "permission");
    assert.match(named(name).message, /blocked/);
    assert.match(named(name).action, /Allow the camera .* click Start camera/);
  }
  for (const name of ["NotFoundError", "DevicesNotFoundError"]) assert.equal(named(name).kind, "no-camera");
  assert.match(named("NotFoundError").message, /No camera was found/);
  for (const name of ["NotReadableError", "TrackStartError", "AbortError"]) assert.equal(named(name).kind, "in-use");
  assert.match(named("NotReadableError").action, /Close the other app or tab/);
  assert.equal(new Set(["NotAllowedError", "NotFoundError", "NotReadableError"].map((n) => named(n).message)).size, 3);
});

test("describeFailure: model and hand tracking failures are told apart by stage, whatever the error", () => {
  const model = describeFailure("model", new TypeError("Failed to fetch"));
  const hands = describeFailure("mediapipe", new Error("anything"));
  assert.equal(model.kind, "model");
  assert.match(model.message, /model could not be loaded/);
  assert.equal(hands.kind, "mediapipe");
  assert.match(hands.message, /Hand tracking could not be loaded/);
  assert.notEqual(model.action, hands.action);
  assert.doesNotMatch(JSON.stringify([model, hands]), /Failed to fetch|anything/, "the message text is never shown");
});

test("describeFailure: an unknown error gives a generic message with the error name only", () => {
  const unknown = describeFailure("camera", { name: "WeirdError", message: "secret details /some/path" });
  assert.deepEqual(unknown, { kind: "other", message: "Something went wrong (WeirdError).", action: "Reload the page and try again." });
  assert.equal(describeFailure("recording", new RangeError("x")).message, "Something went wrong (RangeError).");
  assert.equal(describeFailure("camera", null).message, "Something went wrong (Error).");
  assert.equal(describeFailure("camera", "just text").message, "Something went wrong (Error).");
  assert.equal(describeFailure("camera", { name: "OverconstrainedError" }).kind, "other");
});

test("missing features are named, one by one", () => {
  assert.deepEqual(missingFeatures({ getUserMedia: true, webAssembly: true, worker: true }), []);
  assert.deepEqual(missingFeatures({ getUserMedia: false, webAssembly: true, worker: true }), ["camera access (getUserMedia)"]);
  assert.deepEqual(missingFeatures({ getUserMedia: true, webAssembly: false, worker: true }), ["WebAssembly"]);
  assert.deepEqual(missingFeatures({ getUserMedia: true, webAssembly: true, worker: false }), ["Web Workers"]);
  assert.deepEqual(missingFeatures({}), ["camera access (getUserMedia)", "WebAssembly", "Web Workers"]);
  const text = describeMissing(["WebAssembly", "Web Workers"]);
  assert.equal(text.message, "This browser cannot run this page: it lacks WebAssembly, Web Workers.");
  assert.match(text.action, /Chrome or Edge/);
});

test("buttons: Record is disabled until everything is ready and while analysing; Stop while recording; Clear only with something to clear", () => {
  const states = (over) => controlStates({ canStart: true, ready: true, state: State.IDLE, hasOutput: false, ...over });
  assert.deepEqual(states({ ready: false }).record, { label: "Record", disabled: true }, "camera, hand tracking or model not ready");
  assert.deepEqual(states({}).record, { label: "Record", disabled: false });
  assert.deepEqual(states({ state: State.RECORDING }).record, { label: "Stop", disabled: false });
  assert.deepEqual(states({ state: State.PROCESSING }).record, { label: "Record", disabled: true });
  assert.deepEqual(states({ state: State.RESULT }).record, { label: "Record", disabled: false }, "a new recording can start after a result");
  assert.equal(states({}).clear.disabled, true, "nothing to clear");
  assert.equal(states({ state: State.RESULT, hasOutput: true }).clear.disabled, false);
  assert.equal(states({ state: State.IDLE, hasOutput: true }).clear.disabled, false, "an error left the page idle");
  assert.equal(states({ state: State.RECORDING, hasOutput: true }).clear.disabled, true);
  assert.equal(states({ state: State.PROCESSING, hasOutput: true }).clear.disabled, true);
  assert.equal(states({}).start.disabled, false);
  assert.equal(states({ canStart: false }).start.disabled, true, "started already, or a feature is missing");
  assert.equal(states({ canStart: undefined }).start.disabled, true);
});

test("the live status line says the state only; the seconds are elsewhere", () => {
  assert.equal(statusText({ ready: false, state: State.IDLE }), "Warming up the camera...");
  assert.equal(statusText({ ready: true, state: State.IDLE }), "Ready: press Record or SPACE");
  assert.equal(statusText({ ready: true, state: State.RESULT }), "Ready: press Record or SPACE");
  assert.equal(statusText({ ready: true, state: State.RECORDING }), "Recording");
  assert.equal(statusText({ ready: true, state: State.PROCESSING }), "Analysing");
  for (const state of Object.values(State)) assert.doesNotMatch(statusText({ ready: true, state }), /\d/, "no digits: it would change every 100 ms");
});
