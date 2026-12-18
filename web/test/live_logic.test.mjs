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
import { Diagnostics, FrameQueue, drain } from "../js/live_logic.js";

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
  assert.match(line, /camera track 30\.0 fps \| callbacks 6 \| frames queued 5, skipped by the page 1, missed between callbacks 4 \| handed to MediaPipe 3 \| MediaPipe per frame mean 100 ms, max 120 ms/);
  assert.match(new Diagnostics().line(undefined), /not reported.*callbacks 0.*mean - ms, max - ms/);
});
