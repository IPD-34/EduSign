// capture_worker.js run in Node against a mocked worker scope: a fake camera track, fake VideoFrames and a fake createImageBitmap.
// The real MediaStreamTrackProcessor and track transfer are not tested here (they need Chrome with a camera).
import test from "node:test";
import assert from "node:assert/strict";
import { MAX_BUFFER } from "../js/live_logic.js";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let instance = 0;

// a worker scope with a controllable camera: camera.send(width, height) delivers one frame to the reader
async function scope({ processor = true, slowBitmap = 0 } = {}) {
  const posted = [];
  const waiting = [];
  const buffered = [];                                          // frames the camera delivered that nobody has read yet
  const frames = [];
  let n = 0;
  globalThis.self = { posted, postMessage: (message, transfer) => posted.push({ message, transfer }), onmessage: null };
  if (processor) {
    globalThis.MediaStreamTrackProcessor = class {
      constructor() {
        this.readable = { getReader: () => ({ read: () => (buffered.length ? Promise.resolve({ value: buffered.shift(), done: false }) : new Promise((resolve) => waiting.push(resolve))) }) };
      }
    };
  } else {
    delete globalThis.MediaStreamTrackProcessor;
  }
  globalThis.createImageBitmap = async (frame, x, y, width, height) => {
    if (slowBitmap) await sleep(slowBitmap);
    return { n: frame.n, crop: [x, y, width, height], closed: false };
  };
  await import(`../js/capture_worker.js?instance=${instance++}`);
  const camera = {
    frames,
    send(width = 640, height = 480) {                          // one camera frame
      const frame = { n: n++, displayWidth: width, displayHeight: height, closed: false, close() { this.closed = true; } };
      frames.push(frame);
      if (waiting.length) waiting.shift()({ value: frame, done: false });
      else buffered.push(frame);
    },
  };
  const sent = (type) => posted.map((p) => p.message).filter((m) => m.type === type);
  return { camera, posted, sent, message: (data) => globalThis.self.onmessage({ data }) };
}

test("the worker says whether MediaStreamTrackProcessor exists in it, and starts reading when given a track", async () => {
  const yes = await scope();
  assert.deepEqual(yes.sent("ready"), [{ type: "ready", processor: "function" }]);
  yes.message({ type: "init", track: {} });
  await sleep(5);
  assert.equal(yes.sent("reading").length, 1);
  const no = await scope({ processor: false });
  assert.deepEqual(no.sent("ready"), [{ type: "ready", processor: "undefined" }]);
});

test("frames outside a recording are closed and not sent; inside, each is cropped like live_v2.py, sent in order, and closed", async () => {
  const w = await scope();
  w.message({ type: "init", track: {} });
  for (let i = 0; i < 3; i++) w.camera.send();                               // before start
  await sleep(10);
  assert.equal(w.sent("frame").length, 0);
  w.message({ type: "start", id: 7 });
  w.camera.send(640, 480);
  w.camera.send(1280, 720);
  w.camera.send(480, 640);
  await sleep(10);
  const frames = w.sent("frame");
  assert.deepEqual(frames.map((m) => m.id), [7, 7, 7]);
  assert.deepEqual(frames.map((m) => m.bitmap.n), [3, 4, 5], "camera order");
  assert.deepEqual(frames.map((m) => m.bitmap.crop), [[0, 0, 640, 480], [160, 0, 960, 720], [0, 140, 480, 360]]);
  assert.ok(w.camera.frames.every((f) => f.closed), "every VideoFrame is closed");
  const transferred = w.posted.filter((p) => p.message.type === "frame");
  assert.ok(transferred.every((p) => p.transfer.length === 1 && p.transfer[0] === p.message.bitmap), "bitmaps are transferred, not copied");
});

test("stop: the frame being converted is still sent, before the 'stopped' message; later frames are dropped", async () => {
  const w = await scope({ slowBitmap: 30 });
  w.message({ type: "init", track: {} });
  w.message({ type: "start", id: 1 });
  w.camera.send();                                                           // accepted, bitmap takes 30 ms
  await sleep(5);
  const stopping = w.message({ type: "stop" });                              // the user presses SPACE meanwhile
  await stopping;
  const order = w.posted.map((p) => p.message.type).filter((t) => t === "frame" || t === "stopped");
  assert.deepEqual(order, ["frame", "stopped"]);
  assert.equal(w.sent("stopped")[0].id, 1);
  w.camera.send();
  await sleep(50);
  assert.equal(w.sent("frame").length, 1, "nothing after the stop");
  assert.ok(w.camera.frames.every((f) => f.closed));
});

test("cap: the 234th frame is sent and followed by 'full'; nothing more is sent; a new start begins again", async () => {
  const w = await scope();
  w.message({ type: "init", track: {} });
  w.message({ type: "start", id: 2 });
  for (let i = 0; i < 300; i++) {
    w.camera.send();
    await sleep(0);
  }
  await sleep(20);
  assert.equal(w.sent("frame").length, MAX_BUFFER);
  assert.deepEqual(w.sent("full"), [{ type: "full", id: 2 }]);
  const types = w.posted.map((p) => p.message.type);
  assert.equal(types[types.length - 1], "full", "the last message is 'full'");
  assert.deepEqual(w.sent("frame").map((m) => m.bitmap.n), Array.from({ length: MAX_BUFFER }, (_, i) => i), "all frames, in order, none twice");
  assert.ok(w.camera.frames.every((f) => f.closed));
  w.message({ type: "start", id: 3 });
  w.camera.send();
  await sleep(10);
  assert.equal(w.sent("frame").length, MAX_BUFFER + 1);
  assert.equal(w.sent("frame").at(-1).id, 3);
});

test("path (b): frames are read from a readable stream the page transferred; same crop, order and closing as path (a)", async () => {
  const w = await scope({ processor: false });                                // no MediaStreamTrackProcessor needed in the worker
  const buffered = [];
  const waiting = [];
  const readable = { getReader: () => ({ read: () => (buffered.length ? Promise.resolve({ value: buffered.shift(), done: false }) : new Promise((resolve) => waiting.push(resolve))) }) };
  const frames = [];
  const send = (width, height) => {
    const frame = { n: frames.length, displayWidth: width, displayHeight: height, closed: false, close() { this.closed = true; } };
    frames.push(frame);
    if (waiting.length) waiting.shift()({ value: frame, done: false }); else buffered.push(frame);
  };
  w.message({ type: "init-readable", readable });
  await sleep(5);
  assert.equal(w.sent("reading").length, 1);
  w.message({ type: "start", id: 4 });
  send(1280, 720);
  send(640, 480);
  await sleep(10);
  assert.deepEqual(w.sent("frame").map((m) => [m.id, m.bitmap.n, ...m.bitmap.crop]), [[4, 0, 160, 0, 960, 720], [4, 1, 0, 0, 640, 480]]);
  assert.ok(frames.every((f) => f.closed));
});

test("errors are reported with their real name and message, from either init", async () => {
  const bad = await scope();
  globalThis.MediaStreamTrackProcessor = class { constructor() { const e = new TypeError("Failed to construct 'MediaStreamTrackProcessor': bad track"); throw e; } };
  bad.message({ type: "init", track: {} });
  await sleep(5);
  assert.deepEqual(bad.sent("error"), [{ type: "error", name: "TypeError", message: "Failed to construct 'MediaStreamTrackProcessor': bad track" }]);
  const noReadable = await scope();
  noReadable.message({ type: "init-readable", readable: null });
  await sleep(5);
  assert.equal(noReadable.sent("error")[0].name, "TypeError");
  assert.equal(noReadable.sent("reading").length, 0);
});
