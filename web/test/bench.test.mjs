// bench.html: the statistics helpers, and static checks of the page (no console, no external URL, nothing stored, same options).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { buildReport, mean, median, p95, percentile, requestedThreads, seededFloats, sizesFrom, summary } from "../js/bench_stats.js";

const read = (path) => readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf8");

test("median, mean and p95 of known numbers", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
  assert.equal(mean([1, 2, 3, 6]), 3);
  assert.equal(p95([1, 2, 3, 4, 5]), 4.8);              // numpy.percentile([1..5], 95)
  const hundred = Array.from({ length: 100 }, (_, i) => i + 1);
  assert.ok(Math.abs(p95(hundred) - 95.05) < 1e-9);
  assert.equal(percentile([7], 95), 7);
  assert.equal(percentile([5, 1], 0), 1);
  assert.equal(percentile([5, 1], 100), 5);
  assert.ok(Number.isNaN(median([])) && Number.isNaN(mean([])));
});

test("the statistics do not depend on the order, and do not change the input", () => {
  const values = [9, 1, 8, 2, 7];
  assert.equal(median(values), 7);
  assert.deepEqual(values, [9, 1, 8, 2, 7]);
  assert.deepEqual(summary([2, 4, 6]), { n: 3, median: 4, mean: 4, p95: 5.8, min: 2, max: 6 });
});

test("the synthetic input: fixed seed, same numbers, in range, no data behind it", () => {
  const a = seededFloats(1000, 42);
  assert.deepEqual(a, seededFloats(1000, 42));
  assert.notDeepEqual(a, seededFloats(1000, 43));
  assert.ok(a.every((v) => v >= -1 && v < 1));
  assert.ok(Math.abs(mean(Array.from(a))) < 0.1);
});

test("threads: only 1, 2 and 4 are requested; no value is the default", () => {
  assert.equal(requestedThreads("?threads=1"), 1);
  assert.equal(requestedThreads("?threads=2"), 2);
  assert.equal(requestedThreads("?threads=4"), 4);
  for (const search of ["", "?threads=", "?threads=3", "?threads=0", "?threads=abc", "?other=2"]) assert.equal(requestedThreads(search), null);
});

test("sizes: grouped by place, only the page's own origin, each file once", () => {
  const origin = "http://127.0.0.1:8138";
  const entries = [
    { name: `${origin}/models/stgcn_v1.onnx`, decodedBodySize: 1000 },
    { name: `${origin}/ort/ort.wasm.min.mjs`, decodedBodySize: 10 },
    { name: `${origin}/ort/ort-wasm-simd-threaded.wasm`, decodedBodySize: 20 },
    { name: `${origin}/mediapipe/holistic.js`, decodedBodySize: 5 },
    { name: `${origin}/mediapipe/holistic.js`, decodedBodySize: 5 },
    { name: `${origin}/js/bench.js`, decodedBodySize: 3 },
    { name: `${origin}/bench.html`, decodedBodySize: 99 },
    { name: "http://example.invalid/js/x.js", decodedBodySize: 77 },
  ];
  const sizes = sizesFrom(entries, origin);
  assert.deepEqual(sizes, { onnx: { files: 1, bytes: 1000 }, ort: { files: 2, bytes: 30 }, mediapipe: { files: 1, bytes: 5 }, js: { files: 1, bytes: 3 } });
});

const stat = { n: 50, median: 1, mean: 2, p95: 3, max: 4 };
const data = (over) => ({
  userAgent: "UA", hardwareConcurrency: 8, crossOriginIsolated: true, sharedArrayBuffer: true, sharedMemory: true, threadsAvailable: true,
  threadsRequested: 2, threadsUsed: 2, sizes: { onnx: { files: 1, bytes: 1 }, ort: { files: 1, bytes: 1 }, mediapipe: { files: 1, bytes: 1 }, js: { files: 1, bytes: 1 } },
  fetchOnnx: 1, loadModel: 2, createHolistic: 3, firstFrame: 4, batch1: stat, batch2: stat, frames: stat, videoSeconds: 2, frameCount: 60,
  extractSend: 1000, extractWall: 1500, answerDefault: 10, answerMirror: 20, answerNote: "", ...over,
});

test("the report: one block of text with every item, the thread count actually used, no file name", () => {
  const text = buildReport(data({}));
  for (const part of ["userAgent: UA", "hardwareConcurrency: 8", "crossOriginIsolated: true", "wasm threads available: true", "requested: 2", "fetched at run time, not the whole package",
    "load the model into onnxruntime-web", "create MediaPipe Holistic", "first frame through MediaPipe", "batch 1 (default mode)", "batch 2 (mirror mode)",
    "per video second", "final answer, default (batch 1)", "final answer, mirror (batch 2)", "video length: 2.00 s"]) assert.ok(text.includes(part), part);
  assert.ok(text.includes("the request matches"));
  const ignored = buildReport(data({ threadsUsed: 1 }));
  assert.match(ignored, /NOT the requested 2/);
  assert.match(buildReport(data({ threadsRequested: null, threadsUsed: 4 })), /requested: default \(not set\)/);
  assert.match(buildReport(data({ answerNote: "No hand was detected" })), /No hand was detected/);
  assert.doesNotMatch(text, /\.mp4|\.onnx|gloss/i);
});

test("bench.js: the extraction options are a copy of holistic_extract.js and live.js", () => {
  const block = (code) => code.match(/const OPTIONS = \{[\s\S]*?\n\};/)[0].replace(/\s*\/\/[^\n]*/g, "");
  const original = block(read("../js/holistic_extract.js"));
  assert.ok(original.includes("modelComplexity: 1"));
  assert.equal(block(read("../js/bench.js")), original);
  assert.equal(block(read("../js/live.js")), original);
});

test("bench: no console, no external URL, nothing stored, sent or downloaded, only holistic.send is timed", () => {
  const files = { "bench.js": read("../js/bench.js"), "bench_stats.js": read("../js/bench_stats.js"), "bench.html": read("../bench.html") };
  for (const [name, code] of Object.entries(files)) {
    assert.doesNotMatch(code, /console\./, name);
    assert.doesNotMatch(code, /https?:\/\//, name);
    assert.doesNotMatch(code, /localStorage|sessionStorage|indexedDB|caches\.|document\.cookie|sendBeacon|XMLHttpRequest|WebSocket|download\s*=|\.href\s*=|new Blob|toDataURL|getImageData|drawImage/, name);
  }
  const code = files["bench.js"];
  assert.equal((code.match(/fetch\(/g) ?? []).length, 3, "the model, the word list and json()");
  assert.doesNotMatch(code, /file\.name|\.name\b.*report/, "the video name is never read");
  assert.match(code, /timed\(\(\) => holistic\.send\(\{ image: video \}\)\)/);
  assert.match(code, /ort\.env\.wasm\.numThreads = threadsRequested/);
  assert.match(code, /d\.threadsUsed = ort\.env\.wasm\.numThreads/);
  const page = files["bench.html"];
  assert.ok(page.includes('<script type="importmap">{"imports":{"onnxruntime-web":"/ort/ort.wasm.min.mjs"}}</script>'), "the line the CSP hash covers");
  assert.equal((page.match(/<script/g) ?? []).length, 3);
  assert.doesNotMatch(page, /\son[a-z]+=|style=/, "no inline handlers or styles (CSP)");
});
