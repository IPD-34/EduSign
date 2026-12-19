// bench.html: the plain functions (numbers in, numbers or text out), so that Node can test them. No browser code here.

export const sum = (values) => values.reduce((s, v) => s + v, 0);

export const mean = (values) => (values.length ? sum(values) / values.length : NaN);

// linear interpolation between the ranked values (the numpy default); p in 0..100
export function percentile(values, p) {
  if (!values.length) return NaN;
  const sorted = Float64Array.from(values).sort();
  const where = (p / 100) * (sorted.length - 1);
  const low = Math.floor(where);
  return sorted[low] + (where - low) * ((sorted[low + 1] ?? sorted[low]) - sorted[low]);
}

export const median = (values) => percentile(values, 50);
export const p95 = (values) => percentile(values, 95);

export function summary(values) {
  return { n: values.length, median: median(values), mean: mean(values), p95: p95(values), min: Math.min(...values), max: Math.max(...values) };
}

// mulberry32: the same numbers for the same seed
export function seededFloats(count, seed) {
  let a = seed >>> 0;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    out[i] = (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;      // -1 .. 1
  }
  return out;
}

export const ms = (value) => (Number.isFinite(value) ? (value >= 100 ? value.toFixed(0) : value >= 10 ? value.toFixed(1) : value.toFixed(2)) : "n/a");

export const line = (label, s) => `${label}: n ${s.n}, median ${ms(s.median)} ms, mean ${ms(s.mean)} ms, p95 ${ms(s.p95)} ms, max ${ms(s.max)} ms`;

// "?threads=2" -> 2; only 1, 2 and 4 are asked for; anything else (or no value) is the default, null
export function requestedThreads(search) {
  const value = new URLSearchParams(search).get("threads");
  return value !== null && ["1", "2", "4"].includes(value) ? Number(value) : null;
}

// Bytes of what the page loaded, from its own resource timing entries ({ name, decodedBodySize }) of the page's origin.
// Groups: the ONNX file, onnxruntime-web (/ort/), MediaPipe (/mediapipe/, only the files that were fetched) and the page's JS (/js/).
export function sizesFrom(entries, origin) {
  const groups = { onnx: { files: 0, bytes: 0 }, ort: { files: 0, bytes: 0 }, mediapipe: { files: 0, bytes: 0 }, js: { files: 0, bytes: 0 } };
  const seen = new Set();
  for (const entry of entries) {
    if (!entry.name.startsWith(`${origin}/`) || seen.has(entry.name)) continue;
    seen.add(entry.name);
    const path = new URL(entry.name).pathname;
    const group = path.endsWith(".onnx") ? "onnx" : path.startsWith("/ort/") ? "ort" : path.startsWith("/mediapipe/") ? "mediapipe" : path.startsWith("/js/") ? "js" : null;
    if (!group) continue;
    groups[group].files += 1;
    groups[group].bytes += entry.decodedBodySize;
  }
  return groups;
}

const bytes = (n) => `${n} bytes (${(n / 1048576).toFixed(2)} MiB)`;

// The whole report as plain text. d: everything the page measured; it holds no video name and no frames.
export function buildReport(d) {
  const threads = d.threadsRequested === null ? "default (not set)" : String(d.threadsRequested);
  const used = d.threadsUsed;
  const effect = d.threadsRequested === null ? "" : used === d.threadsRequested
    ? " (the request matches what onnxruntime-web reports)"
    : ` (NOT the requested ${d.threadsRequested}: the request had no effect, or onnxruntime-web changed it)`;
  const lines = [
    "BENCHMARK, real browser, one page load",
    "",
    "== environment ==",
    `userAgent: ${d.userAgent}`,
    `hardwareConcurrency: ${d.hardwareConcurrency}`,
    `crossOriginIsolated: ${d.crossOriginIsolated}`,
    `SharedArrayBuffer: ${d.sharedArrayBuffer}; shared wasm memory: ${d.sharedMemory}; so wasm threads available: ${d.threadsAvailable}`,
    `ort wasm threads requested: ${threads}`,
    `ort wasm threads reported by onnxruntime-web after the first session (ort.env.wasm.numThreads): ${used}${effect}`,
    "The page cannot see the real thread pool; the reported value is what onnxruntime-web says it used.",
    "",
    "== sizes, fetched at run time, not the whole package (decoded body bytes of this page's own loads) ==",
    `ONNX file: ${bytes(d.sizes.onnx.bytes)}, ${d.sizes.onnx.files} file`,
    `onnxruntime-web: ${bytes(d.sizes.ort.bytes)}, ${d.sizes.ort.files} files`,
    `MediaPipe (/mediapipe/): ${bytes(d.sizes.mediapipe.bytes)}, ${d.sizes.mediapipe.files} files`,
    `page JS (/js/): ${bytes(d.sizes.js.bytes)}, ${d.sizes.js.files} files`,
    "",
    "== cold start ==",
    `fetch the ONNX file: ${ms(d.fetchOnnx)} ms`,
    `load the model into onnxruntime-web (first session, includes the wasm start): ${ms(d.loadModel)} ms`,
    `create MediaPipe Holistic and initialise it: ${ms(d.createHolistic)} ms`,
    `first frame through MediaPipe (frame 1 of the picked video): ${ms(d.firstFrame)} ms`,
    "",
    "== model inference, synthetic (2, 128, 27) input, fixed seed, 5 warm-up runs then 50 timed runs ==",
    line("batch 1 (default mode)", d.batch1),
    line("batch 2 (mirror mode)", d.batch2),
    "",
    "== MediaPipe per frame (same options as the live page), frames after the first, one after another ==",
    line("per frame", d.frames),
    "",
    "== the picked video, end to end ==",
    `video length: ${d.videoSeconds.toFixed(2)} s, ${d.frameCount} frames`,
    `extraction of all frames, MediaPipe time only: ${ms(d.extractSend)} ms, ${ms(d.extractSend / d.videoSeconds)} ms per video second (${(d.extractSend / 1000 / d.videoSeconds).toFixed(2)} x real time)`,
    `extraction of all frames, wall time including seeking: ${ms(d.extractWall)} ms, ${ms(d.extractWall / d.videoSeconds)} ms per video second`,
    d.answerNote ? d.answerNote : `frames ready to the final answer, default (batch 1): ${ms(d.answerDefault)} ms (${(d.answerDefault / 1000 / d.videoSeconds).toFixed(3)} x video length)`,
    d.answerNote ? null : `frames ready to the final answer, mirror (batch 2): ${ms(d.answerMirror)} ms (${(d.answerMirror / 1000 / d.videoSeconds).toFixed(3)} x video length)`,
    "The final answer is model.recognise(): preprocessing, the model call, the softmax and the top 5.",
    "",
    "Nothing was saved, downloaded or sent; no frame was stored or shown; the video name is not in this report.",
  ];
  return lines.filter((l) => l !== null).join("\n");
}
