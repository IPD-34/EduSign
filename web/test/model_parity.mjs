// model.js with onnxruntime-web (wasm) in Node against the Python values of data/web_check/golden_logits.json.
// Local only. Writes web/test/results_web_parity.txt. The part above TIMING_MARKER depends only on the inputs; its
// SHA256 is printed on every run and the file is rewritten only when that part changes (so timings do not churn it).
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const FILES = {
  golden: at("../../data/web_check/golden_logits.json"),
  onnx: at("../models/stgcn_v1.onnx"),
  glosses: at("../models/gloss_list.txt"),
  recorded: at("../../demo/results_onnx_parity.txt"),
  results: at("results_web_parity.txt"),
};
const TIMING_MARKER = "=== TIMING (not part of the hashed section) ===";
const LOGIT_LIMIT = 1e-3;
const CONFIDENCE_LIMIT = 1e-4;
const WARMUP = 3;
const REPEATS = 5;
const missing = [FILES.golden, FILES.onnx, FILES.glosses, at("../../data/web_check/clip_00.json")].filter((f) => !existsSync(f));
const skip = missing.length
  ? "SKIPPED: data/web_check or web/models is missing; run: python demo/export_raw75.py, then python demo/export_golden_json.py"
  : false;
const sha = (data) => createHash("sha256").update(data).digest("hex");
const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const same = (a, b) => a.length === b.length && new Set([...a, ...b]).size === a.length;
const bestFirst = (logits) => Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, 5);

test("model.js against the golden logits, 20 clips, default and mirrored", { skip }, async (t) => {
  const { createModel } = await import("../js/model.js");
  const ort = await import("onnxruntime-web");
  const { preprocess, preprocessMirrored } = await import("../js/preprocess.js");

  const onnx = readFileSync(FILES.onnx);
  const recorded = readFileSync(FILES.recorded, "utf8").match(/([0-9a-f]{64})\s+weights\\stgcn_v1\.onnx/)[1];
  assert.equal(sha(onnx), recorded, "web/models/stgcn_v1.onnx is not the file of results_onnx_parity.txt");
  const glosses = readFileSync(FILES.glosses, "utf8").split(/\r?\n/).filter((w) => w !== "");
  const calibration = {
    default: json(at("../../demo/calibration.json")),
    mirror: json(at("../../demo/calibration_mirror.json")),
  };
  const golden = json(FILES.golden);
  assert.deepEqual(golden.calibration, calibration, "the golden file was made with other calibration values");
  const model = await createModel(onnx);
  const clips = golden.clips.map((_, n) => {
    const clip = json(at(`../../data/web_check/clip_${String(n).padStart(2, "0")}.json`));
    return { T: clip.T, raw: Float64Array.from(clip.raw.flat(2)) };
  });
  assert.equal(clips.length, 20);

  const rows = [];
  const summary = [];
  for (const mode of ["default", "mirror"]) {
    let worst = 0;
    let worstConfidence = 0;
    let top1 = 0;
    let top5 = 0;
    let flags = 0;
    let unsure = 0;
    for (let n = 0; n < clips.length; n++) {
      const { raw, T } = clips[n];
      const python = golden.clips[n][mode];
      const got = await model.recognise(raw, T, { mirror: mode === "mirror", calibration: calibration[mode], glosses });
      assert.equal(got.noSign, false);
      assert.equal(got.logits.length, python.logits.length);
      let d = 0;
      for (let i = 0; i < got.logits.length; i++) {
        const gap = Math.abs(got.logits[i] - python.logits[i]);
        if (!(gap <= d)) d = gap;
      }
      const dc = Math.abs(got.confidence - python.confidence);
      const js5 = bestFirst(got.logits);
      const py5 = bestFirst(python.logits);
      const first = js5[0] === py5[0] && got.top5[0].gloss === python.top5[0];
      const set = same(js5, py5) && same(got.top5.map((x) => x.gloss), python.top5);
      const flag = got.unsure === python.unsure;
      worst = Math.max(worst, d);
      worstConfidence = Math.max(worstConfidence, dc);
      top1 += first;
      top5 += set;
      flags += flag;
      unsure += got.unsure;
      rows.push(`${String(n).padStart(4)}${String(T).padStart(5)}  ${mode.padEnd(8)}${d.toExponential(2).padStart(11)}` +
        `${dc.toExponential(2).padStart(12)}${String(got.unsure).padStart(9)}${String(python.unsure).padStart(9)}` +
        `${(first ? "yes" : "NO").padStart(7)}${(set ? "yes" : "NO").padStart(10)}`);
    }
    const ok = worst < LOGIT_LIMIT && worstConfidence < CONFIDENCE_LIMIT && top1 === 20 && top5 === 20 && flags === 20;
    summary.push(`${mode.padEnd(8)}${worst.toExponential(2).padStart(13)}${worstConfidence.toExponential(2).padStart(14)}` +
      `${`${top1}/20`.padStart(8)}${`${top5}/20`.padStart(11)}${`${flags}/20`.padStart(14)}${`${unsure}/20`.padStart(9)}   ${ok ? "PASS" : "FAIL"}`);
  }
  for (const line of [...rows, ...summary]) t.diagnostic(line);
  assert.ok(summary.every((line) => line.endsWith("PASS")), summary.join("\n"));

  // timing: model only, inputs prepared beforehand
  const singles = clips.map((c) => preprocess(c.raw, c.T));
  const pairs = clips.map((c, n) => {
    const pair = new Float32Array(2 * singles[n].length);
    pair.set(singles[n], 0);
    pair.set(preprocessMirrored(c.raw, c.T), singles[n].length);
    return pair;
  });
  const timing = [];
  for (const [batch, inputs] of [[1, singles], [2, pairs]]) {
    for (const input of inputs.slice(0, WARMUP)) await model.logits(input, batch);
    const ms = [];
    for (let r = 0; r < REPEATS; r++) {
      for (const input of inputs) {
        const started = performance.now();
        await model.logits(input, batch);
        ms.push(performance.now() - started);
      }
    }
    const sorted = [...ms].sort((a, b) => a - b);
    const median = (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2;
    const mean = ms.reduce((a, b) => a + b, 0) / ms.length;
    const p95 = sorted[Math.ceil(0.95 * sorted.length) - 1];
    timing.push(`${String(batch).padStart(5)}${String(ms.length).padStart(6)}${median.toFixed(1).padStart(10)}${mean.toFixed(1).padStart(10)}${p95.toFixed(1).padStart(10)}`);
  }
  const threads = ort.env.wasm.numThreads;
  await model.release();

  const hashed = [
    "WEB PARITY: web/js/model.js WITH onnxruntime-web (wasm) IN NODE AGAINST THE PYTHON GOLDEN VALUES",
    "",
    `Node ${process.version}, onnxruntime-web ${json(at("../node_modules/onnxruntime-web/package.json")).version}`,
    `SHA256 web/models/stgcn_v1.onnx: ${sha(onnx)} (equals results_onnx_parity.txt)`,
    `SHA256 web/js/model.js: ${sha(readFileSync(at("../js/model.js")))}`,
    `SHA256 web/js/preprocess.js: ${sha(readFileSync(at("../js/preprocess.js")))}`,
    `SHA256 web/test/model_parity.mjs: ${sha(readFileSync(at("model_parity.mjs")))}`,
    "",
    `Limits: logits max abs difference < ${LOGIT_LIMIT} (G4), confidence < ${CONFIDENCE_LIMIT}; top-1 word, top-5 set and Unsure flag identical.`,
    "Python side: logits are data/v1_golden_logits.npz (PyTorch float64); confidence and Unsure come from live_v2.py's functions.",
    `${"mode".padEnd(8)}${"max |logit|".padStart(13)}${"max |conf|".padStart(14)}${"top-1".padStart(8)}${"top-5 set".padStart(11)}${"Unsure same".padStart(14)}${"unsure".padStart(9)}`,
    ...summary,
    "",
    "Per clip (differences JS - Python; clip = row of the golden list)",
    `${"clip".padStart(4)}${"T".padStart(5)}  ${"mode".padEnd(8)}${"max |logit|".padStart(11)}${"|conf|".padStart(12)}${"JS uns.".padStart(9)}${"Py uns.".padStart(9)}${"top-1".padStart(7)}${"top-5 set".padStart(10)}`,
    ...rows,
    "",
  ].join("\n");
  const times = [
    TIMING_MARKER,
    "Node, wasm, this machine, not a browser. Model only (no preprocessing), milliseconds.",
    `CPU: ${cpus()[0].model.trim()} (${cpus().length} logical processors); wasm threads: ${threads} (onnxruntime-web's default here)`,
    `${WARMUP} warm-up calls, then 20 clips x ${REPEATS} repeats per line. batch 2 = original and mirrored clip in one call.`,
    `${"batch".padStart(5)}${"n".padStart(6)}${"median".padStart(10)}${"mean".padStart(10)}${"p95".padStart(10)}`,
    ...timing,
    "",
  ].join("\n");

  const digest = sha(hashed);
  const old = existsSync(FILES.results) ? readFileSync(FILES.results, "utf8").split(TIMING_MARKER)[0] : null;
  if (old !== hashed) writeFileSync(FILES.results, hashed + times);
  t.diagnostic(`SHA256 of the results section above the timing marker: ${digest}`);
  t.diagnostic(old === hashed ? "results file unchanged (its hashed section is identical)" : "results file written");
  for (const line of times.split("\n")) if (line) t.diagnostic(line);
});

test("no hands: no sign, and the model is not asked", { skip }, async () => {
  const { createModel } = await import("../js/model.js");
  const model = await createModel(readFileSync(FILES.onnx));
  const got = await model.recognise(new Float64Array(10 * 75 * 2), 10, { glosses: [] });
  assert.deepEqual([got.noSign, got.top5, got.confidence, got.unsure], [true, [], null, false]);
  await model.release();
});
