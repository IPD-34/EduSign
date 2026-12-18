// How much does the model's answer change between two browser extraction runs of the same clips, compared with Python landmarks?
// Local only. Python landmarks: data/poses/<clip>.npy (first 75 points, as demo/export_py_landmarks_json.py);
// browser run 1: data/web_check/browser_all; browser run 2: data/web_check/browser_all_run2 (the same batch page, run again).
// True gloss: data/csv/test.csv. Writes web/test/results_browser_run_variation.txt: aggregates only, no words, no file names.
// Dry run on other folders (nothing is written): set VAR_PY (folder of .npy), VAR_RUN1 and VAR_RUN2 (folders of .json).
// Skips cleanly when data/web_check/browser_all_run2 is missing. The tests of the plain functions below always run.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const dryRun = Boolean(process.env.VAR_PY || process.env.VAR_RUN1 || process.env.VAR_RUN2);
const PY = resolve(process.env.VAR_PY ?? at("../../data/poses"));
const RUN1 = resolve(process.env.VAR_RUN1 ?? at("../../data/web_check/browser_all"));
const RUN2 = resolve(process.env.VAR_RUN2 ?? at("../../data/web_check/browser_all_run2"));
const RESULTS = at("results_browser_run_variation.txt");
const ONNX = at("../models/stgcn_v1.onnx");
const GLOSSES = at("../models/gloss_list.txt");
const TEST_CSV = at("../../data/csv/test.csv");
const RESAMPLES = 2000;
const SEED = 42;
const POINTS = 75;               // pose 33 + hands 42; the .npy files hold 543 points per frame, the model uses the first 75
const WITHIN = 2.0;              // points: the line in the conclusion

// ---- plain functions (tested below with synthetic numbers)

function random(seed) {                                   // mulberry32, as accuracy_browser_vs_python.mjs
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function percentile(sorted, p) {                   // linear interpolation
  const where = (p / 100) * (sorted.length - 1);
  const low = Math.floor(where);
  return sorted[low] + (where - low) * ((sorted[low + 1] ?? sorted[low]) - sorted[low]);
}

// 95% percentile interval of 100 * mean(d), clips resampled with replacement: 2000 resamples, seed 42
export function bootstrap(d, { resamples = RESAMPLES, seed = SEED } = {}) {
  const next = random(seed);
  const means = new Float64Array(resamples);
  for (let r = 0; r < resamples; r++) {
    let sum = 0;
    for (let i = 0; i < d.length; i++) sum += d[Math.floor(next() * d.length)];
    means[r] = (100 * sum) / d.length;
  }
  means.sort();
  return [percentile(means, 2.5), percentile(means, 97.5)];
}

// per clip: 1 when the two top-1 answers are the same (two "no sign" answers, null, are the same answer), else 0
export const agreement = (a, b) => a.map((label, i) => Number(label === b[i]));

// number of words that are in both top-5 lists
export const overlap = (a, b) => a.filter((word) => b.includes(word)).length;

// "confident" is confidence >= threshold, "unsure" is confidence < threshold (as the page and live_v2.py)
// clips without a confidence (no sign in the Python run) are in neither group: they are returned in `none`
export function confidenceSplit(confidences, threshold) {
  const confident = [];
  const unsure = [];
  const none = [];
  confidences.forEach((c, i) => {
    if (c === null || c === undefined) none.push(i);
    else if (c < threshold) unsure.push(i);
    else confident.push(i);
  });
  return { confident, unsure, none };
}

// three groups of (nearly) equal size, lowest confidence first; ties are broken by clip order. Sizes: group k has
// indices from round(k*n/3) to round((k+1)*n/3) of the ranked clips, so 299 clips give 100, 99 and 100.
// Clips without a confidence are left out (returned in `none`).
export function confidenceThirds(confidences) {
  const none = [];
  const ranked = [];
  confidences.forEach((c, i) => (c === null || c === undefined ? none.push(i) : ranked.push(i)));
  ranked.sort((a, b) => confidences[a] - confidences[b] || a - b);
  const n = ranked.length;
  const cut = (k) => Math.round((k * n) / 3);
  return { groups: [0, 1, 2].map((k) => ranked.slice(cut(k), cut(k + 1))), none };
}

const mean = (values) => values.reduce((s, v) => s + v, 0) / values.length;

// run 1 vs run 2 agreement against Python vs run 1 agreement, in points (percentages given as 0-100)
export function withinLine(agreeRuns, agreePyRun1, limit = WITHIN) {
  const d = agreeRuns - agreePyRun1;
  const within = Math.abs(d) <= limit;
  return `run 1 vs run 2 agreement ${agreeRuns.toFixed(2)}% is ${within ? "WITHIN" : "NOT within"} ${limit.toFixed(1)} points of ` +
    `Python vs run 1 agreement ${agreePyRun1.toFixed(2)}% (difference ${d >= 0 ? "+" : ""}${d.toFixed(2)} points)`;
}

// a .npy file (version 1 or 2, little endian float64 or float32, C order) -> { T, raw } with raw (T, 75, 2) flat, as the page's JSON
export function readNpy(bytes) {
  const buffer = Buffer.from(bytes);
  assert.equal(buffer.subarray(0, 6).toString("latin1"), "\x93NUMPY", "not a .npy file");
  const major = buffer[6];
  const headerLength = major === 1 ? buffer.readUInt16LE(8) : buffer.readUInt32LE(8);
  const start = major === 1 ? 10 : 12;
  const header = buffer.subarray(start, start + headerLength).toString("latin1");
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1];
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  assert.ok(descr === "<f8" || descr === "<f4", `unsupported dtype ${descr}`);
  assert.equal(fortran, "False", "Fortran order is not supported");
  assert.ok(shape && shape.length === 3 && shape[2] === 2 && shape[1] >= POINTS, `unexpected shape ${shape}`);
  const [T, points] = shape;
  const size = descr === "<f8" ? 8 : 4;
  const data = new DataView(buffer.buffer, buffer.byteOffset + start + headerLength, T * points * 2 * size);
  const raw = new Float64Array(T * POINTS * 2);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < POINTS * 2; i++) {
      const at = (t * points * 2 + i) * size;
      raw[t * POINTS * 2 + i] = size === 8 ? data.getFloat64(at, true) : data.getFloat32(at, true);
    }
  }
  return { T, raw };
}

// ---- tests of the plain functions, synthetic numbers (no data, no model)

test("agreement, overlap and the bootstrap", () => {
  assert.deepEqual(agreement(["a", "b", null, "c"], ["a", "x", null, "c"]), [1, 0, 1, 1]);
  assert.deepEqual(agreement(["a", null], [null, "a"]), [0, 0]);
  assert.equal(overlap(["a", "b", "c", "d", "e"], ["c", "e", "x", "y", "z"]), 2);
  assert.equal(overlap([], ["a"]), 0);
  const [low, high] = bootstrap([1, 1, 1, 1, 1, 1, 1, 1]);
  assert.deepEqual([low, high], [100, 100], "all agree: the interval is a point");
  const d = [1, 0, 1, 0, 1, 0, 1, 0, 1, 1];
  const [l, h] = bootstrap(d);
  assert.ok(l < 60 && 60 < h && l >= 0 && h <= 100, `[${l}, ${h}] holds the mean 60`);
  assert.deepEqual(bootstrap(d), [l, h], "the same seed gives the same interval");
  assert.deepEqual(bootstrap([1, 0, 1, -1, 0]), bootstrap([1, 0, 1, -1, 0]), "differences of -1, 0, 1 work too");
  assert.equal(percentile([0, 10], 50), 5);
});

test("confidence split at the threshold, and three equal groups", () => {
  const c = [0.9, 0.2, 0.5, null, 0.5, 0.7, 0.1];
  assert.deepEqual(confidenceSplit(c, 0.5), { confident: [0, 2, 4, 5], unsure: [1, 6], none: [3] }, "0.5 is confident, below is unsure");
  const { groups, none } = confidenceThirds([0.9, 0.2, 0.5, null, 0.5, 0.7, 0.1]);
  assert.deepEqual(none, [3]);
  assert.deepEqual(groups, [[6, 1], [2, 4], [5, 0]], "lowest confidence first, ties in clip order");
  const many = Array.from({ length: 299 }, (_, i) => ((i * 37) % 299) / 299);
  const sizes = confidenceThirds(many).groups.map((g) => g.length);
  assert.deepEqual(sizes, [100, 99, 100]);
  assert.equal(sizes.reduce((s, n) => s + n, 0), 299);
  const all = confidenceThirds(many).groups.flat();
  assert.equal(new Set(all).size, 299, "every clip in exactly one group");
  const g = confidenceThirds(many).groups.map((idx) => idx.map((i) => many[i]));
  assert.ok(Math.max(...g[0]) <= Math.min(...g[1]) && Math.max(...g[1]) <= Math.min(...g[2]), "groups are ordered by confidence");
  assert.deepEqual(confidenceThirds([]).groups, [[], [], []]);
});

test("group agreement from synthetic answers", () => {
  // 6 clips: confidences, and the answers of Python / run 1 / run 2
  const conf = [0.95, 0.9, 0.6, 0.4, 0.2, 0.1];
  const py = ["a", "b", "c", "d", "e", "f"];
  const r1 = ["a", "b", "c", "x", "y", "f"];
  const r2 = ["a", "b", "z", "x", "w", "v"];
  const { groups } = confidenceThirds(conf);
  const rate = (a, b, idx) => (100 * mean(idx.map((i) => Number(a[i] === b[i])))).toFixed(1);
  assert.deepEqual(groups.map((g) => g.length), [2, 2, 2]);
  assert.deepEqual(groups.map((g) => rate(py, r1, g)), ["50.0", "50.0", "100.0"]);   // lowest third: clips 5 and 4
  assert.deepEqual(groups.map((g) => rate(r1, r2, g)), ["0.0", "50.0", "100.0"]);
  const { confident, unsure } = confidenceSplit(conf, 0.5);
  assert.deepEqual([confident.length, unsure.length], [3, 3]);
  assert.equal(rate(py, r2, confident), "66.7");
});

test("the conclusion line is computed from the two numbers", () => {
  assert.equal(withinLine(95.65, 94.98), "run 1 vs run 2 agreement 95.65% is WITHIN 2.0 points of Python vs run 1 agreement 94.98% (difference +0.67 points)");
  assert.match(withinLine(90, 94.98), /is NOT within 2\.0 points of .* \(difference -4\.98 points\)$/);
  assert.match(withinLine(96.5, 94.5), /is WITHIN/, "exactly 2 points counts as within");
});

test("readNpy reads a (T, 543, 2) float64 file and keeps the first 75 points", () => {
  const T = 2;
  const header = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 543, 2), }";
  const padded = header + " ".repeat(64 - ((10 + header.length + 1) % 64)) + "\n";
  const data = Buffer.alloc(T * 543 * 2 * 8);
  for (let i = 0; i < T * 543 * 2; i++) data.writeDoubleLE(i / 10, i * 8);
  const head = Buffer.alloc(10);
  head.write("\x93NUMPY", 0, "latin1");
  head[6] = 1;
  head.writeUInt16LE(padded.length, 8);
  const { T: t, raw } = readNpy(Buffer.concat([head, Buffer.from(padded, "latin1"), data]));
  assert.equal(t, 2);
  assert.equal(raw.length, 2 * 75 * 2);
  assert.equal(raw[0], 0);
  assert.equal(raw[149], 14.9);
  assert.equal(raw[150], (543 * 2) / 10, "frame 1 starts at its own first point");
  assert.throws(() => readNpy(Buffer.from("not numpy at all")), /not a \.npy file/);
});

// ---- the scoring (skipped without run 2; about 8 minutes for 299 clips)

const clipsIn = (folder, extension) => (existsSync(folder) ? readdirSync(folder).filter((f) => f.endsWith(extension) && f !== "order.json").map((f) => f.slice(0, -extension.length)).sort() : []);
const stems = clipsIn(PY, ".npy");
const in1 = new Set(clipsIn(RUN1, ".json"));
const in2 = new Set(clipsIn(RUN2, ".json"));
const clips = stems.filter((s) => in1.has(s) && in2.has(s));
const skip = !existsSync(RUN2) ? "SKIPPED: data/web_check/browser_all_run2 is missing (run web/batch.html a second time and save its files there)"
  : !clips.length || ![ONNX, GLOSSES, TEST_CSV].every(existsSync) ? "SKIPPED: no clip is in all three sources (data/poses, browser_all, browser_all_run2), or web/models is missing"
    : false;

const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const sha = (data) => createHash("sha256").update(data).digest("hex");

test("model answers on Python landmarks and two browser runs: agreement, accuracy, confidence groups", { skip }, async (t) => {
  const { createModel } = await import("../js/model.js");
  const glosses = readFileSync(GLOSSES, "utf8").split(/\r?\n/).filter((w) => w !== "");
  const csv = readFileSync(TEST_CSV, "utf8").split(/\r?\n/).map((line) => line.split(","));
  const column = (name) => csv[0].indexOf(name);
  const gloss = new Map(csv.slice(1).filter((r) => r.length > 1)
    .map((r) => [r[column("Video file")].replace(/\.[^.]*$/, ""), r[column("Gloss")].trim()]));
  const calibration = { default: json(at("../../demo/calibration.json")), mirror: json(at("../../demo/calibration_mirror.json")) };
  const onnx = readFileSync(ONNX);
  const model = await createModel(onnx);
  const modes = ["default", "mirror"];
  const sources = ["python", "run1", "run2"];
  const per = Object.fromEntries(modes.map((m) => [m, { truth: [], out: { python: [], run1: [], run2: [] } }]));

  const fromJson = (folder, stem, n, label) => {
    const c = json(resolve(folder, `${stem}.json`));
    assert.equal(c.raw.length, c.T, `clip ${n + 1}: inconsistent ${label} file`);
    return { T: c.T, raw: Float64Array.from(c.raw.flat(2)) };
  };
  for (const [n, stem] of clips.entries()) {
    const truth = gloss.get(stem);
    assert.ok(glosses.includes(truth), `clip ${n + 1}: no true gloss in test.csv`);
    const inputs = { python: readNpy(readFileSync(resolve(PY, `${stem}.npy`))), run1: fromJson(RUN1, stem, n, "run 1"), run2: fromJson(RUN2, stem, n, "run 2") };
    for (const mode of modes) {
      per[mode].truth.push(truth);
      for (const source of sources) {
        const c = inputs[source];
        per[mode].out[source].push(await model.recognise(c.raw, c.T, { mirror: mode === "mirror", calibration: calibration[mode], glosses }));
      }
    }
    if ((n + 1) % 25 === 0) t.diagnostic(`${n + 1} of ${clips.length} clips`);
  }
  await model.release();

  const N = clips.length;
  const top = (r) => r.top5[0]?.gloss ?? null;                       // "no sign" has no top 5: null, never the true gloss
  const pairs = [["python", "run1", "Python vs run 1"], ["python", "run2", "Python vs run 2"], ["run1", "run2", "run 1 vs run 2"]];
  const pct = (k, n = N) => `${((100 * k) / n).toFixed(2)}% (${k}/${n})`;
  const ci = (d) => bootstrap(d).map((v) => v.toFixed(2)).join(", ");
  const text = [
    "HOW MUCH THE MODEL'S ANSWER CHANGES BETWEEN TWO BROWSER EXTRACTION RUNS OF THE SAME CLIPS, COMPARED WITH PYTHON LANDMARKS",
    "",
    `clips in all three sources: ${N} (Python landmarks: ${stems.length}; in run 1: ${in1.size}; in run 2: ${in2.size})`,
    `SHA256 of the ONNX file: ${sha(onnx)}`,
    `SHA256 of web/test/browser_run_variation.mjs: ${sha(readFileSync(at("browser_run_variation.mjs")))}`,
    `SHA256 of web/js/model.js: ${sha(readFileSync(at("../js/model.js")))}; web/js/preprocess.js: ${sha(readFileSync(at("../js/preprocess.js")))}`,
    "Python landmarks: data/poses (first 75 points). Browser run 1: data/web_check/browser_all; run 2: data/web_check/browser_all_run2.",
    "True gloss: data/csv/test.csv. Calibration: demo/calibration.json (default), demo/calibration_mirror.json (mirror).",
    `CI: ${RESAMPLES} bootstrap resamples of the clips, seed ${SEED}, percentiles 2.5 and 97.5. "no sign" is a wrong answer and one answer of its own.`,
  ];
  for (const mode of modes) {
    const { truth, out } = per[mode];
    const tops = Object.fromEntries(sources.map((s) => [s, out[s].map(top)]));
    const right = Object.fromEntries(sources.map((s) => [s, tops[s].map((g, i) => Number(g === truth[i]))]));
    const agree = Object.fromEntries(pairs.map(([a, b]) => [`${a}|${b}`, agreement(tops[a], tops[b])]));
    const sum = (v) => v.reduce((s, x) => s + x, 0);
    text.push("", `=== ${mode} ===`, "", "a. top-1 accuracy");
    for (const [s, label] of [["python", "Python landmarks"], ["run1", "browser run 1"], ["run2", "browser run 2"]]) {
      text.push(`  ${label}: ${pct(sum(right[s]))}; no hand detected: ${out[s].filter((r) => r.noSign).length}`);
    }
    text.push("", "b. pairwise top-1 agreement, 95% bootstrap CI");
    for (const [a, b, label] of pairs) {
      const v = agree[`${a}|${b}`];
      text.push(`  ${label}: ${pct(sum(v))}, 95% CI [${ci(v)}]`);
    }
    const d = right.run2.map((x, i) => x - right.run1[i]);
    text.push("", "c. paired accuracy difference, run 2 minus run 1",
      `  ${(100 * sum(d) / N).toFixed(2)} points, 95% CI [${ci(d)}]`,
      `  discordant: run 1 right and run 2 wrong ${d.filter((x) => x === -1).length}; run 2 right and run 1 wrong ${d.filter((x) => x === 1).length}`);
    text.push("", "d. mean top-5 overlap (of 5) and mean logit difference |a - b| over all classes (clips with a hand in both)");
    for (const [a, b, label] of pairs) {
      const o = out[a].map((r, i) => overlap(r.top5.map((x) => x.gloss), out[b][i].top5.map((x) => x.gloss)));
      const logit = [];
      out[a].forEach((r, i) => {
        const other = out[b][i];
        if (r.logits && other.logits) for (let k = 0; k < r.logits.length; k++) logit.push(Math.abs(r.logits[k] - other.logits[k]));
      });
      text.push(`  ${label}: top-5 overlap ${mean(o).toFixed(2)}, logit difference ${logit.length ? mean(logit).toFixed(3) : "n/a"}`);
    }

    const threshold = calibration[mode].conf_threshold;
    const conf = out.python.map((r) => r.confidence);
    const rates = (idx) => pairs.map(([a, b, label]) => `${label} ${idx.length ? ((100 * sum(idx.map((i) => agree[`${a}|${b}`][i]))) / idx.length).toFixed(2) + "%" : "n/a"}`).join("; ");
    const split = confidenceSplit(conf, threshold);
    text.push("", `e. top-1 agreement by calibrated confidence of the Python-landmark run (conf_threshold ${threshold}); no-sign clips (no confidence) are in neither split`,
      `  confident (>= threshold), ${split.confident.length} clips: ${rates(split.confident)}`,
      `  Unsure (< threshold), ${split.unsure.length} clips: ${rates(split.unsure)}`,
      `  no sign in the Python run, ${split.none.length} clips: ${rates(split.none)}`);
    const { groups } = confidenceThirds(conf);
    ["lowest third", "middle third", "highest third"].forEach((name, k) => {
      const range = groups[k].length ? ` (confidence ${Math.min(...groups[k].map((i) => conf[i])).toFixed(3)} to ${Math.max(...groups[k].map((i) => conf[i])).toFixed(3)})` : "";
      text.push(`  ${name}, ${groups[k].length} clips${range}: ${rates(groups[k])}`);
    });
    const rate = (key) => (100 * sum(agree[key])) / N;
    text.push("", `f. ${withinLine(rate("run1|run2"), rate("python|run1"))}`);
  }
  text.push("");
  if (!dryRun) writeFileSync(RESULTS, text.join("\n"));
  else t.diagnostic("DRY RUN: results file not written");
  for (const line of text) if (line) t.diagnostic(line);
});
