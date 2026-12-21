// Paired accuracy of the model on browser landmarks against Python landmarks, default and mirrored (V2), pooled over two sets of clips:
// the original clips (browser landmarks in data/web_check/browser_all) and the extra test clips (data/web_check/browser_extra).
// Same method as accuracy_browser_vs_python.mjs: same ONNX file and calibration files, 2000 bootstrap resamples, seed 42,
// true gloss from data/csv/test.csv by file name.
// Python landmarks: data/poses/<clip>.npy (the original clips) and data/test_signers/poses/<clip>.npy (the extra clips), first 75 points,
// as demo/export_py_landmarks_json.py writes them. Only clips that have both a Python and a browser file are used.
// Local only. Writes web/test/results_browser_accuracy_pooled.txt: aggregates only, no words, no file names.
// Dry run on other folders (nothing is written): set POOL_PY and POOL_BROWSER to comma-separated folder lists.
// Another model: EDUSIGN_ONNX = a weights/stgcn_v2_<name>.onnx (the rules of serve.mjs), and optionally EDUSIGN_CALIBRATION and EDUSIGN_CALIBRATION_MIRROR =
// calibration .json files. Without them everything is as before. With any of them the results go to results_browser_accuracy_pooled_<tag>.txt,
// never to the tracked results_browser_accuracy_pooled.txt.
// Skips cleanly when data/web_check/browser_extra is missing or empty. The tests of the plain functions always run.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { onnxOverride } from "../serve.mjs";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const dryRun = Boolean(process.env.POOL_PY || process.env.POOL_BROWSER);
const list = (variable, fallback) => (process.env[variable] ? process.env[variable].split(",") : fallback).map((p) => resolve(p));
const PY = list("POOL_PY", [at("../../data/poses"), at("../../data/test_signers/poses")]);
const BROWSER = list("POOL_BROWSER", [at("../../data/web_check/browser_all"), at("../../data/web_check/browser_extra")]);
const EXTRA = BROWSER[BROWSER.length - 1];               // the folder that must exist and hold files
const DEFAULT_RESULTS = at("results_browser_accuracy_pooled.txt");
const DEFAULT_ONNX = at("../models/stgcn_v1.onnx");
const DEFAULT_CALIBRATION = [at("../../demo/calibration.json"), at("../../demo/calibration_mirror.json")];

// The model files of this run. An environment variable that is set but wrong throws (it never falls back to the default silently).
export function modelSettings(env = process.env, weights = undefined) {
  const onnx = onnxOverride(env, weights);
  const given = [env.EDUSIGN_CALIBRATION, env.EDUSIGN_CALIBRATION_MIRROR].map((p) => (p ? resolve(p) : null));
  given.forEach((p, i) => {
    if (p && !existsSync(p)) throw new Error(`${i ? "EDUSIGN_CALIBRATION_MIRROR" : "EDUSIGN_CALIBRATION"}: the file does not exist`);
  });
  const custom = Boolean(onnx || given[0] || given[1]);
  const tag = [onnx && basename(onnx, ".onnx"), (given[0] || given[1]) && "custom_calibration"].filter(Boolean).join("_");
  return {
    custom, onnx: onnx ?? DEFAULT_ONNX, calibration: [given[0] ?? DEFAULT_CALIBRATION[0], given[1] ?? DEFAULT_CALIBRATION[1]],
    results: custom ? at(`results_browser_accuracy_pooled_${tag}.txt`) : DEFAULT_RESULTS,
  };
}
const SETTINGS = modelSettings();
const ONNX = SETTINGS.onnx;
const GLOSSES = at("../models/gloss_list.txt");
const TEST_CSV = at("../../data/csv/test.csv");
const LIMIT = 2.0;               // G4: points of top-1 accuracy
const RESAMPLES = 2000;
const SEED = 42;
const POINTS = 75;               // pose 33 + hands 42; the .npy files hold 543 points per frame, the model uses the first 75

// ---- plain functions (the first four are those of accuracy_browser_vs_python.mjs)

function random(seed) {                                   // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function percentile(sorted, p) {                          // linear interpolation
  const where = (p / 100) * (sorted.length - 1);
  const low = Math.floor(where);
  return sorted[low] + (where - low) * ((sorted[low + 1] ?? sorted[low]) - sorted[low]);
}

// 95% percentile interval of 100 * mean(d), clips resampled with replacement
function bootstrap(d) {
  const next = random(SEED);
  const means = new Float64Array(RESAMPLES);
  for (let r = 0; r < RESAMPLES; r++) {
    let sum = 0;
    for (let i = 0; i < d.length; i++) sum += d[Math.floor(next() * d.length)];
    means[r] = (100 * sum) / d.length;
  }
  means.sort();
  return [percentile(means, 2.5), percentile(means, 97.5)];
}

function gate(difference, [low, high]) {
  const pass = Math.abs(difference) <= LIMIT;
  const inside = low >= -LIMIT && high <= LIMIT;
  const outside = low > LIMIT || high < -LIMIT;
  const note = pass
    ? (inside ? "the whole interval is within 2 points" : "the interval reaches beyond 2 points: TOO WIDE to rule out a difference larger than 2 points")
    : (outside ? "the whole interval is beyond 2 points" : "the interval reaches inside 2 points: TOO WIDE to separate the difference from 2 points");
  return `G4 ${pass ? "PASS" : "FAIL"}: |difference| ${Math.abs(difference).toFixed(2)} points (limit ${LIMIT.toFixed(1)}), ` +
    `95% CI [${low.toFixed(2)}, ${high.toFixed(2)}]; ${note}`;
}

// a .npy file (version 1 or 2, little endian float64 or float32, C order) -> { T, raw } with raw (T, 75, 2) flat
function readNpy(bytes) {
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
      const offset = (t * points * 2 + i) * size;
      raw[t * POINTS * 2 + i] = size === 8 ? data.getFloat64(offset, true) : data.getFloat32(offset, true);
    }
  }
  return { T, raw };
}

// The clips to score: a clip is used when some Python folder has <clip>.npy and some browser folder has <clip>.json.
// Returns [{ stem, py, web, set }] sorted by name; set is the index of the browser folder (0 original, 1 extra).
// A clip name found in two folders of one kind is an error: the pool would count it twice.
export function poolClips(pyFolders, webFolders) {
  const index = (folders, extension) => {
    const found = new Map();
    folders.forEach((folder, set) => {
      if (!existsSync(folder)) return;
      for (const f of readdirSync(folder)) {
        if (!f.endsWith(extension) || f === "order.json") continue;
        const stem = f.slice(0, -extension.length);
        if (found.has(stem)) throw new Error(`a clip is in two ${extension} folders`);
        found.set(stem, { path: resolve(folder, f), set });
      }
    });
    return found;
  };
  const py = index(pyFolders, ".npy");
  const web = index(webFolders, ".json");
  return [...web.keys()].filter((stem) => py.has(stem)).sort()
    .map((stem) => ({ stem, py: py.get(stem).path, web: web.get(stem).path, set: web.get(stem).set }));
}

// ---- tests of the plain functions (synthetic; no data, no model)

test("poolClips: only clips with both a Python and a browser file, from both browser folders, each once", () => {
  const root = mkdtempSync(resolve(tmpdir(), "pool-"));
  try {
    const dir = (name, files) => {
      const folder = resolve(root, name);
      mkdirSync(folder);
      for (const f of files) writeFileSync(resolve(folder, f), "");
      return folder;
    };
    const py1 = dir("py1", ["a.npy", "b.npy", "c.npy"]);
    const py2 = dir("py2", ["d.npy", "e.npy"]);
    const web1 = dir("web1", ["a.json", "b.json", "order.json", "zzz.json"]);   // zzz: no Python file
    const web2 = dir("web2", ["d.json", "x.txt"]);                              // e: no browser file
    const pooled = poolClips([py1, py2], [web1, web2]);
    assert.deepEqual(pooled.map((c) => [c.stem, c.set]), [["a", 0], ["b", 0], ["d", 1]]);
    assert.ok(pooled[2].py.endsWith("d.npy") && pooled[2].web.endsWith("d.json"));
    assert.deepEqual(poolClips([py1, py2], [web1, resolve(root, "missing")]).map((c) => c.stem), ["a", "b"], "a missing folder adds nothing");
    const twice = dir("web3", ["a.json"]);
    assert.throws(() => poolClips([py1, py2], [web1, twice]), /two \.json folders/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("the G4 line: 2.0-point rule and the TOO WIDE message", () => {
  assert.match(gate(0.5, [-1, 1.5]), /^G4 PASS: .* the whole interval is within 2 points$/);
  assert.match(gate(0.5, [-1, 2.5]), /^G4 PASS: .* TOO WIDE to rule out a difference larger than 2 points$/);
  assert.match(gate(3, [2.5, 3.5]), /^G4 FAIL: .* the whole interval is beyond 2 points$/);
  assert.match(gate(2.5, [1.5, 3.5]), /^G4 FAIL: .* TOO WIDE to separate the difference from 2 points$/);
  const [low, high] = bootstrap([1, 0, 0, 1, 1, 0, 0, 0, 1, 0]);
  assert.ok(low < 40 && 40 < high);
  assert.deepEqual(bootstrap([0, 0, 0, 0]), [0, 0]);
});

test("readNpy reads a (T, 543, 2) float64 file and keeps the first 75 points", () => {
  const header = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 543, 2), }";
  const padded = header + " ".repeat(64 - ((10 + header.length + 1) % 64)) + "\n";
  const data = Buffer.alloc(2 * 543 * 2 * 8);
  for (let i = 0; i < 2 * 543 * 2; i++) data.writeDoubleLE(i / 10, i * 8);
  const head = Buffer.alloc(10);
  head.write("\x93NUMPY", 0, "latin1");
  head[6] = 1;
  head.writeUInt16LE(padded.length, 8);
  const { T, raw } = readNpy(Buffer.concat([head, Buffer.from(padded, "latin1"), data]));
  assert.equal(T, 2);
  assert.equal(raw.length, 2 * 75 * 2);
  assert.equal(raw[149], 14.9);
  assert.equal(raw[150], (543 * 2) / 10, "frame 1 starts at its own first point");
  assert.throws(() => readNpy(Buffer.from("not numpy at all")), /not a \.npy file/);
});

test("modelSettings: default files and the tracked results name; any other model writes under another name", () => {
  const plain = modelSettings({});
  assert.deepEqual([plain.custom, plain.onnx, plain.results], [false, DEFAULT_ONNX, DEFAULT_RESULTS]);
  assert.deepEqual(plain.calibration, DEFAULT_CALIBRATION);
  assert.equal(basename(plain.results), "results_browser_accuracy_pooled.txt");
  const root = mkdtempSync(resolve(tmpdir(), "settings-"));
  try {
    writeFileSync(resolve(root, "stgcn_v2_candidate.onnx"), "x");
    writeFileSync(resolve(root, "cal.json"), "{}");
    const v2 = modelSettings({ EDUSIGN_ONNX: resolve(root, "stgcn_v2_candidate.onnx") }, root);
    assert.equal(v2.custom, true);
    assert.equal(basename(v2.onnx), "stgcn_v2_candidate.onnx");
    assert.equal(basename(v2.results), "results_browser_accuracy_pooled_stgcn_v2_candidate.txt");
    assert.deepEqual(v2.calibration, DEFAULT_CALIBRATION, "the calibration files are the default ones unless named");
    const cal = modelSettings({ EDUSIGN_CALIBRATION: resolve(root, "cal.json") });
    assert.equal(cal.onnx, DEFAULT_ONNX);
    assert.equal(basename(cal.results), "results_browser_accuracy_pooled_custom_calibration.txt");
    assert.equal(basename(cal.calibration[0]), "cal.json");
    for (const settings of [v2, cal]) assert.notEqual(settings.results, DEFAULT_RESULTS);
    assert.throws(() => modelSettings({ EDUSIGN_CALIBRATION_MIRROR: resolve(root, "missing.json") }), /EDUSIGN_CALIBRATION_MIRROR: the file does not exist/);
    assert.throws(() => modelSettings({ EDUSIGN_ONNX: resolve(root, "stgcn_v1.onnx") }, root), /EDUSIGN_ONNX refused/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

// ---- the scoring (skipped without browser_extra; long for about 1000 clips)

const clips = poolClips(PY, BROWSER);
const extraFiles = existsSync(EXTRA) ? readdirSync(EXTRA).filter((f) => f.endsWith(".json")).length : 0;
const skip = !extraFiles ? "SKIPPED: data/web_check/browser_extra is missing or empty (run web/batch.html on data/videos_test_extra and pick that folder as output)"
  : !clips.length || ![ONNX, GLOSSES, TEST_CSV].every(existsSync) ? "SKIPPED: no clip has both Python and browser landmarks, or web/models is missing"
    : false;

const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const sha = (data) => createHash("sha256").update(data).digest("hex");

test("accuracy on browser landmarks against Python landmarks, pooled, default and mirrored", { skip }, async (t) => {
  const { createModel } = await import("../js/model.js");
  const glosses = readFileSync(GLOSSES, "utf8").split(/\r?\n/).filter((w) => w !== "");
  const csv = readFileSync(TEST_CSV, "utf8").split(/\r?\n/).map((line) => line.split(","));
  const column = (name) => csv[0].indexOf(name);
  const gloss = new Map(csv.slice(1).filter((r) => r.length > 1)
    .map((r) => [r[column("Video file")].replace(/\.[^.]*$/, ""), r[column("Gloss")].trim()]));
  const calibration = { default: json(SETTINGS.calibration[0]), mirror: json(SETTINGS.calibration[1]) };
  const onnx = readFileSync(ONNX);
  const model = await createModel(onnx);
  const modes = ["default", "mirror"];
  const found = Object.fromEntries(modes.map((m) => [m, { rows: [], diffs: [] }]));

  for (const [n, clip] of clips.entries()) {
    const truth = gloss.get(clip.stem);
    assert.ok(glosses.includes(truth), `clip ${n + 1}: no true gloss in test.csv`);
    const web = json(clip.web);
    assert.equal(web.raw.length, web.T, `clip ${n + 1}: inconsistent browser file`);
    const inputs = [readNpy(readFileSync(clip.py)), { T: web.T, raw: Float64Array.from(web.raw.flat(2)) }];
    for (const mode of modes) {
      const out = [];
      for (const c of inputs) out.push(await model.recognise(c.raw, c.T, { mirror: mode === "mirror", calibration: calibration[mode], glosses }));
      const [py, brw] = out;                              // "no sign" counts as a wrong answer with an empty top 5
      const words = brw.top5.map((x) => x.gloss);
      const top = (r) => r.top5[0]?.gloss ?? null;
      if (py.logits && brw.logits) {
        for (let i = 0; i < py.logits.length; i++) found[mode].diffs.push(Math.abs(py.logits[i] - brw.logits[i]));
      }
      found[mode].rows.push({
        okA: top(py) === truth, okB: top(brw) === truth, agree: top(py) === top(brw),
        overlap: py.top5.filter((x) => words.includes(x.gloss)).length,
        unsureSame: py.unsure === brw.unsure && py.noSign === brw.noSign,
        noSignA: py.noSign, noSignB: brw.noSign,
      });
    }
    if ((n + 1) % 50 === 0) t.diagnostic(`${n + 1} of ${clips.length} clips`);
  }
  await model.release();

  const N = clips.length;
  const fromOriginal = clips.filter((c) => c.set === 0).length;
  const text = [
    "TOP-1 ACCURACY ON BROWSER LANDMARKS AGAINST PYTHON LANDMARKS, PAIRED, SAME CLIPS, POOLED (G4, browser half)",
    "",
    `clips pooled: ${N} (browser_all: ${fromOriginal}; browser_extra: ${N - fromOriginal}); clips in browser_extra without Python landmarks: ${extraFiles - (N - fromOriginal)}`,
    `SHA256 of the ONNX file: ${sha(onnx)}`,
    `SHA256 of web/js/model.js: ${sha(readFileSync(at("../js/model.js")))}; web/js/preprocess.js: ${sha(readFileSync(at("../js/preprocess.js")))}`,
    `SHA256 of web/test/accuracy_browser_vs_python_pooled.mjs: ${sha(readFileSync(at("accuracy_browser_vs_python_pooled.mjs")))}`,
    "Python landmarks: data/poses and data/test_signers/poses (first 75 points). True gloss: data/csv/test.csv.",
    SETTINGS.custom ? `NON-DEFAULT MODEL FILES: ONNX ${basename(ONNX)}; calibration ${basename(SETTINGS.calibration[0])} (default), ${basename(SETTINGS.calibration[1])} (mirror), SHA256 ${sha(readFileSync(SETTINGS.calibration[0]))} and ${sha(readFileSync(SETTINGS.calibration[1]))}.`
      : "Calibration: demo/calibration.json (default), demo/calibration_mirror.json (mirror).",
    `Difference = browser minus Python, in points. CI: ${RESAMPLES} bootstrap resamples of the clips, seed ${SEED}, percentiles 2.5 and 97.5.`,
  ];
  for (const mode of modes) {
    const { rows, diffs } = found[mode];
    const count = (f) => rows.filter(f).length;
    const pct = (k) => `${((100 * k) / N).toFixed(2)}% (${k}/${N})`;
    const difference = (100 * (count((r) => r.okB) - count((r) => r.okA))) / N;
    const ci = bootstrap(rows.map((r) => Number(r.okB) - Number(r.okA)));
    const sorted = Float64Array.from(diffs).sort();
    const mean = sorted.reduce((s, v) => s + v, 0) / sorted.length;
    text.push("", `--- ${mode} ---`,
      `clips pooled: ${N}`,
      `top-1 accuracy, Python landmarks:  ${pct(count((r) => r.okA))}`,
      `top-1 accuracy, browser landmarks: ${pct(count((r) => r.okB))}`,
      `difference: ${difference.toFixed(2)} points, 95% CI [${ci[0].toFixed(2)}, ${ci[1].toFixed(2)}]`,
      `discordant: Python right and browser wrong ${count((r) => r.okA && !r.okB)}; browser right and Python wrong ${count((r) => r.okB && !r.okA)}`,
      `top-1 agreement: ${pct(count((r) => r.agree))}`,
      `mean top-5 overlap: ${(rows.reduce((s, r) => s + r.overlap, 0) / N).toFixed(2)} of 5`,
      `logit difference |a - b|, all classes and clips: mean ${mean.toFixed(3)}, 95th percentile ${percentile(sorted, 95).toFixed(3)}`,
      `Unsure flag agreement: ${pct(count((r) => r.unsureSame))}`,
      `no hand detected: Python ${count((r) => r.noSignA)}, browser ${count((r) => r.noSignB)} (counted as wrong)`,
      gate(difference, ci));
  }
  text.push("");
  if (!dryRun) writeFileSync(SETTINGS.results, text.join("\n"));
  else t.diagnostic("DRY RUN: results file not written");
  for (const line of text) if (line) t.diagnostic(line);
});
