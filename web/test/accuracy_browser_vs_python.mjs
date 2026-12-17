// Paired accuracy of the model on browser landmarks against Python landmarks, same clips, default and mirrored (V2).
// Local only. Reads data/web_check/py_landmarks_all and browser_all; true gloss from data/csv/test.csv by file name.
// Writes web/test/results_browser_accuracy.txt: aggregates only, no words, no file names.
// Dry run on other folders (nothing is written): set ACC_PY and ACC_BROWSER to two folders.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const dryRun = Boolean(process.env.ACC_PY || process.env.ACC_BROWSER);
const PY = resolve(process.env.ACC_PY ?? at("../../data/web_check/py_landmarks_all"));
const WEB = resolve(process.env.ACC_BROWSER ?? at("../../data/web_check/browser_all"));
const RESULTS = at("results_browser_accuracy.txt");
const ONNX = at("../models/stgcn_v1.onnx");
const GLOSSES = at("../models/gloss_list.txt");
const TEST_CSV = at("../../data/csv/test.csv");
const LIMIT = 2.0;               // G4: points of top-1 accuracy
const RESAMPLES = 2000;
const SEED = 42;

const clipsIn = (folder) => (existsSync(folder) ? readdirSync(folder).filter((f) => f.endsWith(".json") && f !== "order.json").sort() : []);
const python = clipsIn(PY);
const inBrowser = new Set(clipsIn(WEB));
const paired = python.filter((f) => inBrowser.has(f));
const skip = paired.length && [ONNX, GLOSSES, TEST_CSV].every(existsSync) ? false
  : "SKIPPED: no clips in both data/web_check/py_landmarks_all and browser_all (or web/models is missing); run " +
    "demo/export_py_landmarks_json.py --all, then web/batch.html; see web/README.md";

const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const sha = (data) => createHash("sha256").update(data).digest("hex");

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
  const at = (p / 100) * (sorted.length - 1);
  const low = Math.floor(at);
  return sorted[low] + (at - low) * ((sorted[low + 1] ?? sorted[low]) - sorted[low]);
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

test("accuracy on browser landmarks against Python landmarks, default and mirrored", { skip }, async (t) => {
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
  const found = Object.fromEntries(modes.map((m) => [m, { rows: [], diffs: [] }]));

  for (const [n, file] of paired.entries()) {
    const truth = gloss.get(file.slice(0, -5));
    assert.ok(glosses.includes(truth), `clip ${n + 1}: no true gloss in test.csv`);
    const clips = [json(resolve(PY, file)), json(resolve(WEB, file))].map((c) => {
      assert.equal(c.raw.length, c.T, `clip ${n + 1}: inconsistent file`);
      return { T: c.T, raw: Float64Array.from(c.raw.flat(2)) };
    });
    for (const mode of modes) {
      const out = [];
      for (const c of clips) out.push(await model.recognise(c.raw, c.T, { mirror: mode === "mirror", calibration: calibration[mode], glosses }));
      const [py, web] = out;                              // "no sign" counts as a wrong answer with an empty top 5
      const words = web.top5.map((x) => x.gloss);
      const top = (r) => r.top5[0]?.gloss ?? null;
      if (py.logits && web.logits) {
        for (let i = 0; i < py.logits.length; i++) found[mode].diffs.push(Math.abs(py.logits[i] - web.logits[i]));
      }
      found[mode].rows.push({
        okA: top(py) === truth, okB: top(web) === truth, agree: top(py) === top(web),
        overlap: py.top5.filter((x) => words.includes(x.gloss)).length,
        unsureSame: py.unsure === web.unsure && py.noSign === web.noSign,
        noSignA: py.noSign, noSignB: web.noSign,
      });
    }
    if ((n + 1) % 25 === 0) t.diagnostic(`${n + 1} of ${paired.length} clips`);
  }
  await model.release();

  const N = paired.length;
  const text = [
    "TOP-1 ACCURACY ON BROWSER LANDMARKS AGAINST PYTHON LANDMARKS, PAIRED, SAME CLIPS (G4, browser half)",
    "",
    `clips compared: ${N} of ${python.length} with Python landmarks; without a browser file: ${python.length - N}`,
    `SHA256 of the ONNX file: ${sha(onnx)}`,
    `SHA256 of web/js/model.js: ${sha(readFileSync(at("../js/model.js")))}; web/js/preprocess.js: ${sha(readFileSync(at("../js/preprocess.js")))}`,
    "True gloss: data/csv/test.csv. Calibration: demo/calibration.json (default), demo/calibration_mirror.json (mirror).",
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
  if (!dryRun) writeFileSync(RESULTS, text.join("\n"));
  else t.diagnostic("DRY RUN: results file not written");
  for (const line of text) if (line) t.diagnostic(line);
});
