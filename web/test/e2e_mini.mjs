// The model on the Python landmarks (a) and on the browser landmarks (b) of the same 10 clips, default and mirrored (V2).
// Local only. Words and file names are only printed; results_e2e_mini.txt holds pooled numbers and clip_01..clip_10.
// True gloss: the part of the clip's name after the first "-", without spaces and underscores, checked against data/csv/test.csv.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const PY = at("../../data/web_check/py_landmarks/");
const WEB = at("../../data/web_check/browser_landmarks/");
const RESULTS = at("results_e2e_mini.txt");
const ONNX = at("../models/stgcn_v1.onnx");
const GLOSSES = at("../models/gloss_list.txt");
const TEST_CSV = at("../../data/csv/test.csv");
const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const order = existsSync(`${PY}order.json`) ? json(`${PY}order.json`) : [];
const ready = order.length === 10 && [ONNX, GLOSSES, TEST_CSV].every(existsSync) &&
  order.every((s) => existsSync(`${PY}${s}.json`) && existsSync(`${WEB}${s}.json`));
const skip = ready ? false
  : "SKIPPED: the 10 clips are not in data/web_check/py_landmarks and browser_landmarks (or web/models is missing); see web/README.md";
const sha = (data) => createHash("sha256").update(data).digest("hex");
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;

const handSeen = (frame, from) => frame.slice(from, from + 21).some(([x, y]) => x !== 0 || y !== 0);
function handsDiffer(a, b) {
  if (a.length !== b.length) return true;
  return a.some((frame, t) => handSeen(frame, 33) !== handSeen(b[t], 33) || handSeen(frame, 54) !== handSeen(b[t], 54));
}

function pooled(label, rows) {
  const n = rows.length;
  if (!n) return `${label.padEnd(34)}  no clips`;
  return `${label.padEnd(34)}${String(n).padStart(6)}${`${rows.filter((r) => r.agree).length}/${n}`.padStart(12)}` +
    `${mean(rows.map((r) => r.overlap)).toFixed(2).padStart(13)}${mean(rows.map((r) => r.meanDiff)).toFixed(3).padStart(13)}` +
    `${Math.max(...rows.map((r) => r.maxDiff)).toFixed(3).padStart(12)}${`${rows.filter((r) => r.okA).length}/${n}`.padStart(12)}` +
    `${`${rows.filter((r) => r.okB).length}/${n}`.padStart(12)}`;
}

test("model on Python landmarks against browser landmarks, 10 clips, default and mirrored", { skip }, async (t) => {
  const { createModel } = await import("../js/model.js");
  const glosses = readFileSync(GLOSSES, "utf8").split(/\r?\n/).filter((w) => w !== "");
  const csv = readFileSync(TEST_CSV, "utf8").split(/\r?\n/).map((line) => line.split(","));
  const column = (name) => csv[0].indexOf(name);
  const truth = order.map((stem) => {
    const word = stem.slice(stem.indexOf("-") + 1).replace(/[ _]/g, "");
    const row = csv.find((r) => r[column("Video file")]?.replace(/\.[^.]*$/, "") === stem);
    assert.equal(row?.[column("Gloss")].trim(), word, "the word in the file name is not the CSV gloss");
    assert.ok(glosses.includes(word));
    return word;
  });
  const calibration = { default: json(at("../../demo/calibration.json")), mirror: json(at("../../demo/calibration_mirror.json")) };
  const onnx = readFileSync(ONNX);
  const model = await createModel(onnx);
  const clips = order.map((stem) => {
    const [a, b] = [json(`${PY}${stem}.json`), json(`${WEB}${stem}.json`)];
    for (const c of [a, b]) assert.equal(c.raw.length, c.T);
    return { a, b, differ: handsDiffer(a.raw, b.raw) };
  });

  const table = [];
  const perClip = [];
  const console_ = [];
  for (const mode of ["default", "mirror"]) {
    const rows = [];
    for (const [n, { a, b, differ }] of clips.entries()) {
      const run = (c) => model.recognise(Float64Array.from(c.raw.flat(2)), c.T, { mirror: mode === "mirror", calibration: calibration[mode], glosses });
      const [py, web] = [await run(a), await run(b)];
      assert.ok(!py.noSign && !web.noSign, `clip ${n + 1}: no hand in one pipeline`);
      let maxDiff = 0;
      let sum = 0;
      for (let i = 0; i < py.logits.length; i++) {
        const d = Math.abs(py.logits[i] - web.logits[i]);
        maxDiff = Math.max(maxDiff, d);
        sum += d;
      }
      const words = web.top5.map((x) => x.gloss);
      const row = {
        differ, maxDiff, meanDiff: sum / py.logits.length,
        agree: py.top5[0].gloss === web.top5[0].gloss,
        overlap: py.top5.filter((x) => words.includes(x.gloss)).length,
        okA: py.top5[0].gloss === truth[n],
        okB: web.top5[0].gloss === truth[n],
      };
      rows.push(row);
      const label = `clip_${String(n + 1).padStart(2, "0")}`;
      const numbers = `${(100 * py.confidence).toFixed(2).padStart(8)}${(100 * web.confidence).toFixed(2).padStart(8)}` +
        `${(row.agree ? "yes" : "NO").padStart(7)}${`${row.overlap}/5`.padStart(7)}${row.maxDiff.toFixed(3).padStart(9)}` +
        `${(row.okA ? "yes" : "no").padStart(6)}${(row.okB ? "yes" : "no").padStart(6)}${(differ ? "yes" : "no").padStart(8)}`;
      perClip.push(`${label}  ${mode.padEnd(8)}${numbers}`);
      console_.push(`${label} ${mode}: true ${truth[n]} | python ${py.top5[0].gloss} ${(100 * py.confidence).toFixed(2)}%${py.unsure ? " (Unsure)" : ""}` +
        ` | browser ${web.top5[0].gloss} ${(100 * web.confidence).toFixed(2)}%${web.unsure ? " (Unsure)" : ""}` +
        ` | top-1 ${row.agree ? "agree" : "DIFFER"} | top-5 overlap ${row.overlap}/5 | max logit diff ${row.maxDiff.toFixed(3)}`);
    }
    table.push(pooled(`${mode}, all clips`, rows));
    table.push(pooled(`${mode}, hand detection differs`, rows.filter((r) => r.differ)));
  }
  await model.release();

  const text = [
    "THE MODEL ON PYTHON LANDMARKS (a) AND ON BROWSER LANDMARKS (b), SAME 10 CLIPS",
    "",
    "10 clips is a small check of the two pipelines, not an accuracy measurement.",
    `SHA256 of the ONNX file: ${sha(onnx)}`,
    `SHA256 of web/js/model.js: ${sha(readFileSync(at("../js/model.js")))}; web/js/preprocess.js: ${sha(readFileSync(at("../js/preprocess.js")))}`,
    "Calibration: demo/calibration.json (default) and demo/calibration_mirror.json (mirror). Logit differences are |a - b|.",
    `"hand detection differs": on at least one frame one pipeline detects a hand and the other does not (${clips.filter((c) => c.differ).length} of 10 clips).`,
    "",
    `${"set".padEnd(34)}${"clips".padStart(6)}${"top-1 agree".padStart(12)}${"top-5 of 5".padStart(13)}${"mean |logit|".padStart(13)}` +
      `${"max |logit|".padStart(12)}${"correct (a)".padStart(12)}${"correct (b)".padStart(12)}`,
    ...table,
    "",
    "Per clip (conf = calibrated top-1 confidence, %)",
    `${"clip".padEnd(7)}  ${"mode".padEnd(8)}${"conf a".padStart(8)}${"conf b".padStart(8)}${"top-1".padStart(7)}${"top-5".padStart(7)}` +
      `${"max |d|".padStart(9)}${"ok a".padStart(6)}${"ok b".padStart(6)}${"hands≠".padStart(8)}`,
    ...perClip,
    "",
  ].join("\n");
  writeFileSync(RESULTS, text);
  for (const line of [...console_, ...text.split("\n")]) if (line) t.diagnostic(line);
});
