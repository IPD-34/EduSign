// Browser MediaPipe landmarks (data/web_check/browser_landmarks, made by extract.html) against the Python ones
// (data/web_check/py_landmarks, made by demo/export_py_landmarks_json.py). Local only. Clips are printed as clip_01..10.
// results_landmark_compare.txt gets the pooled summary only, and only when all clips are there.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const PY = at("../../data/web_check/py_landmarks/");
const WEB = at("../../data/web_check/browser_landmarks/");
const RESULTS = at("results_landmark_compare.txt");
const PARTS = { pose: [0, 33], right: [33, 54], left: [54, 75] };
const json = (path) => JSON.parse(readFileSync(path, "utf8"));
const order = existsSync(`${PY}order.json`) ? json(`${PY}order.json`) : [];
const present = order.filter((stem) => existsSync(`${WEB}${stem}.json`));
const skip = present.length ? false
  : "SKIPPED: no browser files in data/web_check/browser_landmarks (run demo/export_py_landmarks_json.py, then extract.html; see web/README.md)";

const seen = (frame, [from, to]) => frame.slice(from, to).some(([x, y]) => x !== 0 || y !== 0);
const mean = (v) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN);
const median = (v) => {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b);
  return (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2;
};
const num = (x) => (Number.isNaN(x) ? "-" : x.toFixed(4));
const percent = (n, d) => (d ? `${((100 * n) / d).toFixed(1)}%` : "-");

// adds |x| and |y| differences between one part of a browser frame and one part of a Python frame
function add(into, web, py, webPart, pyPart) {
  for (let k = 0; k < PARTS[webPart][1] - PARTS[webPart][0]; k++) {
    const a = web[PARTS[webPart][0] + k];
    const b = py[PARTS[pyPart][0] + k];
    into.x.push(Math.abs(a[0] - b[0]));
    into.y.push(Math.abs(a[1] - b[1]));
  }
}

function empty() {
  const stats = { pyFrames: 0, webFrames: 0, overlap: 0 };
  for (const part of Object.keys(PARTS)) stats[part] = { py: 0, web: 0, both: 0, x: [], y: [] };
  for (const hand of ["left", "right"]) stats[`${hand}Swap`] = { same: { x: [], y: [], n: 0 }, other: { x: [], y: [], n: 0 } };
  return stats;
}

function compare(stats, web, py) {
  const aligned = Math.abs(web.length - py.length) <= 2;
  const n = aligned ? Math.min(web.length, py.length) : 0;
  stats.pyFrames += py.length;
  stats.webFrames += web.length;
  stats.overlap += n;
  for (const [part, range] of Object.entries(PARTS)) {
    stats[part].py += py.filter((f) => seen(f, range)).length;
    stats[part].web += web.filter((f) => seen(f, range)).length;
    for (let t = 0; t < n; t++) {
      if (!seen(web[t], range) || !seen(py[t], range)) continue;
      stats[part].both += 1;
      add(stats[part], web[t], py[t], part, part);
    }
  }
  for (const [hand, other] of [["left", "right"], ["right", "left"]]) {
    for (let t = 0; t < n; t++) {
      if (!seen(web[t], PARTS[hand])) continue;
      for (const [key, pyPart] of [["same", hand], ["other", other]]) {
        if (!seen(py[t], PARTS[pyPart])) continue;
        stats[`${hand}Swap`][key].n += 1;
        add(stats[`${hand}Swap`][key], web[t], py[t], hand, pyPart);
      }
    }
  }
  return aligned;
}

function lines(stats) {
  const out = [`  ${"part".padEnd(7)}${"Python".padStart(8)}${"browser".padStart(9)}${"both".padStart(8)}` +
    `${"mean |dx|".padStart(11)}${"mean |dy|".padStart(11)}${"med |dx|".padStart(10)}${"med |dy|".padStart(10)}`];
  for (const part of Object.keys(PARTS)) {
    const s = stats[part];
    out.push(`  ${part.padEnd(7)}${percent(s.py, stats.pyFrames).padStart(8)}${percent(s.web, stats.webFrames).padStart(9)}` +
      `${percent(s.both, stats.overlap).padStart(8)}${num(mean(s.x)).padStart(11)}${num(mean(s.y)).padStart(11)}` +
      `${num(median(s.x)).padStart(10)}${num(median(s.y)).padStart(10)}`);
  }
  for (const hand of ["left", "right"]) {
    const { same, other } = stats[`${hand}Swap`];
    const d = (s) => mean([...s.x, ...s.y]);
    const verdict = !same.n && !other.n ? "no frames to compare"
      : !other.n || d(same) < d(other) ? "matches the SAME side (no swap)" : "matches the OTHER side (SWAPPED?)";
    out.push(`  browser ${hand} hand against Python ${hand}: ${num(d(same))} (${same.n} frames); against the other hand: ` +
      `${num(d(other))} (${other.n} frames): ${verdict}`);
  }
  return out;
}

test("browser landmarks against Python landmarks", { skip }, (t) => {
  const pooled = empty();
  let unaligned = 0;
  for (const stem of present) {
    const label = `clip_${String(order.indexOf(stem) + 1).padStart(2, "0")}`;
    const web = json(`${WEB}${stem}.json`);
    const py = json(`${PY}${stem}.json`);
    assert.equal(web.raw.length, web.T, `${label}: browser file is inconsistent`);
    assert.ok(web.raw.every((f) => f.length === 75 && f.every((p) => p.length === 2 && p.every(Number.isFinite))), `${label}: not (T, 75, 2)`);
    const one = empty();
    const aligned = compare(one, web.raw, py.raw);
    compare(pooled, web.raw, py.raw);
    unaligned += !aligned;
    t.diagnostic(`${label}: T Python ${py.T}, browser ${web.T}` + (aligned ? "" : " (differ by more than 2: no frame-by-frame comparison)"));
    for (const line of lines(one)) t.diagnostic(line);
  }
  const summary = [
    "BROWSER MEDIAPIPE (@mediapipe/holistic, JavaScript) AGAINST PYTHON MEDIAPIPE LANDMARKS, POOLED",
    "",
    `clips compared: ${present.length} of ${order.length}; clips whose T differs by more than 2 (excluded from differences): ${unaligned}`,
    `frames: Python ${pooled.pyFrames}, browser ${pooled.webFrames}, aligned by index ${pooled.overlap}`,
    "differences are absolute, in normalised image units (x / width, y / height), over frames where the part is detected in both",
    "",
    ...lines(pooled),
    "",
  ];
  for (const line of summary) if (line) t.diagnostic(line);
  if (present.length === order.length) writeFileSync(RESULTS, summary.join("\n"));
  else t.diagnostic(`results file not written: ${order.length - present.length} clips are still missing`);
});
