// The port against preprocess_np.py on the 20 golden clips in data/web_check (local only, written by demo/export_raw75.py).
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { preprocess, preprocessMirrored } from "../js/preprocess.js";

const folder = new URL("../../data/web_check/", import.meta.url);
const LIMIT = 1e-5;
const skip = existsSync(folder) ? false : "SKIPPED: data/web_check is missing; run: python demo/export_raw75.py";

test("20 real clips, default and mirrored", { skip }, (t) => {
  const failures = [];
  for (let n = 0; n < 20; n++) {
    const name = `clip_${String(n).padStart(2, "0")}.json`;
    const clip = JSON.parse(readFileSync(new URL(name, folder), "utf8"));   // a missing file fails the test
    assert.equal(clip.raw.length, clip.T);
    const raw = Float64Array.from(clip.raw.flat(2));
    const worst = {};
    for (const [label, run, key] of [["default", preprocess, "preprocess"], ["mirrored", preprocessMirrored, "preprocess_mirrored"]]) {
      const got = run(raw, clip.T);
      const expected = clip[key].flat(2);
      assert.equal(got.length, expected.length);
      let d = 0;
      for (let i = 0; i < got.length; i++) {
        const gap = Math.abs(got[i] - expected[i]);
        if (!(gap <= d)) d = gap;
      }
      worst[label] = d;
      if (!(d < LIMIT)) failures.push(`${name} ${label}: ${d}`);
    }
    t.diagnostic(`${name} (T=${clip.T}): default ${worst.default.toExponential(3)}, mirrored ${worst.mirrored.toExponential(3)}`);
  }
  assert.deepEqual(failures, []);
});
