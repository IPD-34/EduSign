// The port against the synthetic fixtures of demo/preprocess_fixture.json.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { preprocess, preprocessMirrored } from "../js/preprocess.js";

const fixture = JSON.parse(readFileSync(new URL("../../demo/preprocess_fixture.json", import.meta.url), "utf8"));
const TOLERANCE = 1e-5;

test("the fixture holds 4 synthetic cases", () => {
  assert.equal(fixture.synthetic, true);
  assert.equal(fixture.cases.length, 4);
});

for (const c of fixture.cases) {
  test(c.name, (t) => {
    const T = c.input_shape[0];
    const raw = Float64Array.from(c.input.flat(2));
    for (const [label, run, key] of [["default", preprocess, "preprocess"], ["mirrored", preprocessMirrored, "preprocess_mirrored"]]) {
      const got = run(raw, T);
      const expected = c[key].flat(2);
      assert.ok(got instanceof Float32Array);
      assert.equal(got.length, 2 * 128 * 27);
      assert.equal(expected.length, got.length);
      let worst = 0;
      for (let i = 0; i < got.length; i++) {
        const d = Math.abs(got[i] - expected[i]);
        if (!(d <= worst)) worst = d;                   // a NaN stays and fails
      }
      t.diagnostic(`${c.name} ${label}: max abs difference ${worst.toExponential(3)}`);
      assert.ok(worst < TOLERANCE, `${label}: ${worst}`);
    }
  });
}
