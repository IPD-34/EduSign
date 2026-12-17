// Where the points of a (synthetic) Holistic result land in the (T, 75, 2) array.
import test from "node:test";
import assert from "node:assert/strict";
import { frameFromResults } from "../js/layout.js";

const part = (count, base) => Array.from({ length: count }, (_, i) => ({ x: base + i, y: -(base + i), z: 99, visibility: 0.1 }));

test("pose, right hand and left hand land in their places; x and y only", () => {
  const frame = frameFromResults({
    poseLandmarks: part(33, 1000), rightHandLandmarks: part(21, 2000), leftHandLandmarks: part(21, 3000), faceLandmarks: part(468, 9000),
  });
  assert.equal(frame.length, 75);
  for (let i = 0; i < 33; i++) assert.deepEqual(frame[i], [1000 + i, -(1000 + i)]);
  for (let i = 0; i < 21; i++) assert.deepEqual(frame[33 + i], [2000 + i, -(2000 + i)]);
  for (let i = 0; i < 21; i++) assert.deepEqual(frame[54 + i], [3000 + i, -(3000 + i)]);
});

test("an undetected hand stays zero", () => {
  const noRight = frameFromResults({ poseLandmarks: part(33, 1000), leftHandLandmarks: part(21, 3000) });
  for (let i = 33; i < 54; i++) assert.deepEqual(noRight[i], [0, 0]);
  assert.deepEqual(noRight[54], [3000, -3000]);
  const noLeft = frameFromResults({ poseLandmarks: part(33, 1000), rightHandLandmarks: part(21, 2000), leftHandLandmarks: undefined });
  for (let i = 54; i < 75; i++) assert.deepEqual(noLeft[i], [0, 0]);
  assert.deepEqual(noLeft[53], [2020, -2020]);
});

test("nothing detected gives an all-zero frame", () => {
  assert.ok(frameFromResults({}).every(([x, y]) => x === 0 && y === 0));
});
