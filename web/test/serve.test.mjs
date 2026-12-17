// The local server: 127.0.0.1 only, the headers, and what it will not serve.
import test from "node:test";
import assert from "node:assert/strict";
import { request } from "node:http";
import { fileFor, start } from "../serve.mjs";

const get = (port, path, headers = {}) => new Promise((done, fail) => {
  request({ host: "127.0.0.1", port, path, headers }, (response) => {
    response.resume();
    response.on("end", () => done(response));
  }).on("error", fail).end();
});

test("refuses any bind address other than 127.0.0.1", async () => {
  for (const host of ["0.0.0.0", "::", "::1", "localhost", "192.168.1.10"]) {
    await assert.rejects(start(0, host), /refusing to listen/);
  }
});

test("listens on 127.0.0.1, sends the headers, serves only what it should", async () => {
  const server = await start(0);
  const { address, port } = server.address();
  assert.equal(address, "127.0.0.1");
  const page = await get(port, "/");
  assert.equal(page.statusCode, 200);
  assert.equal(page.headers["cross-origin-opener-policy"], "same-origin");
  assert.equal(page.headers["cross-origin-embedder-policy"], "require-corp");
  const policy = page.headers["content-security-policy"];
  assert.match(policy, /default-src 'self'/);
  assert.doesNotMatch(policy, /https?:|\*|'unsafe-inline'|'unsafe-eval'/);
  for (const path of ["/js/extract.js", "/js/layout.js", "/js/mp4.js", "/mediapipe/holistic.js", "/mediapipe/pose_landmark_full.tflite"]) {
    assert.equal((await get(port, path)).statusCode, 200, path);
  }
  for (const path of ["/node_modules/onnxruntime-web/package.json", "/mediapipe/../../../package.json", "/..%2f.gitignore", "/.env"]) {
    assert.equal((await get(port, path)).statusCode, 404, path);
  }
  assert.equal((await get(port, "/", { Host: "example.invalid" })).statusCode, 403);
  server.close();
});

test("a path cannot leave the served folders", () => {
  for (const path of ["/../demo/calibration.json", "/%2e%2e/demo/live_v2.py", "/js/%5c..%5c..%5cREADME.md", "/mediapipe/..%2f..%2fonnxruntime-web/package.json"]) {
    assert.equal(fileFor(path), null, path);
  }
});
