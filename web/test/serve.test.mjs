// The local server: 127.0.0.1 only, the headers, and what it will not serve.
import test from "node:test";
import assert from "node:assert/strict";
import { request } from "node:http";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { HEADERS, HOST, ONNX_ROUTE, fileFor, onnxOverride, start } from "../serve.mjs";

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

// ---- EDUSIGN_ONNX: another model at the one route of the model, nothing else changed

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");
const fetchBody = (port, path) => new Promise((done, fail) => {
  request({ host: HOST, port, path }, (response) => {
    const parts = [];
    response.on("data", (c) => parts.push(c));
    response.on("end", () => done({ status: response.statusCode, headers: response.headers, body: Buffer.concat(parts) }));
  }).on("error", fail).end();
});
const scratch = () => mkdtempSync(join(tmpdir(), "onnx-override-"));

test("without EDUSIGN_ONNX the model route serves exactly the file on disk, as before", { skip: existsSync(here("../models/stgcn_v1.onnx")) ? false : "web/models/stgcn_v1.onnx is missing" }, async () => {
  assert.equal(onnxOverride({}), null);
  assert.equal(onnxOverride({ EDUSIGN_ONNX: "" }), null);
  assert.equal(fileFor(ONNX_ROUTE), here("../models/stgcn_v1.onnx"), "the default route is the generic one: web/models/stgcn_v1.onnx");
  const server = await start(0, HOST, {});
  const answer = await fetchBody(server.address().port, ONNX_ROUTE);
  server.close();
  assert.equal(answer.status, 200);
  assert.equal(sha(answer.body), sha(readFileSync(here("../models/stgcn_v1.onnx"))), "the served bytes are the file on disk");
});

test("with EDUSIGN_ONNX only the model route changes: same other files, same headers", async () => {
  const folder = scratch();
  try {
    const candidate = join(folder, "stgcn_v2_candidate_1.onnx");
    writeFileSync(candidate, Buffer.from("not a real model, only bytes"));
    const plain = await start(0, HOST, {});
    const other = await start(0, HOST, { EDUSIGN_ONNX: candidate }, folder);
    const [a, b] = [plain.address().port, other.address().port];
    const swapped = await fetchBody(b, ONNX_ROUTE);
    assert.equal(swapped.status, 200);
    assert.equal(swapped.body.toString(), "not a real model, only bytes");
    assert.equal(swapped.headers["content-type"], "application/octet-stream");
    for (const path of ["/live.html", "/bench.html", "/models/gloss_list.txt", "/demo/calibration.json", "/demo/calibration_mirror.json", "/js/model.js"]) {
      const [x, y] = [await fetchBody(a, path), await fetchBody(b, path)];
      assert.equal(y.status, x.status, path);
      assert.equal(sha(y.body), sha(x.body), path);
      assert.deepEqual(y.headers["content-security-policy"], x.headers["content-security-policy"], path);
    }
    assert.equal((await fetchBody(b, "/models/stgcn_v2_candidate_1.onnx")).status, 404, "the candidate is not served under its own name");
    assert.equal((await fetchBody(b, "/demo/stgcn_v2_candidate_1.onnx")).status, 404);
    plain.close();
    other.close();
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});

test("EDUSIGN_ONNX is refused at startup unless it is weights/stgcn_v2_<name>.onnx, with a clear message", async () => {
  const weights = scratch();
  const outside = scratch();
  try {
    writeFileSync(join(weights, "stgcn_v2_ok.onnx"), "x");
    writeFileSync(join(weights, "stgcn_v1.onnx"), "x");
    writeFileSync(join(weights, "stgcn_v2_UPPER.onnx"), "x");
    writeFileSync(join(weights, "stgcn_v2_bad-name.onnx"), "x");
    writeFileSync(join(weights, "stgcn_v2_ok.onnx.txt"), "x");
    mkdirSync(join(weights, "stgcn_v2_folder.onnx"));
    mkdirSync(join(weights, "sub"));
    writeFileSync(join(weights, "sub", "stgcn_v2_nested.onnx"), "x");
    writeFileSync(join(outside, "stgcn_v2_ok.onnx"), "x");
    assert.ok(onnxOverride({ EDUSIGN_ONNX: join(weights, "stgcn_v2_ok.onnx") }, weights).endsWith("stgcn_v2_ok.onnx"), "a good file is accepted");
    const bad = {
      "another name (v1)": join(weights, "stgcn_v1.onnx"),
      "upper case": join(weights, "stgcn_v2_UPPER.onnx"),
      "a character outside a-z0-9_": join(weights, "stgcn_v2_bad-name.onnx"),
      "not ending in .onnx": join(weights, "stgcn_v2_ok.onnx.txt"),
      "a folder": join(weights, "stgcn_v2_folder.onnx"),
      "a subfolder of weights": join(weights, "sub", "stgcn_v2_nested.onnx"),
      "outside weights": join(outside, "stgcn_v2_ok.onnx"),
      "outside weights by ..": join(weights, "..", join(outside, "stgcn_v2_ok.onnx").split(/[\\/]/).slice(-2).join("/")),
      "missing": join(weights, "stgcn_v2_missing.onnx"),
      "a relative name": "stgcn_v2_ok.onnx",
    };
    for (const [why, path] of Object.entries(bad)) {
      assert.throws(() => onnxOverride({ EDUSIGN_ONNX: path }, weights), /^Error: EDUSIGN_ONNX refused: /, why);
      await assert.rejects(start(0, HOST, { EDUSIGN_ONNX: path }, weights), /EDUSIGN_ONNX refused: .*stgcn_v2_<name>\.onnx/, why);
    }
    // the real weights folder: the real v1 model and a file elsewhere are refused (nothing is created or changed there)
    const realV1 = here("../../weights/stgcn_v1.onnx");
    await assert.rejects(start(0, HOST, { EDUSIGN_ONNX: realV1 }), /EDUSIGN_ONNX refused: the file name "stgcn_v1.onnx" does not match/);
    await assert.rejects(start(0, HOST, { EDUSIGN_ONNX: join(outside, "stgcn_v2_ok.onnx") }), /EDUSIGN_ONNX refused/);
  } finally {
    rmSync(weights, { recursive: true, force: true });
    rmSync(outside, { recursive: true, force: true });
  }
});

test("the CSP and the import map are unchanged: the policy still carries the hash of the inline import map of live.html and bench.html", () => {
  const importMap = (page) => /<script type="importmap">([\s\S]*?)<\/script>/.exec(readFileSync(here("../" + page), "utf8"))[1];
  const hash = (text) => "sha256-" + createHash("sha256").update(text).digest("base64");
  assert.match(HEADERS["Content-Security-Policy"], /'sha256-B\/wuPdNjfcdN21\+xWIYbElI7nSHCg8cU86jKqLqwBec='/);
  for (const page of ["live.html", "bench.html"]) assert.ok(HEADERS["Content-Security-Policy"].includes(hash(importMap(page))), page);
});
