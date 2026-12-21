// Tests of selfcheck.mjs on a FAKE web/ tree in a temp folder: fake model and gloss files (random bytes, fake ids), the real serve.mjs copied in as the server to start.
// Nothing real is read: no model, no gloss list, no node_modules of the project.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash, randomBytes } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { NODE_MAJOR, NODE_VERSION, checkBackend, checkNode, checkNoOutsideUrls, report, runChecks, scanFiles } from "../selfcheck.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const sha = (b) => createHash("sha256").update(b).digest("hex");

function fakeTree(options = {}) {
  const root = mkdtempSync(join(tmpdir(), "selfcheck-test-"));
  const put = (path, content) => {
    mkdirSync(join(root, ...path.split("/").slice(0, -1)), { recursive: true });
    writeFileSync(join(root, ...path.split("/")), content);
  };
  cpSync(join(WEB, "serve.mjs"), join(root, "serve.mjs"));
  put("app.html", "<!doctype html><title>fake 123-TEST 1</title><script type=\"module\" src=\"js/app.js\"></script>");
  put("js/app.js", "export const fake = 1;\n");
  put("js/model.js", options.model ?? "const s = await ort.InferenceSession.create(x, { executionProviders: [\"wasm\"] });\n");
  put("package-lock.json", JSON.stringify({ packages: { "node_modules/onnxruntime-web": { version: "9.9.9" }, "node_modules/@mediapipe/holistic": { version: "8.8.8" } } }));
  put("node_modules/onnxruntime-web/package.json", JSON.stringify({ version: options.ort ?? "9.9.9" }));
  put("node_modules/@mediapipe/holistic/package.json", JSON.stringify({ version: "8.8.8" }));
  const model = randomBytes(5000), gloss = randomBytes(300);
  if (!options.noModel) put("models/stgcn_v1.onnx", model);
  put("models/gloss_list.txt", gloss);
  return { root, model, gloss, modelSha: sha(model), glossSha: sha(gloss) };
}

function listing(dir) {
  const out = [];
  for (const e of readdirSync(dir, { withFileTypes: true, recursive: true })) out.push(join(e.parentPath ?? e.path, e.name) + ":" + (e.isFile() ? statSync(join(e.parentPath ?? e.path, e.name)).size : "d"));
  return out.sort();
}

const status = (results, name) => results.find((r) => r.name === name)?.status;
const refused = (port) => new Promise((done) => {
  const socket = connect(port, "127.0.0.1");
  socket.on("connect", () => { socket.destroy(); done(false); });
  socket.on("error", () => done(true));
});
const alive = (pid) => {
  try { process.kill(pid, 0); return true; } catch { return false; }
};

test("all checks pass on a good fake tree, and the server it started is stopped", async () => {
  const t = fakeTree();
  try {
    const { results, server } = await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    for (const r of results) assert.ok(["PASS", "WARN"].includes(r.status), `${r.name}: ${r.status} ${r.detail}`);
    for (const name of ["packages", "model file", "gloss list", "server start", "app page", "headers", "model served", "no outside address", "CPU backend", "server stopped"]) {
      assert.equal(status(results, name), "PASS", name);
    }
    assert.match(results.find((r) => r.name === "CPU backend").detail, /^CPU backend: js\/model\.js configures executionProviders \[wasm\]/);
    assert.ok(server.stopped);
    assert.ok(await refused(server.port), "nothing listens on the port any more");
    assert.equal(alive(server.pid), false, "the process is gone");
    const lines = report(results);
    assert.match(lines.at(-2), /^SELFCHECK: \d+ PASS, \d+ WARN, 0 FAIL$/);
    assert.match(lines.at(-1), /^Next: start the demo with  node serve\.mjs/);
    const text = lines.join("\n");
    assert.ok(!text.includes(t.root), "no path outside web/ is printed");
    assert.ok(!text.includes("TEST"), "no ids");
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("a wrong hash fails and says what to do; the right file is not blamed", async () => {
  const t = fakeTree();
  try {
    const wrong = "0".repeat(64);
    const { results } = await runChecks({ root: t.root, modelSha256: wrong, glossSha256: t.glossSha });
    assert.equal(status(results, "model file"), "FAIL");
    assert.match(results.find((r) => r.name === "model file").detail, /is not the expected 0{64}.*copy it again/);
    assert.equal(status(results, "gloss list"), "PASS");
    const bad = await runChecks({ root: t.root, modelSha256: "xyz", glossSha256: t.glossSha });
    assert.match(bad.results.find((r) => r.name === "model file").detail, /not 64 hex characters/);
    assert.match(report(results).at(-1), /^Next: fix the FAIL lines/);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("a missing model file fails, and so does a missing expected hash (the actual hash is printed with the instruction)", async () => {
  const t = fakeTree({ noModel: true });
  try {
    let run = await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    assert.equal(status(run.results, "model file"), "FAIL");
    assert.match(run.results.find((r) => r.name === "model file").detail, /models\/stgcn_v1\.onnx is missing/);
    assert.equal(status(run.results, "model served"), "FAIL", "the server answers 404 for it");
    assert.ok(run.server.stopped && await refused(run.server.port));
    writeFileSync(join(t.root, "models", "stgcn_v1.onnx"), t.model);
    run = await runChecks({ root: t.root, glossSha256: t.glossSha });
    const detail = run.results.find((r) => r.name === "model file");
    assert.equal(detail.status, "FAIL");
    assert.ok(detail.detail.includes(t.modelSha), "the actual hash is printed");
    assert.match(detail.detail, /--model-sha256 <hex> or put it in web\\selfcheck_expected\.json/);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("the expected hashes can come from selfcheck_expected.json; a flag wins over the file", async () => {
  const t = fakeTree();
  try {
    writeFileSync(join(t.root, "selfcheck_expected.json"), JSON.stringify({ model_sha256: t.modelSha, gloss_sha256: t.glossSha }));
    let run = await runChecks({ root: t.root });
    assert.equal(status(run.results, "model file"), "PASS");
    assert.equal(status(run.results, "gloss list"), "PASS");
    run = await runChecks({ root: t.root, modelSha256: "f".repeat(64) });
    assert.equal(status(run.results, "model file"), "FAIL");
    writeFileSync(join(t.root, "selfcheck_expected.json"), "{ not json");
    run = await runChecks({ root: t.root });
    assert.match(run.results.find((r) => r.name === "model file").detail, /cannot be read as JSON/);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("node: the major version must be 24 (FAIL), another 24.x is a WARN, 24.18.0 passes", () => {
  assert.equal(NODE_MAJOR, 24);
  assert.equal(NODE_VERSION, "24.18.0");
  assert.equal(checkNode("24.18.0").status, "PASS");
  assert.equal(checkNode("24.17.1").status, "WARN");
  assert.equal(checkNode("24.0.0").status, "WARN");
  assert.equal(checkNode("22.12.0").status, "FAIL");
  assert.equal(checkNode("25.1.0").status, "FAIL");
  assert.equal(checkNode("18.20.4").status, "FAIL");
});

test("packages: a missing or different onnxruntime-web fails, a missing node_modules fails", async () => {
  const t = fakeTree({ ort: "1.0.0" });
  try {
    const wrong = await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    assert.equal(status(wrong.results, "packages"), "FAIL");
    assert.match(wrong.results.find((r) => r.name === "packages").detail, /onnxruntime-web 1\.0\.0 is installed, the lock file pins 9\.9\.9/);
    rmSync(join(t.root, "node_modules"), { recursive: true });
    const none = await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    assert.match(none.results.find((r) => r.name === "packages").detail, /not installed \(run npm ci in web\\\)/);
    rmSync(join(t.root, "package-lock.json"));
    assert.match((await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha })).results.find((r) => r.name === "packages").detail, /package-lock\.json is missing/);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("an outside http(s) address in a page file fails; 127.0.0.1 addresses, node_modules, models, test and .mjs files do not count", () => {
  const t = fakeTree();
  try {
    writeFileSync(join(t.root, "js", "app.js"), "const a = 'http://127.0.0.1:8137/x'; const b = `https://127.0.0.1/y`;\n");
    writeFileSync(join(t.root, "serve.mjs"), "const u = `http://${HOST}`; 'https://example.invalid/a';\n");
    mkdirSync(join(t.root, "test"));
    writeFileSync(join(t.root, "test", "x.js"), "'https://example.invalid/b'");
    writeFileSync(join(t.root, "node_modules", "onnxruntime-web", "big.js"), "'https://example.invalid/c'");
    assert.equal(checkNoOutsideUrls(t.root).status, "PASS");
    assert.deepEqual(scanFiles(t.root).map((f) => f.slice(t.root.length + 1).replaceAll("\\", "/")), ["app.html", "js/app.js", "js/model.js"]);
    writeFileSync(join(t.root, "app.html"), "<link href=\"https://fonts.example.invalid/css\">");
    const bad = checkNoOutsideUrls(t.root);
    assert.equal(bad.status, "FAIL");
    assert.match(bad.detail, /app\.html: https:\/\/fonts\.example\.invalid/);
    writeFileSync(join(t.root, "app.html"), "<a href=\"http://127.0.0.1.evil.invalid/\">");
    assert.equal(checkNoOutsideUrls(t.root).status, "FAIL", "a look-alike host is not 127.0.0.1");
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("the backend line is taken from js/model.js: wasm passes, anything else fails, no setting fails", () => {
  const t = fakeTree();
  try {
    assert.equal(checkBackend(t.root).status, "PASS");
    writeFileSync(join(t.root, "js", "model.js"), "create(x, { executionProviders: ['wasm', 'webgpu'] })");
    const mixed = checkBackend(t.root);
    assert.equal(mixed.status, "FAIL");
    assert.match(mixed.detail, /executionProviders \[wasm, webgpu\]/);
    writeFileSync(join(t.root, "js", "model.js"), "create(x)");
    assert.match(checkBackend(t.root).detail, /backend is unknown/);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("the real js/model.js of this repository configures only the wasm (CPU) backend", () => {
  const result = checkBackend(WEB);
  assert.equal(result.status, "PASS", result.detail);
  assert.match(result.detail, /executionProviders \[wasm\]/);
});

test("a run writes nothing: the fake tree is unchanged afterwards and the source has no write calls", async () => {
  const t = fakeTree();
  try {
    const before = listing(t.root);
    await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    assert.deepEqual(listing(t.root), before);
    const source = readFileSync(join(WEB, "selfcheck.mjs"), "utf8");
    assert.doesNotMatch(source, /writeFile|appendFile|mkdirSync|createWriteStream|unlinkSync|rmSync|renameSync|copyFile|\bfetch\(|\.console\b/);
    const addresses = source.match(/https?:\/\/[^\s"'`)<>]+/g) ?? [];
    assert.deepEqual(addresses.filter((a) => !a.startsWith("http://127.0.0.1") && !a.includes("${HOST}")), [], "no address but this machine");
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});

test("a server that cannot start is reported, not hidden", async () => {
  const t = fakeTree();
  try {
    writeFileSync(join(t.root, "serve.mjs"), "process.exit(7);\n");
    const { results, server } = await runChecks({ root: t.root, modelSha256: t.modelSha, glossSha256: t.glossSha });
    assert.equal(status(results, "server"), "FAIL");
    assert.match(results.find((r) => r.name === "server").detail, /exit code 7/);
    assert.ok(server.stopped);
  } finally {
    rmSync(t.root, { recursive: true, force: true });
  }
});
