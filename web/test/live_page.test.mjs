// live.html and its server: the MediaPipe options equal those of the offline extraction, the CSP matches the page, only the
// intended extra files are served, and the page code has nothing that stores or sends camera data.
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { request } from "node:http";
import { fileFor, start, HEADERS } from "../serve.mjs";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const get = (port, path) => new Promise((done, fail) => {
  request({ host: "127.0.0.1", port, path }, (response) => {
    response.resume();
    response.on("end", () => done(response));
  }).on("error", fail).end();
});

test("live.js uses the MediaPipe options of holistic_extract.js", () => {
  const block = (source) => source.match(/const OPTIONS = \{[\s\S]*?\n\};/)[0].replace(/\s*\/\/.*$/gm, "").replace(/\s+/g, " ");
  assert.equal(block(read("../js/live.js")), block(read("../js/holistic_extract.js")));
  assert.match(block(read("../js/live.js")), /modelComplexity: 1,.*smoothLandmarks: true,.*minDetectionConfidence: 0\.5, minTrackingConfidence: 0\.5/);
});

test("the CSP allows exactly the one inline script of live.html and of app.html, their import map", () => {
  for (const page of ["../live.html", "../app.html"]) {
    const html = read(page);
    const inline = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)];
    assert.equal(inline.length, 1, page);
    assert.match(html, /<script type="importmap">/);
    const hash = createHash("sha256").update(inline[0][1]).digest("base64");
    assert.ok(HEADERS["Content-Security-Policy"].includes(`'sha256-${hash}'`), `the hash of the import map of ${page} is not in the CSP`);
    assert.doesNotMatch(html, /\sstyle=|\son[a-z]+=/, "inline styles or handlers would be blocked by the CSP");
  }
  assert.doesNotMatch(HEADERS["Content-Security-Policy"], /'unsafe-inline'|'unsafe-eval'|https?:|\*/);
  assert.equal(HEADERS["Permissions-Policy"], undefined, "no header that could block the camera");
});

test("the extra files are served, nothing else beside them", async () => {
  const server = await start(0);
  const { port } = server.address();
  for (const path of ["/live.html", "/live.css", "/app.html", "/app.css", "/js/live.js", "/js/live_main.js", "/js/app.js", "/js/live_logic.js", "/js/capture_worker.js", "/js/model.js", "/models/stgcn_v1.onnx", "/models/gloss_list.txt",
    "/demo/calibration.json", "/demo/calibration_mirror.json", "/ort/ort.wasm.min.mjs", "/ort/ort-wasm-simd-threaded.mjs", "/ort/ort-wasm-simd-threaded.wasm"]) {
    assert.equal((await get(port, path)).statusCode, 200, path);
  }
  for (const path of ["/demo/live_v2.py", "/demo/calibration_val.json", "/demo/../README.md", "/demo/%2e%2e/README.md", "/ort/ort.node.min.js",
    "/ort/../package.json", "/ort/..%2fpackage.json", "/ort/package.json", "/node_modules/onnxruntime-web/dist/ort.wasm.min.mjs"]) {
    assert.equal((await get(port, path)).statusCode, 404, path);
  }
  server.close();
  assert.equal(fileFor("/demo/calibration.json").endsWith("calibration.json"), true);
});

test("live.js and live.html: relative requests only, nothing stored, saved or logged", () => {
  const code = ["live.js", "live_logic.js", "capture_worker.js", "live_main.js", "app.js", "tabs.js"].map((f) => read(`../js/${f}`)).join("\n");
  const page = read("../live.html") + read("../app.html");
  assert.doesNotMatch(code + page, /https?:\/\/|\/\/[a-z0-9.-]+\.[a-z]{2,}/i);
  assert.doesNotMatch(code, /console\.|localStorage|sessionStorage|indexedDB|XMLHttpRequest|WebSocket|sendBeacon|MediaRecorder|toDataURL|toBlob|createObjectURL|\.download\b|showSaveFilePicker|caches\./);
  const fetches = [...code.matchAll(/fetch\(([^)]*)\)/g)].map((m) => m[1]);
  assert.equal(fetches.length, 3);                                     // the model, the word list, and json(url) below
  assert.deepEqual(fetches.filter((f) => f !== "url"), ["\"models/stgcn_v1.onnx\"", "\"models/gloss_list.txt\""]);
  assert.deepEqual([...code.matchAll(/json\("([^"]+)"\)/g)].map((m) => m[1]), ["demo/calibration.json", "demo/calibration_mirror.json"]);
});

test("live.js: mountSignToText returns destroy(); every listener, timer, track, worker and Holistic has a release step", () => {
  const code = read("../js/live.js");
  assert.match(code, /export function mountSignToText\(container, options = \{\}\)/);
  assert.match(code, /const destroy = \(\) => life\.dispose\(\);\s*return \{ destroy \};/);
  assert.equal([...code.matchAll(/\.addEventListener\(/g)].length, 1, "listeners only through listen(), which registers their removal");
  assert.equal([...code.matchAll(/setInterval\(/g)].length, 1);
  assert.match(code, /life\.add\(\(\) => clearInterval\(timer\), FEED\)/);
  assert.equal([...code.matchAll(/new Worker\(/g)].length, 1);
  assert.match(code, /life\.add\(\(\) => worker\.terminate\(\), FEED\)/);
  assert.equal([...code.matchAll(/getUserMedia\(/g)].length, 1);
  assert.match(code, /life\.add\(\(\) => stream\.getTracks\(\)\.forEach\(\(t\) => t\.stop\(\)\), FEED\)/);
  assert.equal([...code.matchAll(/\.clone\(\)/g)].length, 1);
  assert.match(code, /life\.add\(\(\) => clone\.stop\(\), FEED\)/);
  assert.equal([...code.matchAll(/new window\.Holistic\(/g)].length, 1, "one place makes Holistic instances");
  assert.match(code, /box\.holistic\.close\(\)/);
  assert.match(code, /life\.add\(\(\) => model\.release\(\), MODEL\)/);
  assert.match(code, /life\.add\(\(\) => ui\.root\.remove\(\), DOM\)/);
  assert.match(code, /requestVideoFrameCallback/);
  assert.match(code, /cancelVideoFrameCallback/);
  assert.doesNotMatch(code, /getElementById|document\.querySelector/, "the page only touches its own container");
});

test("tabs.js (wired by app.js): the sign-to-text page is mounted when its tab is selected and destroyed when another is", () => {
  const wiring = read("../js/app.js");
  assert.match(wiring, /createTabs\(\{/);
  assert.match(wiring, /loadTextModule: \(\) => import\("\.\/text2sign\.js"\)/);
  assert.match(wiring, /apiBase: "\/api"/);
  const code = read("../js/tabs.js");
  assert.match(code, /mounted = mountSignToText\(panel\)/);
  assert.match(code, /closing = mounted\.destroy\(\);\s*mounted = null;/);
  assert.match(code, /await closing;/, "a new mount waits until the old page has released the camera");
});

test("live.js: buttons, tip, live regions, labels and focus for someone who has never seen the page", () => {
  const code = read("../js/live.js");
  const css = read("../live.css");
  assert.match(code, /button\("Start camera"/);
  assert.match(code, /button\("Record", "Record or stop recording \(the same as SPACE\)"\)/);
  assert.match(code, /button\("Clear result"/);
  assert.match(code, /Press Record just before you sign and Stop just after: 2 to 3 seconds works best\./);
  assert.match(code, /live\(make\("pre", "stt-status"[^\n]*"status"\)/, "the status line is a live region");
  assert.match(code, /live\(make\("p", "stt-error"\), "alert"\)/);
  assert.match(code, /aria-live/);
  assert.match(code, /canvas\.setAttribute\("aria-hidden", "true"\)/);
  assert.match(code, /listen\(ui\.record, "click", toggle\)/);
  assert.match(code, /listen\(ui\.clear, "click", clearResult\)/);
  assert.match(css, /button:focus-visible/);
  assert.match(code, /describeFailure\(stage, error\)/);
  assert.doesNotMatch(code, /\.disabled = false/, "the buttons are set from controlStates only");
  assert.doesNotMatch(code, /STOPPED/, "errors are shown through describeFailure, with a suggested action");
  assert.match(code, /showError\(describeFailure\(stage, error\)\)/);
});

// The module of the "Text -> sign" tab (WEB_INTEGRATION.md): checked only once the file exists; until then this test is skipped.
const TEXT2SIGN = new URL("../js/text2sign.js", import.meta.url);
test("text2sign.js (when present)", { skip: existsSync(TEXT2SIGN) ? false : "web/js/text2sign.js does not exist yet" }, () => {
  const code = read("../js/text2sign.js");
  assert.doesNotMatch(code, /https?:\/\/|\/\/[a-z0-9.-]+\.[a-z]{2,}/i, "relative requests only: no address, no host name");
  assert.doesNotMatch(code, /console\.|localStorage|sessionStorage|indexedDB|XMLHttpRequest|WebSocket|sendBeacon|MediaRecorder|toDataURL|toBlob|createObjectURL|\.download\b|showSaveFilePicker|caches\./);
  assert.doesNotMatch(code, /style=|onclick|eval\(|<script/, "the CSP blocks inline styles, handlers, eval and inline scripts");
  const calls = [...code.matchAll(/fetch\(/g)];
  assert.equal(calls.length, 2, "exactly two fetch( calls: lookup and sign");
  const allowed = [/^apiBase\s*\+\s*["']\/lookup\?text=/, /^apiBase\s*\+\s*["']\/sign\//, /^`\$\{apiBase\}\/lookup\?text=/, /^`\$\{apiBase\}\/sign\//];
  for (const call of calls) {
    const argument = code.slice(call.index + call[0].length).trimStart();
    assert.ok(allowed.some((pattern) => pattern.test(argument)), `a fetch argument does not start with apiBase + "/lookup?text=" or apiBase + "/sign/": ${argument.slice(0, 40)}`);
  }
  assert.ok(code.includes("export function mountTextToSign("), "the exported function the tab calls");
  assert.match(code, /destroy/, "the handle it returns must have destroy");
});
