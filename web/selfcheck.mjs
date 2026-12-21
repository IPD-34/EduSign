// Self-check of a clean install of the web demo. Node only, no packages, read-only, no network (it talks to a server of its own on 127.0.0.1 only).
//   node selfcheck.mjs                                  run it in web\; expected hashes come from web\selfcheck_expected.json (never commit that file)
//   node selfcheck.mjs --model-sha256 <hex> --gloss-sha256 <hex>
// Prints PASS / WARN / FAIL per check and exits 1 on any FAIL. It never prints word lists or paths outside web/.
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { request } from "node:http";
import { createServer } from "node:net";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const NODE_VERSION = "24.18.0";                         // pinned in web/G5_CLEAN_INSTALL.md
export const NODE_MAJOR = 24;
export const HOST = "127.0.0.1";
const HERE = dirname(fileURLToPath(import.meta.url));
const SKIP_DIRS = new Set(["node_modules", "models", "test", "dev"]);
const SCANNED = /\.(html|css|js)$/;                            // the files the pages load (not the .mjs server and test scripts)
const URL_PATTERN = /https?:\/\/[^\s"'`)<>]+/g;
const FAIL_TO_START_MS = 30000;                            // a slow or busy laptop can need several seconds to start node

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const result = (status, name, detail) => ({ status, name, detail });

// ---- 1 Node
export function checkNode(version = process.versions.node) {
  const [major] = version.split(".").map(Number);
  if (major !== NODE_MAJOR) return result("FAIL", "node version", `v${version}: the major version must be ${NODE_MAJOR} (pinned ${NODE_VERSION})`);
  if (version !== NODE_VERSION) return result("WARN", "node version", `v${version}: major ${NODE_MAJOR} as required, but the tested version is ${NODE_VERSION}`);
  return result("PASS", "node version", `v${version}`);
}

// ---- 2 node_modules
export function checkPackages(root) {
  const lockPath = join(root, "package-lock.json");
  if (!existsSync(lockPath)) return result("FAIL", "packages", "package-lock.json is missing: this is not a complete clone of the repository");
  let lock;
  try {
    lock = JSON.parse(readFileSync(lockPath, "utf8")).packages ?? {};
  } catch {
    return result("FAIL", "packages", "package-lock.json cannot be read");
  }
  const problems = [];
  const seen = [];
  for (const name of ["onnxruntime-web", "@mediapipe/holistic"]) {
    const pinned = lock[`node_modules/${name}`]?.version;
    const file = join(root, "node_modules", ...name.split("/"), "package.json");
    if (!pinned) {
      problems.push(`${name} is not in package-lock.json`);
    } else if (!existsSync(file)) {
      problems.push(`${name} is not installed (run npm ci in web\\)`);
    } else {
      let installed;
      try {
        installed = JSON.parse(readFileSync(file, "utf8")).version;
      } catch {
        installed = "unreadable";
      }
      if (installed !== pinned) problems.push(`${name} ${installed} is installed, the lock file pins ${pinned} (run npm ci in web\\)`);
      else seen.push(`${name} ${installed}`);
    }
  }
  return problems.length ? result("FAIL", "packages", problems.join("; ")) : result("PASS", "packages", seen.join(", ") + " (as pinned by package-lock.json)");
}

// ---- 3 private files
export function expectedHashes(root, options = {}) {
  let file = {};
  const path = join(root, "selfcheck_expected.json");
  if (existsSync(path)) {
    try {
      file = JSON.parse(readFileSync(path, "utf8"));
    } catch {
      file = { unreadable: true };
    }
  }
  return { model: options.modelSha256 ?? file.model_sha256 ?? null, gloss: options.glossSha256 ?? file.gloss_sha256 ?? null, unreadable: Boolean(file.unreadable) };
}

export function checkPrivateFile(root, name, relativePath, expected, flag, unreadable) {
  const path = join(root, ...relativePath.split("/"));
  if (!existsSync(path) || !statSync(path).isFile()) {
    return result("FAIL", name, `${relativePath} is missing: copy it from the main laptop (see G5_CLEAN_INSTALL.md)`);
  }
  const bytes = readFileSync(path);
  const actual = sha256(bytes);
  if (!expected) {
    return result("FAIL", name, `${relativePath}: ${bytes.length} bytes, SHA256 ${actual}; no expected hash is given: compare it with the hash printed on the main laptop, then run again with ` +
      `${flag} <hex> or put it in web\\selfcheck_expected.json${unreadable ? " (that file exists but cannot be read as JSON)" : ""}`);
  }
  if (!/^[0-9a-f]{64}$/i.test(expected)) return result("FAIL", name, `the expected hash given for ${relativePath} is not 64 hex characters`);
  return expected.toLowerCase() === actual
    ? result("PASS", name, `${relativePath}: ${bytes.length} bytes, SHA256 ${actual}`)
    : result("FAIL", name, `${relativePath}: SHA256 ${actual} is not the expected ${expected.toLowerCase()}: the file is not the one from the main laptop (copy it again)`);
}

// ---- 4 the server
const freePort = () => new Promise((done, fail) => {
  const probe = createServer();
  probe.on("error", fail);
  probe.listen(0, HOST, () => {
    const { port } = probe.address();
    probe.close(() => done(port));
  });
});

const get = (port, path) => new Promise((done, fail) => {
  const req = request({ host: HOST, port, path, method: "GET", timeout: 30000 }, (res) => {
    const parts = [];
    res.on("data", (c) => parts.push(c));
    res.on("end", () => done({ status: res.statusCode, headers: res.headers, body: Buffer.concat(parts) }));
  });
  req.on("timeout", () => req.destroy(new Error("timeout")));
  req.on("error", fail);
  req.end();
});

const exited = (child) => new Promise((done) => {
  if (child.exitCode !== null || child.signalCode !== null) return done(true);
  child.once("exit", () => done(true));
});

export async function checkServer(root, env = process.env) {
  const out = [];
  const info = { port: null, pid: null, stopped: false };
  const entry = join(root, "serve.mjs");
  if (!existsSync(entry)) return { results: [result("FAIL", "server", "serve.mjs is missing")], info };
  const port = await freePort();
  const childEnv = { ...env };
  delete childEnv.EDUSIGN_ONNX;                              // the check is about the v1 model that the page asks for
  const child = spawn(process.execPath, [entry, String(port)], { cwd: root, env: childEnv, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
  info.port = port;
  info.pid = child.pid;
  let listening = false;
  let output = "";
  child.stdout.on("data", (d) => { output += d; if (/listening on port \d+/.test(output)) listening = true; });
  child.stderr.on("data", (d) => { output += d; });
  try {
    const began = Date.now();
    while (!listening && child.exitCode === null && Date.now() - began < FAIL_TO_START_MS) await new Promise((r) => setTimeout(r, 50));
    if (!listening) {
      out.push(result("FAIL", "server", `serve.mjs did not start (${child.exitCode === null ? "no answer in 30 seconds" : `exit code ${child.exitCode}`}); its output: ${output.trim().split(/\r?\n/).slice(-2).join(" / ").replaceAll(root, "web")}`));
      return { results: out, info };
    }
    out.push(result("PASS", "server start", `serve.mjs listens on ${HOST}:${port} (a free port, started by this check)`));
    const page = await get(port, "/app.html");
    out.push(page.status === 200 && page.body.length > 0 ? result("PASS", "app page", `GET /app.html: 200, ${page.body.length} bytes`)
      : result("FAIL", "app page", `GET /app.html answered ${page.status}`));
    const headers = [];
    const wanted = [["content-security-policy", null], ["cross-origin-opener-policy", "same-origin"], ["cross-origin-embedder-policy", "require-corp"]];
    for (const [name, value] of wanted) {
      const have = page.headers[name];
      if (!have || (value && have !== value)) headers.push(`${name} ${have ? `is "${have}", expected "${value}"` : "is missing"}`);
    }
    out.push(headers.length ? result("FAIL", "headers", headers.join("; ")) : result("PASS", "headers", "Content-Security-Policy present, Cross-Origin-Opener-Policy same-origin, Cross-Origin-Embedder-Policy require-corp"));
    const model = await get(port, "/models/stgcn_v1.onnx");
    const file = join(root, "models", "stgcn_v1.onnx");
    if (model.status !== 200) out.push(result("FAIL", "model served", `GET /models/stgcn_v1.onnx answered ${model.status}`));
    else if (!existsSync(file)) out.push(result("FAIL", "model served", "models/stgcn_v1.onnx is missing on disk"));
    else out.push(sha256(model.body) === sha256(readFileSync(file)) ? result("PASS", "model served", `GET /models/stgcn_v1.onnx: the ${model.body.length} bytes served equal the file`)
      : result("FAIL", "model served", "the bytes served differ from models/stgcn_v1.onnx"));
  } catch (error) {
    out.push(result("FAIL", "server", `a request to the check's own server failed (${error.message})`));
  } finally {
    child.kill();                                            // only the process started above, by its handle
    const done = await Promise.race([exited(child), new Promise((r) => setTimeout(() => r(false), 5000))]);
    if (!done) {
      child.kill("SIGKILL");
      await exited(child);
    }
    info.stopped = true;
  }
  out.push(result("PASS", "server stopped", `the server this check started (process ${info.pid}) has been stopped`));
  return { results: out, info };
}

// ---- 5 no outside address in the files the pages load
export function scanFiles(root) {
  const files = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (!SKIP_DIRS.has(entry.name)) walk(join(dir, entry.name));
      } else if (SCANNED.test(entry.name)) {
        files.push(join(dir, entry.name));
      }
    }
  };
  walk(root);
  return files.sort();
}

export function checkNoOutsideUrls(root) {
  const files = scanFiles(root);
  const bad = [];
  for (const file of files) {
    for (const url of readFileSync(file, "utf8").match(URL_PATTERN) ?? []) {
      if (!new RegExp(`^https?://${HOST.replaceAll(".", "\\.")}(?![\\w.-])`).test(url)) bad.push(`${relative(root, file).split(sep).join("/")}: ${url.slice(0, 60)}`);
    }
  }
  if (!files.length) return result("FAIL", "no outside address", "no page files were found to scan");
  return bad.length ? result("FAIL", "no outside address", `an address that is not ${HOST}: ${bad.slice(0, 5).join("; ")}`)
    : result("PASS", "no outside address", `${files.length} html, css and js files of the pages hold no http(s) address other than ${HOST} (installed packages are not scanned)`);
}

// ---- 6 backend, from the code
export function checkBackend(root) {
  const file = join(root, "js", "model.js");
  if (!existsSync(file)) return result("FAIL", "CPU backend", "js/model.js is missing");
  const match = /executionProviders\s*:\s*\[([^\]]*)\]/.exec(readFileSync(file, "utf8"));
  if (!match) return result("FAIL", "CPU backend", "js/model.js does not configure executionProviders: the backend is unknown");
  const providers = match[1].split(",").map((s) => s.trim().replace(/^["']|["']$/g, "")).filter(Boolean);
  const cpuOnly = providers.length > 0 && providers.every((p) => p === "wasm");
  return result(cpuOnly ? "PASS" : "FAIL", "CPU backend", `CPU backend: js/model.js configures executionProviders [${providers.join(", ")}]` +
    (cpuOnly ? " (ONNX Runtime Web WebAssembly: runs on the CPU, no GPU is used or needed)" : ": not only the CPU WebAssembly backend"));
}

// ---- everything
export async function runChecks(options = {}) {
  const root = resolve(options.root ?? HERE);
  const expected = expectedHashes(root, options);
  const results = [checkNode(options.nodeVersion), checkPackages(root),
    checkPrivateFile(root, "model file", "models/stgcn_v1.onnx", expected.model, "--model-sha256", expected.unreadable),
    checkPrivateFile(root, "gloss list", "models/gloss_list.txt", expected.gloss, "--gloss-sha256", expected.unreadable)];
  const server = await checkServer(root, options.env ?? process.env);
  results.push(...server.results, checkNoOutsideUrls(root), checkBackend(root));
  return { results, server: server.info };
}

export function report(results) {
  const count = (s) => results.filter((r) => r.status === s).length;
  const lines = results.map((r, i) => `${r.status.padEnd(4)}  ${r.name}: ${r.detail}`);
  const failed = count("FAIL");
  lines.push("", `SELFCHECK: ${count("PASS")} PASS, ${count("WARN")} WARN, ${failed} FAIL`);
  lines.push(failed ? "Next: fix the FAIL lines above (G5_CLEAN_INSTALL.md has a table of what to do), then run this check again. Do not start the demo yet."
    : `Next: start the demo with  node serve.mjs  and open http://${HOST}:8137/app.html in Chrome.` + (count("WARN") ? " Note the WARN lines in the G5 record." : ""));
  return lines;
}

function argument(argv, name) {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : undefined;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const argv = process.argv.slice(2);
  const { results } = await runChecks({ modelSha256: argument(argv, "--model-sha256"), glossSha256: argument(argv, "--gloss-sha256") });
  for (const line of report(results)) process.stdout.write(line + "\n");
  process.exitCode = results.some((r) => r.status === "FAIL") ? 1 : 0;
}
