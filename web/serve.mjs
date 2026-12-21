// Local web server for web/ and the @mediapipe/holistic files. No dependencies. Listens on 127.0.0.1 only.
//   node web/serve.mjs [port]
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { realpathSync, statSync } from "node:fs";
import { basename, extname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const HOST = "127.0.0.1";
const WEB = fileURLToPath(new URL(".", import.meta.url));
const MEDIAPIPE = join(WEB, "node_modules", "@mediapipe", "holistic");
// live.html: onnxruntime-web (these files only) at /ort/, and the two calibration files of demo/ (these two only) at /demo/
const ORT = join(WEB, "node_modules", "onnxruntime-web", "dist");
const ORT_FILES = /^(ort\.wasm\.min\.mjs|ort-wasm-simd-threaded\.(mjs|wasm))$/;
const DEMO = resolve(WEB, "..", "demo");
const DEMO_FILES = new Set(["calibration.json", "calibration_mirror.json"]);
// Optional: the environment variable EDUSIGN_ONNX names a candidate model (weights/stgcn_v2_<name>.onnx). It replaces ONLY the file served at
// ONNX_ROUTE, the route the pages fetch the model from; every other route, the headers and the CSP are the same, and without the variable nothing changes.
export const ONNX_ROUTE = "/models/stgcn_v1.onnx";
const WEIGHTS = resolve(WEB, "..", "weights");
const V2_NAME = /^stgcn_v2_[a-z0-9_]+\.onnx$/;
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json", ".wasm": "application/wasm",
  ".data": "application/octet-stream", ".binarypb": "application/octet-stream", ".tflite": "application/octet-stream",
  ".onnx": "application/octet-stream", ".txt": "text/plain; charset=utf-8",
};
// 'wasm-unsafe-eval' lets the page compile WebAssembly; it allows no other origin and no eval of text.
// The sha256 is that of the one inline script of live.html, its import map (so that model.js finds onnxruntime-web).
export const HEADERS = {
  "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'sha256-B/wuPdNjfcdN21+xWIYbElI7nSHCg8cU86jKqLqwBec='; connect-src 'self'; " +
    "media-src 'self' blob:; img-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
  "Cache-Control": "no-store",
};

// The absolute path of the model that replaces the one at ONNX_ROUTE, or null when EDUSIGN_ONNX is not set. Throws a clear Error unless the
// file is an existing regular file, directly inside the weights folder (symbolic links are resolved first), named like stgcn_v2_<letters, digits, _>.onnx.
export function onnxOverride(env = process.env, weights = WEIGHTS) {
  const given = env.EDUSIGN_ONNX;
  if (given === undefined || given === "") return null;
  const refuse = (why) => new Error(`EDUSIGN_ONNX refused: ${why} (it must be an existing file weights${sep}stgcn_v2_<name>.onnx, name matching ${V2_NAME.source})`);
  const file = resolve(given);
  if (!V2_NAME.test(basename(file))) throw refuse(`the file name "${basename(file)}" does not match`);
  let real;
  let folder;
  try {
    folder = realpathSync(weights);
    real = realpathSync(file);
    if (!statSync(real).isFile()) throw new Error("not a file");
  } catch {
    throw refuse("the file does not exist or is not a file");
  }
  if (relative(folder, real) !== basename(real) || !V2_NAME.test(basename(real))) throw refuse("the file is not directly inside the weights folder");
  return real;
}

// the file behind a URL path, or null. /mediapipe/x is the package's x; node_modules is not served otherwise.
export function fileFor(urlPath, onnx = null) {
  let path;
  try {
    path = decodeURIComponent(urlPath.split("?")[0]);
  } catch {
    return null;
  }
  if (path === "/") path = "/extract.html";
  if (onnx && path === ONNX_ROUTE) return onnx;
  if (path.startsWith("/ort/")) return ORT_FILES.test(path.slice(5)) ? join(ORT, path.slice(5)) : null;
  if (path.startsWith("/demo/")) return DEMO_FILES.has(path.slice(6)) ? join(DEMO, path.slice(6)) : null;
  const inPackage = path.startsWith("/mediapipe/");
  const root = inPackage ? MEDIAPIPE : WEB;
  const parts = path.slice(inPackage ? "/mediapipe/".length : 1).split("/");
  if (parts.some((p) => p === "" || p.startsWith(".") || p.includes("\\") || p.includes(":") || p === "node_modules")) return null;
  const file = resolve(root, ...parts);
  return file.startsWith(resolve(root) + sep) ? file : null;
}

export function start(port = 8137, host = HOST, env = process.env, weights = WEIGHTS) {
  if (host !== HOST) return Promise.reject(new Error(`refusing to listen on ${host}: only ${HOST} is allowed`));
  let onnx;
  try {
    onnx = onnxOverride(env, weights);
  } catch (error) {
    return Promise.reject(error);
  }
  const server = createServer(async (request, response) => {
    const reply = (status, type, body) => {
      response.writeHead(status, { ...HEADERS, "Content-Type": type, "Content-Length": body.length });
      response.end(request.method === "HEAD" ? undefined : body);
    };
    const text = (status, message) => reply(status, TYPES[".txt"], Buffer.from(message));
    // a request for another host name (DNS rebinding) is refused
    if (request.headers.host !== `${HOST}:${server.address().port}`) return text(403, "forbidden");
    if (request.method !== "GET" && request.method !== "HEAD") return text(405, "method not allowed");
    const file = fileFor(request.url, onnx);
    if (!file) return text(404, "not found");
    try {
      reply(200, TYPES[extname(file)] ?? "application/octet-stream", await readFile(file));
    } catch {
      text(404, "not found");
    }
  });
  return new Promise((done, fail) => {
    server.once("error", fail);
    server.listen(port, host, () => done(server));
  });
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  let server;
  try {
    server = await start(process.argv[2] ? Number(process.argv[2]) : 8137);
  } catch (error) {
    console.error(error.message);
    process.exit(1);
  }
  const model = onnxOverride();
  if (model) console.log(`serving ${basename(model)} at ${ONNX_ROUTE} instead of the v1 model (EDUSIGN_ONNX)`);
  console.log(`listening on port ${server.address().port}: open http://${HOST}:${server.address().port}/ in Chrome (Ctrl+C stops)`);
}
