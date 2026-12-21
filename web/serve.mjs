// Local web server for web/ and the @mediapipe/holistic files. No dependencies. Listens on 127.0.0.1 only.
//   node web/serve.mjs [port]
import { createServer, request as httpRequest } from "node:http";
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
// ---- the text-to-sign proxy: GET /api/lookup and GET /api/sign/<id> are forwarded to the text-to-sign server on 127.0.0.1 (never another host).
// Its port is EDUSIGN_TEXT2SIGN_PORT (1024-65535, default 8140). Only an Accept header is forwarded (no cookies, no other request header), only the
// status, the content type and the body come back (no cookies, no redirects), the answer is buffered (20 MB cap, 5 s limit). Everything else under
// /api/ is 404, a method other than GET is 405, the CSP and the other headers are those of every response.
export const API_LOOKUP = "/api/lookup";
export const API_SIGN_PREFIX = "/api/sign/";
export const SIGN_ID_PATTERN = /^[0-9]{1,30}-[A-Za-z0-9 _'.()-]{1,100}$/;   // the decoded id of /api/sign/<id>: "<digits>-<GLOSS> <n>"
export const TEXT2SIGN_DEFAULT_PORT = 8140;
export const LOOKUP_QUERY_MAX = 200;
export const PROXY_TIMEOUT_MS = 5000;
export const PROXY_MAX_BYTES = 20 * 1024 * 1024;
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

// The port of the text-to-sign server. Throws a clear Error unless EDUSIGN_TEXT2SIGN_PORT is unset or a whole number from 1024 to 65535.
export function text2signPort(env = process.env) {
  const given = env.EDUSIGN_TEXT2SIGN_PORT;
  if (given === undefined || given === "") return TEXT2SIGN_DEFAULT_PORT;
  const port = /^[0-9]{1,5}$/.test(given) ? Number(given) : NaN;
  if (!(port >= 1024 && port <= 65535)) throw new Error(`EDUSIGN_TEXT2SIGN_PORT refused: "${String(given).slice(0, 20)}" is not a whole number from 1024 to 65535`);
  return port;
}

// The id of /api/sign/<id> from the raw path segment: percent-decoded ONCE, then checked. { value } or { error }.
export function signId(raw) {
  if (raw.length === 0 || raw.length > 400) return { error: "the sign id is missing or too long" };
  let id;
  try {
    id = decodeURIComponent(raw);
  } catch {
    return { error: "the sign id is not valid percent-encoding" };
  }
  if (/[\u0000-\u001f\u007f]/.test(id)) return { error: "the sign id has a control character" };
  if (id.includes("/") || id.includes("\\")) return { error: "the sign id has a slash" };
  if (id.includes("%")) return { error: "the sign id is encoded more than once" };
  if (id.includes("..")) return { error: "the sign id has \"..\"" };
  if (!SIGN_ID_PATTERN.test(id)) return { error: "the sign id is not <digits>-<name>" };
  return { value: id };
}

// null: not an /api/ URL. { path }: what to ask the text-to-sign server. { status, message }: a refusal.
export function apiTarget(rawUrl) {
  const q = rawUrl.indexOf("?");
  const path = q < 0 ? rawUrl : rawUrl.slice(0, q);
  const query = q < 0 ? "" : rawUrl.slice(q + 1);
  if (!path.startsWith("/api/")) return null;
  if (path === API_LOOKUP) {
    if (query.length > LOOKUP_QUERY_MAX) return { status: 414, message: `the query is longer than ${LOOKUP_QUERY_MAX} characters` };
    if (/[^\x21-\x7e]/.test(query)) return { status: 400, message: "the query has a character that is not allowed" };
    return { path: query ? `${API_LOOKUP}?${query}` : API_LOOKUP };       // the query goes through for /api/lookup only
  }
  if (path.startsWith(API_SIGN_PREFIX)) {
    const id = signId(path.slice(API_SIGN_PREFIX.length));
    if (id.error) return { status: 400, message: id.error };
    return { path: API_SIGN_PREFIX + encodeURIComponent(id.value) };         // re-encoded; a query string is not forwarded
  }
  return { status: 404, message: "not found" };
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

export function start(port = 8137, host = HOST, env = process.env, weights = WEIGHTS, limits = {}) {
  if (host !== HOST) return Promise.reject(new Error(`refusing to listen on ${host}: only ${HOST} is allowed`));
  let onnx;
  let upstreamPort;
  const timeoutMs = limits.timeoutMs ?? PROXY_TIMEOUT_MS;      // the limits are only changed by tests
  const maxBytes = limits.maxBytes ?? PROXY_MAX_BYTES;
  try {
    onnx = onnxOverride(env, weights);
    upstreamPort = text2signPort(env);
  } catch (error) {
    return Promise.reject(error);
  }
  const server = createServer(async (request, response) => {
    const reply = (status, type, body) => {
      response.writeHead(status, { ...HEADERS, "Content-Type": type, "Content-Length": body.length });
      response.end(request.method === "HEAD" ? undefined : body);
    };
    const text = (status, message) => reply(status, TYPES[".txt"], Buffer.from(message));
    const json = (status, body) => reply(status, TYPES[".json"], Buffer.from(JSON.stringify(body)));
    // one GET to the text-to-sign server; whatever happens, exactly one answer is sent
    const forward = (path) => new Promise((finish) => {
      let over = false;
      const end = (answer) => {
        if (over) return;
        over = true;
        clearTimeout(timer);
        answer();
        finish();
      };
      const headers = {};
      const accept = request.headers.accept;
      if (typeof accept === "string" && /^[\x20-\x7e]{1,200}$/.test(accept)) headers.Accept = accept;
      const upstream = httpRequest({ host: HOST, port: upstreamPort, path, method: "GET", headers, agent: false }, (answer) => {
        const tooBig = () => end(() => json(502, { error: "the text-to-sign server's answer is too large" }));
        const closed = () => end(() => json(502, { error: "the text-to-sign server closed the connection" }));
        if (Number(answer.headers["content-length"]) > maxBytes) {
          upstream.destroy();
          return tooBig();
        }
        const parts = [];
        let size = 0;
        answer.on("data", (chunk) => {
          size += chunk.length;
          if (size > maxBytes) {
            upstream.destroy();
            tooBig();
          } else {
            parts.push(chunk);
          }
        });
        answer.on("error", closed);
        answer.on("close", () => (answer.complete ? undefined : closed()));
        answer.on("end", () => end(() => {
          const status = answer.statusCode;
          if (!((status >= 200 && status < 300) || (status >= 400 && status < 500))) return json(502, { error: "the text-to-sign server answered with an error" });
          let type = String(answer.headers["content-type"] ?? "application/octet-stream");
          if (!/^[\x20-\x7e]{1,200}$/.test(type) || /^(text\/html|application\/xhtml|image\/svg)/i.test(type)) type = TYPES[".txt"];    // never a document of ours
          reply(status, type, Buffer.concat(parts));
        }));
      });
      const timer = setTimeout(() => {
        upstream.destroy();
        end(() => json(504, { error: `the text-to-sign server did not answer in ${timeoutMs / 1000} seconds` }));
      }, timeoutMs);
      upstream.on("error", (error) => end(() => json(502, { error: error.code === "ECONNREFUSED" ? "the text-to-sign server is not running" : "the text-to-sign server closed the connection" })));
      upstream.end();
    });
    // a request for another host name (DNS rebinding) is refused
    if (request.headers.host !== `${HOST}:${server.address().port}`) return text(403, "forbidden");
    const api = apiTarget(request.url);
    if (api) {
      if (request.method !== "GET") return json(405, { error: "method not allowed" });
      if (api.status) return json(api.status, { error: api.message });
      return forward(api.path);
    }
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
    server.listen(port, host, () => {
      if (server.address().port === upstreamPort) {          // the proxy would ask itself
        server.close();
        return fail(new Error(`EDUSIGN_TEXT2SIGN_PORT refused: ${upstreamPort} is the port of this server`));
      }
      done(server);
    });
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
  console.log(`text-to-sign proxy: /api/lookup and /api/sign/<id> go to http://${HOST}:${text2signPort()} (EDUSIGN_TEXT2SIGN_PORT)`);
  console.log(`listening on port ${server.address().port}: open http://${HOST}:${server.address().port}/ in Chrome (Ctrl+C stops)`);
}
