// The text-to-sign proxy of serve.mjs, against a FAKE upstream on a random local port. Only fake ids ("123-TEST 1" ...) are used.
import test from "node:test";
import assert from "node:assert/strict";
import { createServer, request } from "node:http";
import { readFileSync } from "node:fs";
import { HEADERS, HOST, LOOKUP_QUERY_MAX, PROXY_MAX_BYTES, PROXY_TIMEOUT_MS, SIGN_ID_PATTERN, TEXT2SIGN_DEFAULT_PORT, apiTarget, signId, start, text2signPort } from "../serve.mjs";

const listen = (server) => new Promise((done) => server.listen(0, HOST, () => done(server.address().port)));
const freePort = async () => {
  const s = createServer();
  const port = await listen(s);
  await new Promise((done) => s.close(done));
  return port;
};
// a fake text-to-sign server; every request it gets is recorded
async function fake(handler) {
  const calls = [];
  const server = createServer((req, res) => {
    calls.push({ url: req.url, method: req.method, headers: req.headers });
    handler(req, res);
  });
  return { server, calls, port: await listen(server) };
}
const ok = (type = "application/json", body = '{"fake":true}') => (req, res) => {
  res.writeHead(200, { "Content-Type": type });
  res.end(body);
};
// our server, pointed at the fake one
const withProxy = async (upstreamPort, limits = {}) => {
  const server = await start(0, HOST, { EDUSIGN_TEXT2SIGN_PORT: String(upstreamPort) }, undefined, limits);
  return { server, port: server.address().port };
};
const call = (port, path, { method = "GET", headers = {} } = {}) => new Promise((done, fail) => {
  const req = request({ host: HOST, port, path, method, headers }, (res) => {
    const parts = [];
    res.on("data", (c) => parts.push(c));
    res.on("end", () => done({ status: res.statusCode, headers: res.headers, body: Buffer.concat(parts).toString("utf8") }));
  });
  req.on("error", fail);
  req.end();
});
const closeAll = (...servers) => Promise.all(servers.map((s) => new Promise((done) => { s.closeAllConnections?.(); s.close(done); })));
const securityHeaders = (headers) => {
  assert.equal(headers["content-security-policy"], HEADERS["Content-Security-Policy"]);
  assert.equal(headers["cross-origin-opener-policy"], "same-origin");
  assert.equal(headers["cross-origin-embedder-policy"], "require-corp");
  assert.equal(headers["cross-origin-resource-policy"], "same-origin");
  assert.equal(headers["x-content-type-options"], "nosniff");
  assert.equal(headers["cache-control"], "no-store");
};

test("the constants: one named pattern, the limits and the default port", () => {
  assert.equal(SIGN_ID_PATTERN.source, "^[0-9]{1,30}-[A-Za-z0-9 _'.()-]{1,100}$");
  assert.equal(PROXY_TIMEOUT_MS, 5000);
  assert.equal(PROXY_MAX_BYTES, 20 * 1024 * 1024);
  assert.equal(LOOKUP_QUERY_MAX, 200);
  assert.equal(TEXT2SIGN_DEFAULT_PORT, 8140);
  assert.equal(readFileSync(new URL("../serve.mjs", import.meta.url), "utf8").match(/SIGN_ID_PATTERN\s*=/g).length, 1, "the pattern is defined once");
});

test("/api/lookup: status, body and content type pass through, with the query, and the answer carries the usual security headers", async () => {
  const up = await fake(ok("application/json; charset=utf-8", '{"results":["fake"]}'));
  const proxy = await withProxy(up.port);
  const answer = await call(proxy.port, "/api/lookup?q=test&n=3", { headers: { Accept: "application/json" } });
  assert.equal(answer.status, 200);
  assert.equal(answer.body, '{"results":["fake"]}');
  assert.equal(answer.headers["content-type"], "application/json; charset=utf-8");
  securityHeaders(answer.headers);
  assert.deepEqual(up.calls.map((c) => [c.method, c.url]), [["GET", "/api/lookup?q=test&n=3"]]);
  assert.equal(up.calls[0].headers.accept, "application/json");
  assert.equal(up.calls[0].headers.host, `${HOST}:${up.port}`, "the upstream host is 127.0.0.1");
  assert.equal((await call(proxy.port, "/api/lookup")).status, 200);
  assert.equal(up.calls[1].url, "/api/lookup", "no query, no question mark");
  await closeAll(proxy.server, up.server);
});

test("/api/sign/<id>: fake ids pass and reach the upstream decoded once and re-encoded; a query string is not forwarded", async () => {
  const up = await fake(ok());
  const proxy = await withProxy(up.port);
  const cases = [["123-TEST%201", "/api/sign/123-TEST%201"], ["123-TEST-WORD%202", "/api/sign/123-TEST-WORD%202"],
    ["123-DON'T%203", "/api/sign/123-DON'T%203"], ["123-DON%27T%203", "/api/sign/123-DON'T%203"], ["123-TEST%201?x=1&y=2", "/api/sign/123-TEST%201"],
    [`${"9".repeat(30)}-${"A".repeat(100)}`, `/api/sign/${"9".repeat(30)}-${"A".repeat(100)}`], ["1-A.B_(C)%2D1", "/api/sign/1-A.B_(C)-1"]];
  for (const [sent, expected] of cases) {
    const before = up.calls.length;
    const answer = await call(proxy.port, `/api/sign/${sent}`);
    assert.equal(answer.status, 200, sent);
    assert.equal(up.calls.length, before + 1, sent);
    assert.equal(up.calls.at(-1).url, expected, sent);
  }
  await closeAll(proxy.server, up.server);
});

test("/api/sign/<id>: unsafe or malformed ids are refused with 400 and never reach the upstream", async () => {
  const up = await fake(ok());
  const proxy = await withProxy(up.port);
  const refused = {
    "dot dot": "..", "dot dot encoded": "%2e%2e", "dot dot in the name": "123-A..B", "slash inside": "123-A/B", "slash encoded": "123-A%2FB",
    "slash encoded lower case": "123-A%2fB", "backslash": "123-A%5CB", "traversal": "123-TEST%201/../x", "double encoded space": "123-TEST%25201",
    "double encoded dots": "%252e%252e", "percent left": "123-100%25", "no number part": "TEST%201", "empty number part": "-TEST%201",
    "no name part": "123-", "no dash": "123%20TEST", "101-character name": `123-${"A".repeat(101)}`, "31 digits": `${"9".repeat(31)}-A`,
    "control character": "123-A%00B", "newline": "123-A%0AB", "tab": "123-A%09B", "delete": "123-A%7FB", "bad encoding": "123-%E0%A4%A",
    "empty": "", "question mark": "123-A%3FB", "hash": "123-A%23B", "colon": "123-A%3AB", "non-ASCII": "123-%C3%A9", "very long": "1".repeat(500),
    "lower-case dots alone": "123-.%2e",
  };
  for (const [why, id] of Object.entries(refused)) {
    const answer = await call(proxy.port, `/api/sign/${id}`);
    assert.equal(answer.status, 400, `${why}: ${id.slice(0, 40)}`);
    assert.match(JSON.parse(answer.body).error, /sign id/, why);
    securityHeaders(answer.headers);
  }
  assert.equal(up.calls.length, 0, "nothing was forwarded");
  // the same rules, on the function
  assert.deepEqual(signId("123-TEST%201"), { value: "123-TEST 1" });
  assert.equal(apiTarget("/api/sign/123-TEST%201").path, "/api/sign/123-TEST%201");
  await closeAll(proxy.server, up.server);
});

test("other /api/ paths are 404, other methods are 405, a foreign Host header is 403", async () => {
  const up = await fake(ok());
  const proxy = await withProxy(up.port);
  for (const path of ["/api/", "/api/other", "/api/lookup/", "/api/lookup/x", "/api/lookupx", "/api/sign", "/api/../x", "/api/lookup/../sign/123-TEST%201",
    "/api/%2e%2e/x", "/api/admin", "/api/sign/../lookup"]) {
    const answer = await call(proxy.port, path);
    assert.equal(answer.status, path === "/api/sign/../lookup" ? 400 : 404, path);
  }
  assert.equal((await call(proxy.port, "/API/lookup")).status, 404);
  for (const method of ["POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]) {
    for (const path of ["/api/lookup?q=x", "/api/sign/123-TEST%201", "/api/other"]) {
      const answer = await call(proxy.port, path, { method });
      assert.equal(answer.status, 405, `${method} ${path}`);
    }
  }
  assert.equal((await call(proxy.port, "/api/lookup", { headers: { Host: "example.invalid" } })).status, 403);
  assert.equal(up.calls.length, 0, "none of this reached the upstream");
  await closeAll(proxy.server, up.server);
});

test("the query of /api/lookup: 200 characters pass, 201 are refused with 414; nothing is forwarded for the refusal", async () => {
  const up = await fake(ok());
  const proxy = await withProxy(up.port);
  assert.equal((await call(proxy.port, `/api/lookup?${"a".repeat(200)}`)).status, 200);
  const long = await call(proxy.port, `/api/lookup?${"a".repeat(201)}`);
  assert.equal(long.status, 414);
  assert.match(JSON.parse(long.body).error, /200 characters/);
  assert.equal(up.calls.length, 1);
  await closeAll(proxy.server, up.server);
});

test("nothing leaks: only Accept goes up (no cookie, no other header); only status, content type and body come back (no cookie, no redirect)", async () => {
  const up = await fake((req, res) => {
    res.writeHead(200, { "Content-Type": "text/html", "Set-Cookie": "session=fake", Location: "http://example.invalid/", "X-Secret": "fake",
      "Access-Control-Allow-Origin": "*", "Content-Security-Policy": "default-src *", "Content-Disposition": "attachment" });
    res.end("<b>fake</b>");
  });
  const proxy = await withProxy(up.port);
  const answer = await call(proxy.port, "/api/lookup?q=x", { headers: { Cookie: "id=fake", Authorization: "Bearer fake", "X-Forwarded-For": "1.2.3.4",
    Referer: "http://127.0.0.1/", Origin: "http://127.0.0.1", "User-Agent": "fake-agent", "X-Custom": "fake", Accept: "application/json" } });
  const sent = Object.keys(up.calls[0].headers).sort();
  assert.deepEqual(sent.filter((h) => !["host", "connection", "accept"].includes(h)), [], `the upstream saw: ${sent.join(", ")}`);
  assert.equal(up.calls[0].headers.accept, "application/json");
  for (const name of ["set-cookie", "location", "x-secret", "access-control-allow-origin", "content-disposition"]) assert.equal(answer.headers[name], undefined, name);
  securityHeaders(answer.headers);                      // our policy, not the upstream's "default-src *"
  assert.equal(answer.headers["content-type"], "text/plain; charset=utf-8", "an HTML answer is never served as a page of ours");
  assert.equal(answer.body, "<b>fake</b>");
  const noAccept = await call(proxy.port, "/api/lookup");
  assert.equal(noAccept.status, 200);
  assert.equal(up.calls[1].headers.accept, undefined, "no Accept sent, none invented");
  await closeAll(proxy.server, up.server);
});

test("upstream statuses: 4xx pass through, redirects and 5xx become 502, without a Location", async () => {
  const statuses = { "/api/lookup?s=404": 404, "/api/lookup?s=400": 400, "/api/lookup?s=500": 502, "/api/lookup?s=302": 502, "/api/lookup?s=301": 502 };
  const up = await fake((req, res) => {
    const code = Number(new URL(req.url, "http://x").searchParams.get("s"));
    res.writeHead(code, { "Content-Type": "application/json", Location: "http://example.invalid/" });
    res.end('{"fake":true}');
  });
  const proxy = await withProxy(up.port);
  for (const [path, expected] of Object.entries(statuses)) {
    const answer = await call(proxy.port, path);
    assert.equal(answer.status, expected, path);
    assert.equal(answer.headers.location, undefined, path);
  }
  await closeAll(proxy.server, up.server);
});

test("502 with a message the tab can show when the text-to-sign server is not running", async () => {
  const proxy = await withProxy(await freePort());
  for (const path of ["/api/lookup?q=x", "/api/sign/123-TEST%201"]) {
    const answer = await call(proxy.port, path);
    assert.equal(answer.status, 502, path);
    assert.deepEqual(JSON.parse(answer.body), { error: "the text-to-sign server is not running" });
    assert.match(answer.headers["content-type"], /^application\/json/);
    securityHeaders(answer.headers);
  }
  await closeAll(proxy.server);
});

test("504 when the upstream does not answer in time (a silent server, and one that stops after the headers)", async () => {
  const silent = await fake(() => {});
  const stalls = await fake((req, res) => {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.write("{");
  });
  for (const up of [silent, stalls]) {
    const proxy = await withProxy(up.port, { timeoutMs: 150 });
    const began = Date.now();
    const answer = await call(proxy.port, "/api/lookup?q=x");
    assert.equal(answer.status, 504);
    assert.match(JSON.parse(answer.body).error, /did not answer in 0\.15 seconds/);
    assert.ok(Date.now() - began < 3000);
    securityHeaders(answer.headers);
    await closeAll(proxy.server, up.server);
  }
});

test("the size cap: an answer over the limit is refused (declared length or streamed), one at the limit passes", async () => {
  const sizes = { "/api/lookup?big=declared": [2000, true], "/api/lookup?big=streamed": [3000, false], "/api/lookup?big=exact": [1000, true] };
  const up = await fake((req, res) => {
    const [size, declared] = sizes[req.url];
    res.writeHead(200, declared ? { "Content-Type": "application/octet-stream", "Content-Length": size } : { "Content-Type": "application/octet-stream" });
    for (let sent = 0; sent < size; sent += 500) res.write(Buffer.alloc(Math.min(500, size - sent), 1));
    res.end();
  });
  const proxy = await withProxy(up.port, { maxBytes: 1000 });
  const declared = await call(proxy.port, "/api/lookup?big=declared");
  assert.equal(declared.status, 502);
  assert.match(JSON.parse(declared.body).error, /too large/);
  assert.equal((await call(proxy.port, "/api/lookup?big=streamed")).status, 502);
  const exact = await call(proxy.port, "/api/lookup?big=exact");
  assert.equal(exact.status, 200);
  assert.equal(exact.body.length, 1000);
  await closeAll(proxy.server, up.server);
});

test("EDUSIGN_TEXT2SIGN_PORT: 1024-65535 or unset; anything else, or this server's own port, stops the start", async () => {
  assert.equal(text2signPort({}), 8140);
  assert.equal(text2signPort({ EDUSIGN_TEXT2SIGN_PORT: "" }), 8140);
  assert.equal(text2signPort({ EDUSIGN_TEXT2SIGN_PORT: "1024" }), 1024);
  assert.equal(text2signPort({ EDUSIGN_TEXT2SIGN_PORT: "65535" }), 65535);
  for (const bad of ["80", "1023", "0", "65536", "99999", "123456", "abc", "8140.5", "-1", " 8140", "8140 ", "0x1F90", "1e4", "8140; x"]) {
    assert.throws(() => text2signPort({ EDUSIGN_TEXT2SIGN_PORT: bad }), /EDUSIGN_TEXT2SIGN_PORT refused: .* is not a whole number from 1024 to 65535/, bad);
    await assert.rejects(start(0, HOST, { EDUSIGN_TEXT2SIGN_PORT: bad }), /EDUSIGN_TEXT2SIGN_PORT refused/, bad);
  }
  const own = await freePort();
  await assert.rejects(start(own, HOST, { EDUSIGN_TEXT2SIGN_PORT: String(own) }), /is the port of this server/);
  await assert.rejects(start(0, "0.0.0.0", {}), /refusing to listen/, "the bind address rule is unchanged");
});

test("the proxy has no setting for the host: the source names only the constant 127.0.0.1", () => {
  const source = readFileSync(new URL("../serve.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(source, /EDUSIGN_TEXT2SIGN_HOST|process\.env\.[A-Z_]*HOST/);
  assert.match(source, /httpRequest\(\{ host: HOST, port: upstreamPort, path, method: "GET", headers, agent: false \}/);
});
