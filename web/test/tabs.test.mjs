// js/tabs.js with a fake DOM and fake pages: the sign-to-text page is destroyed (its camera released) before another tab mounts, the text-to-sign
// hook (js/text2sign.js, here the test stub of dev/text2sign_stub.js) is mounted and destroyed the same way, and a missing or broken module
// leaves a plain message and a working first tab.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { request } from "node:http";
import { createTabs } from "../js/tabs.js";
import * as stub from "../dev/text2sign_stub.js";
import { HOST, start } from "../serve.mjs";

class Element {
  constructor(tag, ownerDocument) {
    Object.assign(this, { tag, ownerDocument, children: [], attributes: {}, listeners: {}, parent: null, className: "", textContent: "" });
  }
  append(...nodes) { for (const n of nodes) { n.parent = this; this.children.push(n); } }
  replaceChildren(...nodes) { for (const c of this.children) c.parent = null; this.children = []; this.append(...nodes); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); this.parent = null; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(type, handler) { (this.listeners[type] ??= []).push(handler); }
  click() { for (const h of this.listeners.click ?? []) h(); }
  text() { return [this.textContent, ...this.children.map((c) => c.text())].join(" ").trim(); }
}
const makeDom = () => {
  const document = { createElement: (tag) => new Element(tag, document) };
  return { document, panel: new Element("div", document), buttons: { sign: new Element("button", document), text: new Element("button", document) } };
};
const later = (ms = 0) => new Promise((done) => setTimeout(done, ms));

// a fake sign-to-text page: it "opens the camera" when mounted and gives it back when destroyed (after a delay, like the real one)
const world = () => {
  const state = { camera: 0, peak: 0, mounted: 0, destroyed: 0 };
  const mountSignToText = (panel) => {
    state.camera += 1;
    state.mounted += 1;
    state.peak = Math.max(state.peak, state.camera);
    const box = panel.ownerDocument.createElement("div");
    box.textContent = "sign page";
    panel.append(box);
    return { destroy: async () => { await later(15); state.camera -= 1; state.destroyed += 1; box.remove(); } };
  };
  return { state, mountSignToText };
};
const make = (overrides = {}) => {
  const dom = makeDom();
  const w = world();
  const tabs = createTabs({ panel: dom.panel, buttons: dom.buttons, createElement: dom.document.createElement, mountSignToText: w.mountSignToText,
    loadTextModule: async () => stub, apiBase: "/api", ...overrides });
  return { ...dom, ...w, tabs };
};
const reset = () => Object.assign(stub.stats, { mounted: 0, destroyed: 0, lastApiBase: null });

test("the stub module is mounted with apiBase '/api' and destroyed when another tab is selected; the camera is back before anything else mounts", async () => {
  reset();
  const t = make();
  await t.tabs.select("sign");
  assert.deepEqual([t.state.camera, t.panel.text()], [1, "sign page"]);
  await t.tabs.select("text");
  assert.equal(t.state.camera, 0, "the sign page was destroyed (camera released) before the text tab mounted");
  assert.equal(t.state.destroyed, 1);
  assert.deepEqual([stub.stats.mounted, stub.stats.destroyed, stub.stats.lastApiBase], [1, 0, "/api"]);
  assert.match(t.panel.text(), /\(test stub\) Text -> sign would use \/api/);
  assert.deepEqual([t.buttons.sign.attributes["aria-selected"], t.buttons.text.attributes["aria-selected"]], ["false", "true"]);
  await t.tabs.select("sign");
  assert.deepEqual([stub.stats.mounted, stub.stats.destroyed], [1, 1], "destroy() was called on the tab switch");
  assert.deepEqual([t.state.camera, t.panel.text()], [1, "sign page"]);
  await t.tabs.select("text");
  await t.tabs.select("sign");
  assert.deepEqual([stub.stats.mounted, stub.stats.destroyed, t.state.camera, t.state.peak], [2, 2, 1, 1], "never two cameras at once");
  await t.tabs.select("text");
  assert.equal(t.state.camera, 0, "no camera while the text tab is shown");
  assert.equal(t.panel.children.length, 1);
});

test("clicking the buttons does the same as select()", async () => {
  reset();
  const t = make();
  t.buttons.sign.click();
  await later(50);
  assert.equal(t.state.camera, 1);
  t.buttons.text.click();
  await later(100);
  assert.deepEqual([t.state.camera, stub.stats.mounted], [0, 1]);
  t.buttons.text.click();                                  // the same tab again: nothing happens
  await later(30);
  assert.equal(stub.stats.mounted, 1);
});

test("quick switching never leaks a page or a camera, even when the module loads slowly", async () => {
  reset();
  const t = make({ loadTextModule: async () => { await later(30); return stub; } });
  await t.tabs.select("sign");
  const sequence = ["text", "sign", "text", "sign", "text"].map((name) => t.tabs.select(name));
  await Promise.all(sequence);
  await later(120);
  assert.equal(t.state.camera, 0, "ends on the text tab: no camera");
  assert.equal(stub.stats.mounted - stub.stats.destroyed, 1, "exactly one text page is alive");
  assert.ok(t.state.peak <= 1);
  await t.tabs.select("sign");
  assert.equal(stub.stats.mounted, stub.stats.destroyed);
  assert.equal(t.state.camera, 1);
  const last = ["text", "sign"].map((name) => t.tabs.select(name));
  await Promise.all(last);
  await later(100);
  assert.equal(stub.stats.mounted, stub.stats.destroyed, "the text page that was still starting was destroyed, not left behind");
  assert.deepEqual([t.state.camera, t.state.peak], [1, 1]);
});

test("a module that mounts slowly is destroyed if its tab was left meanwhile", async () => {
  const lifecycle = { mounted: 0, destroyed: 0 };
  const slow = { mountTextToSign: async () => { await later(40); lifecycle.mounted += 1; return { destroy: () => { lifecycle.destroyed += 1; } }; } };
  const t = make({ loadTextModule: async () => slow });
  const first = t.tabs.select("text");
  await later(5);
  await t.tabs.select("sign");
  await first;
  await later(80);
  assert.deepEqual(lifecycle, { mounted: 1, destroyed: 1 });
  assert.equal(t.state.camera, 1);
});

test("a module that fails after its tab was left does not put a message on the other tab", async () => {
  const late = make({ loadTextModule: async () => { await later(30); throw new Error("late"); } });
  const first = late.tabs.select("text");
  await later(5);
  await late.tabs.select("sign");
  await first;
  await later(60);
  assert.equal(late.panel.text(), "sign page");
  const slowFail = make({ loadTextModule: async () => ({ mountTextToSign: async () => { await later(30); throw new Error("late"); } }) });
  const second = slowFail.tabs.select("text");
  await later(5);
  await slowFail.tabs.select("sign");
  await second;
  await later(60);
  assert.equal(slowFail.panel.text(), "sign page");
});

test("a missing module shows a plain message and the sign tab keeps working", async () => {
  const t = make({ loadTextModule: async () => { throw new TypeError("Failed to fetch dynamically imported module"); } });
  await t.tabs.select("text");
  assert.match(t.panel.text(), /Text -> sign is not available: its module js\/text2sign\.js could not be loaded\./);
  assert.doesNotMatch(t.panel.text(), /Failed to fetch|TypeError/, "no technical text for the user");
  await t.tabs.select("sign");
  assert.deepEqual([t.state.camera, t.panel.text()], [1, "sign page"]);
  await t.tabs.select("text");
  assert.equal(t.state.camera, 0);
});

test("a module that throws on mount, or has no destroy, or returns nothing, is handled", async () => {
  const broken = { mountTextToSign: () => { throw new Error("boom"); } };
  const t = make({ loadTextModule: async () => broken });
  await t.tabs.select("text");
  assert.match(t.panel.text(), /Text -> sign could not start: boom/);
  await t.tabs.select("sign");
  assert.equal(t.state.camera, 1);
  for (const page of [undefined, {}, null]) {
    const odd = make({ loadTextModule: async () => ({ mountTextToSign: () => page }) });
    await odd.tabs.select("text");
    await odd.tabs.select("sign");
    assert.equal(odd.state.camera, 1, String(page));
  }
  const noExport = make({ loadTextModule: async () => ({}) });
  await noExport.tabs.select("text");
  assert.match(noExport.panel.text(), /could not start/);
});

test("a sign page that throws on mount shows STOPPED and the text tab still works", async () => {
  reset();
  const t = make({ mountSignToText: () => { throw new Error("no Holistic"); } });
  await t.tabs.select("sign");
  assert.match(t.panel.text(), /STOPPED: no Holistic/);
  await t.tabs.select("text");
  assert.equal(stub.stats.mounted, 1);
});

test("as shipped, js/text2sign.js does not exist (404), the shell files and the labelled stub are served", async () => {
  const server = await start(0);
  const get = (path) => new Promise((done, fail) => request({ host: HOST, port: server.address().port, path }, (r) => { r.resume(); r.on("end", () => done(r.statusCode)); }).on("error", fail).end());
  assert.equal(await get("/js/text2sign.js"), 404, "the real module is provided separately");
  for (const path of ["/js/tabs.js", "/js/app.js", "/app.html", "/dev/text2sign_stub.js"]) assert.equal(await get(path), 200, path);
  await new Promise((done) => server.close(done));
  assert.match(readFileSync(new URL("../dev/text2sign_stub.js", import.meta.url), "utf8"), /^\/\/ PLACEHOLDER FOR TESTS ONLY\. This is NOT the text-to-sign tab/);
});
