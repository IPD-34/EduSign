# Web integration notes (for the P2 / text-to-sign teammate)

Everything here is read from the code in `web/`. Local only: nothing is hosted.

## Run it

`node web/serve.mjs [port]` (default 8137) listens on 127.0.0.1 only and refuses any other host name or any method but GET and HEAD (GET only under `/api/`).
Pages: `http://127.0.0.1:8137/app.html` (the two-tab shell), `live.html` (sign to text alone), `extract.html` and `batch.html` (offline landmark extraction).

## Mounting a tab

`js/tabs.js` (wired by `js/app.js`) is the example. A tab is a function that puts something in the panel `<div>` and gives back a way to take it away.

```js
import { mountSignToText } from "./live.js";
const page = mountSignToText(document.getElementById("panel"));   // options: none are defined yet
await page.destroy();                                              // when another tab is selected
```

- `mountSignToText(container, options)` builds its own markup inside `container`, returns `{ destroy() }`, and throws an `Error` if
  `window.Holistic` is missing: the host page must have `<script src="mediapipe/holistic.js"></script>` (a classic script) before the module runs.
- The host page must have the import map `<script type="importmap">{"imports":{"onnxruntime-web":"/ort/ort.wasm.min.mjs"}}</script>`,
  copied byte for byte (the CSP allows that one inline script by its hash; see below).
- Mount into an empty container. `destroy()` removes only the markup the component made, so the host can show something else afterwards.
- Only one mounted sign-to-text page at a time: they would share the one camera and the SPACE key (a `keydown`/`keyup` listener on `document`).
- A new mount loads the model again and asks for the camera again (the "Start camera" button).
- If another tab is selected while an old page is still letting go, wait for the promise `destroy()` returned before mounting again (`app.js` does).
- A component for the other tab can follow the same shape: `mount(container)` returns `{ destroy() }`; it must give back everything it takes.
- Styles: the component's CSS is `live.css` (classes under `.sign-to-text`); the tab shell's is `app.css`.

## The "Text -> sign" tab: your module

The second tab loads `web/js/text2sign.js` if it exists. It does not exist yet; `web/dev/text2sign_stub.js` is only a labelled stand-in for the tests, not the tab.

```js
// web/js/text2sign.js
export function mountTextToSign(container, { apiBase }) {   // apiBase is "/api"
  // build your markup inside `container` (an empty <div>); no inline scripts or style= attributes (CSP below)
  return { destroy() { /* give back everything you took; remove only your own markup */ } };   // may also return a promise of that
}
```

- Called when the tab is opened; `destroy()` is called when another tab is selected (the same lifecycle as `mountSignToText`). `mountTextToSign` may be `async`.
- If the file is missing, fails to load, or `mountTextToSign` throws, the tab shows a plain message and the "Sign -> text" tab keeps working. An error you throw
  should have a short message a person can read: it is shown as "Text -> sign could not start: <message>".
- Talk to the server only through `apiBase` (relative URLs, e.g. `fetch(apiBase + "/lookup?q=" + encodeURIComponent(word))`): the CSP allows only this origin.
- Do not touch the camera. Do not store anything. Nothing from the dataset goes in a committed file.

### The two endpoints (a proxy in `serve.mjs` to your Python server)

`serve.mjs` forwards, to your server on **127.0.0.1** port `EDUSIGN_TEXT2SIGN_PORT` (default **8140**; must be 1024-65535, else the server will not start):

| Request to `serve.mjs` | Forwarded to your server as | Notes |
|---|---|---|
| `GET /api/lookup?<query>` | `GET /api/lookup?<query>` | the query string goes through unchanged, at most 200 characters (longer: 414) |
| `GET /api/sign/<id>` | `GET /api/sign/<id re-encoded>` | no query string is forwarded |

- `<id>` is a string like `<digits>-<NAME> <n>` with a space, so it arrives as `%20`. The server decodes it ONCE, then accepts only
  `^[0-9]{1,30}-[A-Za-z0-9 _'.()-]{1,100}# Web integration notes (for the P2 / text-to-sign teammate)

Everything here is read from the code in `web/`. Local only: nothing is hosted.

## Run it

`node web/serve.mjs [port]` (default 8137) listens on 127.0.0.1 only and refuses any other host name or any method but GET and HEAD.
Pages: `http://127.0.0.1:8137/app.html` (the two-tab shell), `live.html` (sign to text alone), `extract.html` and `batch.html` (offline landmark extraction).

## Mounting a tab

`js/tabs.js` (wired by `js/app.js`) is the example. A tab is a function that puts something in the panel `<div>` and gives back a way to take it away.

```js
import { mountSignToText } from "./live.js";
const page = mountSignToText(document.getElementById("panel"));   // options: none are defined yet
await page.destroy();                                              // when another tab is selected
```

- `mountSignToText(container, options)` builds its own markup inside `container`, returns `{ destroy() }`, and throws an `Error` if
  `window.Holistic` is missing: the host page must have `<script src="mediapipe/holistic.js"></script>` (a classic script) before the module runs.
- The host page must have the import map `<script type="importmap">{"imports":{"onnxruntime-web":"/ort/ort.wasm.min.mjs"}}</script>`,
  copied byte for byte (the CSP allows that one inline script by its hash; see below).
- Mount into an empty container. `destroy()` removes only the markup the component made, so the host can show something else afterwards.
- Only one mounted sign-to-text page at a time: they would share the one camera and the SPACE key (a `keydown`/`keyup` listener on `document`).
- A new mount loads the model again and asks for the camera again (the "Start camera" button).
- If another tab is selected while an old page is still letting go, wait for the promise `destroy()` returned before mounting again (`app.js` does).
- A component for the other tab can follow the same shape: `mount(container)` returns `{ destroy() }`; it must give back everything it takes.
- Styles: the component's CSS is `live.css` (classes under `.sign-to-text`); the tab shell's is `app.css`.

 (the constant `SIGN_ID_PATTERN` in `serve.mjs`) and forwards it with `encodeURIComponent`. It answers **400**
  (and asks your server nothing) if the decoded id contains `/`, `\`, `%` (a second round of encoding), `..` or a control character, or does not match.
  In the browser, build the URL with `apiBase + "/sign/" + encodeURIComponent(id)` (once).
- Everything else under `/api/` is 404; a method other than GET is 405.
- Only an `Accept` request header is forwarded: no cookies, no authorization, nothing else. Your `Set-Cookie`, `Location` and other headers are dropped; the
  status (200-299 and 400-499; a redirect or a 5xx becomes 502), the `Content-Type` and the body come back. A `text/html` or SVG answer is re-labelled `text/plain`.
- Limits: 5 seconds for the whole answer (else **504**), 20 MB (else **502**). If your server is not running the proxy answers **502** with
  `{"error":"the text-to-sign server is not running"}`; every error the proxy makes is JSON `{"error": "..."}`.
- The answers carry the same security headers as every page (CSP, COOP/COEP, `Cross-Origin-Resource-Policy: same-origin`), so `fetch` from the tab works and nothing else can read them.

### Start both servers (PowerShell, two windows)

```powershell
# window 1: the text-to-sign server (Manasi's; it must listen on 127.0.0.1 and the port below, and answer GET /api/lookup and GET /api/sign/<id>)
<her start command, with its port set to 8140>

# window 2: this server (8137 is the app; EDUSIGN_TEXT2SIGN_PORT only if her server uses another port)
cd 'D:\College\Projects - Resume\ASL-citizen-code'
$env:EDUSIGN_TEXT2SIGN_PORT = '8140'; node web\serve.mjs
```

Open http://127.0.0.1:8137/app.html and select "Text -> sign". The start line of `serve.mjs` prints where the proxy points. Your server never needs to be reachable from anywhere else.

## Files the server serves

`fileFor()` in `serve.mjs` serves, from `web/`, any path whose parts have no dot at the start, no backslash, no colon and are not
`node_modules`. Besides that:

- `/mediapipe/<file>` is the `@mediapipe/holistic` package in `web/node_modules` (nothing else of `node_modules`).
- `/ort/<file>` is only `ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` of `onnxruntime-web`.
- `/demo/<file>` is only `calibration.json` and `calibration_mirror.json` of the `demo` folder.
- `/` opens `extract.html`.

A new page or script under `web/` needs no change in `serve.mjs`; a file from anywhere else needs a route there (add it to an allow-list, as `/ort/` and `/demo/` are).

## CSP and other headers (`HEADERS` in `serve.mjs`, sent with every response)

- `default-src 'self'`; `script-src 'self' 'wasm-unsafe-eval' 'sha256-B/wuPdNjfcdN21+xWIYbElI7nSHCg8cU86jKqLqwBec='`; `connect-src 'self'`;
  `media-src 'self' blob:`; `img-src 'self' blob:`; `object-src 'none'`; `base-uri 'none'`; `form-action 'none'`; `frame-ancestors 'none'`.
- So: no inline scripts except the import map (its hash is in the policy; change one byte and it is blocked), no inline `style=` attributes or
  `onclick=` handlers (use CSS files and `addEventListener`), no remote scripts, images, fonts or requests, no `eval`.
  Workers come from `web/` files (`worker-src` falls back to `script-src 'self'`); a `blob:` worker is blocked.
- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (needed for the ONNX runtime's threads), so
  every resource must be same-origin (`Cross-Origin-Resource-Policy: same-origin`).
- `Cache-Control: no-store`, `Referrer-Policy: no-referrer`. There is no `Permissions-Policy` header, so the camera is not blocked by the server.
- A test (`test/live_page.test.mjs`) fails if the import map of `live.html` or `app.html` does not match the hash in the policy.

## Nothing from the dataset may be committed

Videos show participants' faces. Landmarks, model inputs, logits, predictions, words and file or clip names taken from the dataset stay local
(`data/` is git-ignored). Result files in `web/test/` hold aggregate numbers only. A placeholder or a test must not contain sample words or
signs taken from the dataset.

## No network requests

The page code asks only for relative URLs on 127.0.0.1: `models/stgcn_v1.onnx`, `models/gloss_list.txt`, `demo/calibration.json`,
`demo/calibration_mirror.json`, the MediaPipe files and `ort` files above; the text-to-sign tab (your module) asks only `apiBase + ...`, i.e. `/api/lookup` and `/api/sign/<id>`, which the server forwards to 127.0.0.1. `test/live_page.test.mjs` fails on any `http(s)://` or host name in the
page code, on `console.`, on `localStorage`, `sessionStorage`, `indexedDB`, `XMLHttpRequest`, `WebSocket`, `sendBeacon`, `MediaRecorder`,
`toDataURL`, `toBlob`, `createObjectURL`, downloads or the Cache API, and on any `fetch(` that is not one of the three known ones.
Camera frames are never stored, saved or sent: they exist as in-memory bitmaps until MediaPipe has seen them, and are closed after use.

## How the camera is released

`destroy()` (in `live.js`, through `Lifecycle` in `live_logic.js`) runs these steps once, in this order, and a second call returns the same
promise and does nothing more:

1. Listeners removed (`keydown`, `keyup`, the camera button), the 100 ms timer cleared, the video frame callback cancelled.
2. Every track of the camera stream stopped; the video paused and its `srcObject` cleared; the capture worker (`js/capture_worker.js`) terminated;
   the cloned track the page keeps for the worker path is stopped.
3. Queued bitmaps closed; if a recording is being analysed, it is waited for.
4. The spare MediaPipe (Holistic) instance closed (the one used by a recording closes when that recording ends).
5. The ONNX model released.
6. The component's markup removed.

If `destroy()` is called while the model is loading or the camera is being asked for, whatever arrives late is released as soon as it arrives.
A step that throws does not stop the others. One thing the page cannot do itself: when the camera track was transferred to the worker (path a),
the worker is terminated but the page has no handle on that track to stop it first; the other worker path (b) keeps its clone on the page and stops it.
The code does not verify the camera light on a real camera.
