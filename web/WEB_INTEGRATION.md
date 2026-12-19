# Web integration notes (for the P2 / text-to-sign teammate)

Everything here is read from the code in `web/`. Local only: nothing is hosted.

## Run it

`node web/serve.mjs [port]` (default 8137) listens on 127.0.0.1 only and refuses any other host name or any method but GET and HEAD.
Pages: `http://127.0.0.1:8137/app.html` (the two-tab shell), `live.html` (sign to text alone), `extract.html` and `batch.html` (offline landmark extraction).

## Mounting a tab

`js/app.js` is the example. A tab is a function that puts something in the panel `<div>` and gives back a way to take it away.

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
`demo/calibration_mirror.json`, the MediaPipe files and `ort` files above. `test/live_page.test.mjs` fails on any `http(s)://` or host name in the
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
