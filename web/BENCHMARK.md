# Benchmark: speed and size in a real browser (`bench.html`)

The earlier timings were taken in Node. `bench.html` measures the same things in the browser the user runs, for the latency and size table of the paper.
Everything runs on this computer. The video you pick is read locally; no frame is stored or shown; nothing is saved, downloaded or sent; the report
is plain text on the page and does not contain the video's name. No change to `serve.mjs` or to the CSP.

## How to run

1. Close other heavy programs, plug the laptop in, use a current Chrome, and keep the tab visible and in the foreground until it says "done".
2. Start the local server (`node web/serve.mjs`) and open these four addresses, **one after another, one report each** (a page load gives one thread
   setting, because onnxruntime-web starts its wasm backend once per page):
   - `http://127.0.0.1:8137/bench.html?threads=1`
   - `http://127.0.0.1:8137/bench.html?threads=2`
   - `http://127.0.0.1:8137/bench.html?threads=4`
   - `http://127.0.0.1:8137/bench.html` (the default, no value)
3. On each page choose **the same** local `.mp4` (a clip with a signer's hands in it, not longer than a few seconds), click **Run the benchmark**, wait for "done",
   click **Select the report** and copy it (Ctrl+C). Reload (Ctrl+Shift+R) for the next address.

The video must be picked before the run, because the first frame of that video is the cold-start frame (the model and MediaPipe are loaded after the pick).

## What is measured

All times are `performance.now()` differences in milliseconds, in this order:

| Part | What |
|---|---|
| Environment | `navigator.userAgent`, `hardwareConcurrency`, `crossOriginIsolated`, whether wasm threads are available (`crossOriginIsolated`, `SharedArrayBuffer` and shared `WebAssembly.Memory` all present), the thread count requested, and the thread count onnxruntime-web reports after the first session (`ort.env.wasm.numThreads`). The report shows the reported value; if it differs from the request the report says the request had no effect. The page cannot see the real thread pool. |
| Sizes | Decoded body bytes from the browser's resource timing of this page load: the ONNX file, the onnxruntime-web files (`/ort/`), the MediaPipe files (`/mediapipe/`) that were **actually fetched**, and the page JS (`/js/`). Labelled "fetched at run time, not the whole package". No number is hard-coded. |
| Cold start | Fetch of the ONNX file; time of `createModel` (first onnxruntime-web session, includes the wasm start); creation and `initialize()` of MediaPipe Holistic; first frame (frame 1 of the picked video) through MediaPipe. The first-frame cost is reported separately and is not part of the per-frame statistics. |
| Model inference | A synthetic (2, 128, 27) input from a fixed-seed generator (seed 42; no dataset data), batch 1 (default mode) and batch 2 (mirror mode): 5 warm-up runs, then 50 timed runs of `model.logits`. Median, mean, p95, max in ms. |
| MediaPipe per frame | The picked video, frames one after another with the options of the live page (a test compares them with `holistic_extract.js`). Only each `holistic.send` is timed, not the seeking. Statistics over the 60 frames after the first (fewer if the video is shorter; `n` is printed). |
| End to end | After the extraction of all frames of the picked video ("frames ready"): the time of `model.recognise` (preprocessing, model, softmax, top 5) for default (batch 1) and mirror (batch 2), one number each, with the video length in seconds so the ratio is visible. Also the extraction time (MediaPipe only, and wall time with seeking) per video second. |

If no hand is detected in the picked video, `recognise` does not call the model and the report says that the two answer times are not meaningful.

## What to paste back

The whole report block of each of the four pages (labelled by its address), nothing else. It contains no video name or gloss name.

## Limits

- Timings depend on the computer, the Chrome version, power mode and what else is running; say which computer in the paper.
- Extraction here reads the video frame by frame (seeking), not a live camera; the live path adds the capture worker and is not measured here.
- Sizes are what was fetched in this run (uncompressed bodies from the local server); transfer sizes over a network are not measured.
