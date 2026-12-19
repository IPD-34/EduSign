Browser port of the recogniser's preprocessing (plain JavaScript, no dependencies, no network).
Local only: nothing here is hosted; dataset landmarks (data/web_check) and model files (web/models) are never committed.
`js/preprocess.js` is the port of `demo/preprocess_np.py`; the steps are in `demo/PREPROCESS_SPEC.md`.
Run the tests: `cd web; node --test`
The real-clip test is skipped unless `python demo/export_raw75.py` has been run (from the repository root).

## Browser landmarks against Python landmarks

1. From the repository root: `.venv\Scripts\python.exe demo\export_py_landmarks_json.py`
2. `node web\serve.mjs`, then open the printed address (http://127.0.0.1:8137/) in Chrome.
3. Pick one video listed in `data\web_check\videos_to_pick.txt` and wait for "done: N frames".
4. Click the download link and move the JSON to `data\web_check\browser_landmarks\` (keep its name).
5. Reload the page and repeat for all 10 videos.
6. `cd web; node --test test/compare_landmarks.mjs`

Options used (to match Python): modelComplexity 1, smoothLandmarks true, minDetectionConfidence 0.5, minTrackingConfidence 0.5,
refineFaceLandmarks false, enableSegmentation false, selfieMode false. JavaScript has no static_image_mode option; it always tracks.

## Model on Python landmarks against browser landmarks

After both landmark folders hold the same 10 clips: `cd web; node --test test/e2e_mini.mjs`. It runs the JavaScript preprocessing and
model on both, default and mirrored, prints the words per clip, and writes `test/results_e2e_mini.txt` (no words, no file names).
It skips if the folders are missing. 10 clips is a check of the two pipelines, not an accuracy measurement.

## All test videos in one batch, and the paired accuracy comparison

1. From the repository root: `.venv\Scripts\python.exe demo\export_py_landmarks_json.py --all`
2. `node web\serve.mjs` (if it says the address is in use, a server is already running), open http://127.0.0.1:8137/batch.html in Chrome.
3. Click "1. Pick videos folder" and pick `data\videos_test` (read only).
4. Click "2. Pick output folder", pick `data\web_check\browser_all`, and allow Chrome to save changes there.
5. Click "3. Start". Keep the tab visible and in the foreground, the laptop plugged in and awake.
6. Wait for "FINISHED". To stop early, reload the page; on the next start, videos that have a json file are skipped.
7. `cd web; node --test test/accuracy_browser_vs_python.mjs` writes `test/results_browser_accuracy.txt` (aggregates only).

The extraction is in `js/holistic_extract.js`, used by `extract.html` and `batch.html`. A browser without the folder picker
falls back to picking the folder through a file input and normal downloads; then nothing is skipped on a second run.

## Live sign-to-text page

1. Restart the server if it is already running (it has new routes): stop it with Ctrl+C, then from the repository root `node web\serve.mjs`.
2. Open http://127.0.0.1:8137/live.html in Chrome, click "Start camera" and allow the camera.
3. Wait for "SPACE: start / stop" (the model loads and 15 camera frames are discarded), press SPACE, sign, press SPACE again.
4. The top 5 words with probabilities appear; "Unsure" shows when the confidence is below the calibration threshold.
5. "mirror averaging" (off by default) uses `demo\calibration_mirror.json`; "skeleton only" hides the camera picture and draws the landmarks.

Behaviour as `demo\live_v2.py`. The camera picture is never stored, saved or sent; only landmark numbers are kept in memory, and
the page requests nothing but 127.0.0.1. The logic without browser code is in `js\live_logic.js`, tested by `test\live_logic.test.mjs`
and `test\live_page.test.mjs`. Not tested with a real camera.

The line under the answer on `live.html` (counts and milliseconds only) tells why a recording has fewer frames than the camera
rate: the camera track's reported rate, requestVideoFrameCallback calls, frames queued, frames skipped by the page, frames the browser
showed that got no callback ("missed", measured with presentedFrames), frames handed to MediaPipe, and MediaPipe's time per frame.

**Camera capture in a worker thread.** `live.html` reads the camera frames in `js/capture_worker.js` (MediaStreamTrackProcessor on a clone of
the camera track), crops each to the 4:3 centre region of `live_v2.py`, and passes it as an ImageBitmap to the page, in order, up to 234 frames. MediaPipe on
the page therefore cannot make it miss frames, as in `live_v2.py`; after SPACE the page keeps processing until the queue is empty ("Analysing N frames left").
Three ways to get frames are tried in this order: (a) the camera track is transferred to the worker, which makes the MediaStreamTrackProcessor
(needs it in workers); (b) the page makes the MediaStreamTrackProcessor and transfers its `readable` stream to the worker (needs it on the page);
(c) callbacks on the page, which drops frames while MediaPipe is busy. Only (c) shows the red warning, followed by the real cause: whether
MediaStreamTrackProcessor exists on the page and in the worker, and the error name and message of each attempt. The diagnostics line says which
path ran, and for (b) why (a) failed. Both worker paths are only tested here with stand-in streams; MDN says the API is meant for dedicated workers and shows only
the track transfer (a); that the stream transfer (b) works in Chrome is not stated there.

Memory: until MediaPipe has used them, up to 234 frames wait as ImageBitmaps of 640x480 pixels, about 234 x 640 x 480 x 4 bytes = 290 MB
(more with a larger camera picture); each is closed after use. No cheaper way keeps the pixels as they are; compressing the frames would change them.
`dev/fake_camera_worker.js` is a test-only stand-in camera and is not used by any page.

**Reusable component and app shell.** `js/live.js` exports `mountSignToText(container, options)` returning `{ destroy() }`; `live.html` mounts it through
`js/live_main.js`, and `app.html` (`js/app.js`) shows it in a "Sign -> text" tab, destroyed when the "Text -> sign" placeholder tab is selected.
See `WEB_INTEGRATION.md`. Open http://127.0.0.1:8137/app.html after restarting the server. Not tested with a real camera.
