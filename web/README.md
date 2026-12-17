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
