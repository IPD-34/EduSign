Browser port of the recogniser's preprocessing (plain JavaScript, no dependencies, no network).
Local only: nothing here is hosted; dataset landmarks (data/web_check) and model files (web/models) are never committed.
`js/preprocess.js` is the port of `demo/preprocess_np.py`; the steps are in `demo/PREPROCESS_SPEC.md`.
Run the tests: `cd web; node --test`
The real-clip test is skipped unless `python demo/export_raw75.py` has been run (from the repository root).
