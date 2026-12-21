"""Small tests of calibrate_checkpoint.py: CPU, one thread, 50 validation clips at most, the released weights. No full 1,000-clip fit.
    .venv_train\\Scripts\\python.exe demo\\test_calibrate_checkpoint.py
Scratch files go to data/calibrate_checkpoint_test_tmp (git-ignored) and the folder is removed at the end.
"""
import contextlib
import io
import shutil
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import calibrate_checkpoint as cc
import calibrate_val as cv
import eval_checkpoint as ec
from reliability_eval import softmax

CLIPS = 50
BASE = cc.DATA / "calibrate_checkpoint_test_tmp"
RELEASED = str(ec.WEIGHTS)


def setUpModule():
    BASE.mkdir(exist_ok=True)


def tearDownModule():
    if BASE.resolve() == (cc.DATA / "calibrate_checkpoint_test_tmp").resolve() and BASE.is_dir():
        shutil.rmtree(BASE)


class Tests(unittest.TestCase):
    def test_1_writes_three_files_for_the_released_weights_on_50_clips(self):
        folder = BASE / "t1"
        folder.mkdir()
        began = time.time()
        self.assertEqual(cc.main(["--ckpt", RELEASED, "--max-clips", str(CLIPS), "--out-prefix", str(folder / "cal")]), 0)
        seconds = time.time() - began
        print(f"\n{CLIPS} clips, both modes, float64, 1 thread, including the model build: {seconds:.0f} s")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["cal.json", "cal_mirror.json", "cal_report.txt"])
        for name in ("cal.json", "cal_mirror.json"):
            text = (folder / name).read_text(encoding="utf-8")
            data = __import__("json").loads(text)
            self.assertEqual(list(data), list(cc.KEYS))
            self.assertEqual(text, __import__("json").dumps(data, indent=2) + "\n", "the same layout as calibration.json")
        existing = (cc.DEMO / "calibration.json").read_text(encoding="utf-8")
        self.assertEqual(existing.count("\n"), (folder / "cal.json").read_text(encoding="utf-8").count("\n"), "same number of lines as calibration.json")
        report = (folder / "cal_report.txt").read_text(encoding="utf-8")
        for needle in ("temperature", "ECE (15 bins) before scaling", "threshold rule", "validation clips 50 from"):
            self.assertIn(needle, report)
        # the scoring loop equals eval_checkpoint's, and the logits equal the saved validation logits of the same clips
        stems, y, _ = cc.read_validation(CLIPS)
        model, _ = ec.load_model(ec.WEIGHTS, torch.float64, torch.device("cpu"))
        plain, mirrored, coverage = cc.score_clips(model, stems[:5], torch.float64, torch.device("cpu"))
        theirs = ec.score(model, [{"clip_id": s} for s in stems[:5]], cv.POSES, torch.float64, torch.device("cpu"))
        self.assertTrue(np.array_equal(plain.astype(np.float32), theirs[0]) and np.array_equal(((plain + mirrored) / 2).astype(np.float32), theirs[1]),
                        "same logits as eval_checkpoint.score")
        saved = np.load(cc.DATA / "features_val_calib.npz")
        diff = float(np.abs(plain - saved["logits"][:5]).max())
        print(f"logits of the first 5 clips vs data/features_val_calib.npz: max abs difference {diff:.3e}; labels equal: {bool(np.array_equal(y[:5], saved['true_idx'][:5]))}")
        self.assertLess(diff, 1e-9)
        self.assertTrue(np.array_equal(y[:5], saved["true_idx"][:5]))

    def test_2_refuses_to_overwrite_and_protected_names(self):
        folder = BASE / "t2"
        folder.mkdir()
        original = cc.score_clips
        cc.score_clips = lambda *a, **k: self.fail("scoring started although the outputs were refused")
        try:
            (folder / "x_mirror.json").write_text("{}", encoding="utf-8")
            cases = {"existing file": [str(folder / "x")], "existing calibration name": [str(cc.DEMO / "calibration")],
                     "old calibration name": [str(cc.DEMO / "calibration_old_test300")], "mirror name": [str(cc.DEMO / "calibration_mirror")],
                     "protected name in another folder": [str(folder / "calibration")], "outside demo and data": [str(Path.home() / "x")],
                     "inside train_landmarks": [str(cc.DATA / "train_landmarks" / "x")], "inside sealed_signers": [str(cc.DATA / "sealed_signers" / "x")]}
            for name, prefix in cases.items():
                with self.assertRaises(SystemExit, msg=name) as cm:
                    cc.main(["--ckpt", RELEASED, "--out-prefix", *prefix])
                print(f"{name}: {cm.exception}")
                self.assertTrue(str(cm.exception).startswith("STOP"), name)
        finally:
            cc.score_clips = original
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["x_mirror.json"], "nothing was written")

    def test_3_the_fit_matches_a_grid_and_hand_check_on_fake_logits(self):
        rng = np.random.default_rng(3)
        n, k = 300, 12
        raw = rng.normal(size=(n, k)) * 3
        y = np.array([rng.choice(k, p=softmax((raw[i:i + 1] / 2.0))[0]) for i in range(n)])      # labels drawn at T = 2
        coverage = rng.uniform(0.2, 1.0, n)
        values, stats = cc.fit_mode(raw, y, coverage)

        def nll(t):
            z = raw / t
            z = z - z.max(1, keepdims=True)
            return float(-(z[np.arange(n), y] - np.log(np.exp(z).sum(1))).mean())
        grid = np.linspace(0.5, 5, 9001)
        best = grid[int(np.argmin([nll(t) for t in grid]))]
        print(f"\nfake logits: fitted T {values['temperature']:.5f}, grid minimum {best:.5f} (labels drawn at T=2)")
        self.assertAlmostEqual(values["temperature"], best, delta=1e-3)
        conf = softmax(raw / values["temperature"]).max(1)
        self.assertEqual(values["conf_threshold"], float(np.sort(conf)[int(0.3 * n)]), "the 70%-kept rule by hand")
        self.assertAlmostEqual(stats["kept"], 0.7, delta=0.02)
        correct = raw.argmax(1) == y
        edges = np.quantile(coverage, [0, .25, .5, .75, 1])
        group = np.digitize(coverage, edges[1:-1], right=True)
        best_group = max((correct[group == g].mean(), g) for g in range(4))[1]
        self.assertEqual(values["min_coverage"], np.floor(coverage[group == best_group].min() * 1000) / 1000, "the min_coverage rule by hand")
        self.assertEqual(list(values), list(cc.KEYS))

    def test_4_refuses_test_and_sealed(self):
        original = cc.read_validation
        cc.read_validation = lambda *a, **k: self.fail("a file was read before the refusal")
        try:
            for argv in (["--set", "test"], ["--set", "sealed"], ["--index", str(cc.DATA / "test_signers_index.csv")], ["--index", str(cc.DATA / "sealed_signers_index.csv")]):
                with self.assertRaises(SystemExit, msg=str(argv)) as cm:
                    cc.main(["--ckpt", RELEASED, "--out-prefix", str(BASE / "t4"), *argv])
                print(f"\n{argv}: {cm.exception}")
                self.assertTrue(str(cm.exception).startswith("STOP"))
        finally:
            cc.read_validation = original
        self.assertFalse(Path(cc.cv.SAMPLE).as_posix().find("test_signers") >= 0 or Path(cc.cv.SAMPLE).as_posix().find("sealed") >= 0)
        self.assertEqual(Path(cc.cv.SAMPLE).name, "sample.csv")

    def test_5_check_against_prints_differences_and_writes_nothing(self):
        folder = BASE / "t5"
        folder.mkdir()
        before = {p.name: p.read_bytes() for p in cc.DEMO.glob("calibration*.json")}
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cc.main(["--ckpt", RELEASED, "--max-clips", str(CLIPS), "--check-against", str(cc.DEMO / "calibration.json")])
        text = buffer.getvalue()
        print("\n" + text[text.index("CHECK AGAINST"):])
        self.assertEqual(code, 0, "50 clips: differences are expected, not an error")
        self.assertIn("NOTE: fitted on 50 clips, the existing files on 1000", text)
        self.assertIn("calibration_mirror.json", text)
        self.assertEqual({p.name: p.read_bytes() for p in cc.DEMO.glob("calibration*.json")}, before, "the calibration files are untouched")
        self.assertEqual(list(folder.iterdir()), [])
        with self.assertRaises(SystemExit):
            cc.main(["--ckpt", RELEASED, "--check-against", str(cc.DEMO / "calibration.json"), "--out-prefix", str(folder / "x")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
