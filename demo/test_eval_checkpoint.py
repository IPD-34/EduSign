"""Small tests of eval_checkpoint.py (CPU, one thread, at most 50 clips of the test signers; no full run).
    .venv_train\\Scripts\\python.exe demo\\test_eval_checkpoint.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import eval_checkpoint as ec

CLIPS = 50
CACHE = {}


def rows50():
    if "rows" not in CACHE:
        CACHE["rows"], CACHE["poses"] = ec.read_index("test", CLIPS)
    return CACHE["rows"], CACHE["poses"]


def predictions(logits):
    return torch.argsort(torch.softmax(torch.from_numpy(np.asarray(logits, np.float64)), dim=1), dim=1, descending=True).numpy()[:, 0]


class Tests(unittest.TestCase):
    def test_1_mirror_mode_equals_the_existing_v2(self):
        import live_v2
        rows, poses = rows50()
        model, kind = ec.load_model(ec.WEIGHTS, torch.float64, torch.device("cpu"))
        mine = ec.score(model, rows[:3], poses, torch.float64, torch.device("cpu"))
        worst = 0.0
        for i, r in enumerate(rows[:3]):
            existing = live_v2.sign_logits(np.load(poses / f"{r['clip_id']}.npy"), mirror=True).numpy()[0]
            worst = max(worst, float(np.abs(mine[1, i].astype(np.float64) - existing).max()))
        print(f"\nmirror V2, eval_checkpoint (float64, then stored as float32) vs live_v2.sign_logits(mirror=True), 3 clips: max abs difference {worst:.3e}")
        self.assertLess(worst, 1e-4, "only the float32 storage of the logits")
        existing_default = [live_v2.sign_logits(np.load(poses / f"{r['clip_id']}.npy"), mirror=False).numpy()[0] for r in rows[:3]]
        print(f"default mode vs live_v2.sign_logits: max abs difference {float(np.abs(mine[0] - np.array(existing_default)).max()):.3e}")

    def test_2_released_weights_top1_equals_the_existing_scoring_code_on_50_clips(self):
        from live import load_model as existing_model
        from dataset_local import preprocess
        from reliability_eval import hits
        rows, poses = rows50()
        truth = np.array([int(r["class_index"]) for r in rows])
        model, _ = existing_model()                                           # the code path of enrol_features_test_signers.py
        with torch.no_grad():
            existing = model(torch.stack([preprocess(np.load(poses / f"{r['clip_id']}.npy")) for r in rows])).numpy()
        saved = np.load(ec.DATA / "features_test_signers.npz")["logits"][:CLIPS]
        print(f"\nexisting code on the same {CLIPS} clips: top-1 {int(hits(existing, truth)[0].sum())}/{CLIPS}; saved baseline file (first {CLIPS} clips): "
              f"top-1 {int(hits(saved, truth)[0].sum())}/{CLIPS}; they differ in {int((predictions(existing) != predictions(saved)).sum())} predictions")
        for name in ("float64", "float32"):
            dtype = getattr(torch, name)
            mine, _ = ec.load_model(ec.WEIGHTS, dtype, torch.device("cpu"))
            logits = ec.score(mine, rows, poses, dtype, torch.device("cpu"))
            differing = int((predictions(logits[0]) != predictions(existing)).sum())
            print(f"eval_checkpoint {name}: top-1 {int(hits(logits[0], truth)[0].sum())}/{CLIPS}, differing predictions vs the existing code: {differing}, "
                  f"max abs logit difference {float(np.abs(logits[0] - existing).max()):.3e}")
            if name == "float64":
                self.assertEqual(differing, 0)
                self.assertEqual(int(hits(logits[0], truth)[0].sum()), int(hits(existing, truth)[0].sum()))
            else:
                self.assertLessEqual(differing, 1, "float32 may flip a near tie; the number is printed above")

    def test_3_sealed_refuses_without_the_flag_before_reading_anything(self):
        original = ec.read_index
        ec.read_index = lambda *a, **k: self.fail("a sealed file was read before the refusal")
        try:
            with self.assertRaises(SystemExit) as cm:
                ec.main(["--ckpt", str(ec.WEIGHTS), "--set", "sealed"])
        finally:
            ec.read_index = original
        self.assertIn("refused", str(cm.exception))
        print(f"\nsealed without --allow-sealed: {cm.exception}")
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit) as cm2:
            ec.main(["--ckpt", str(ec.WEIGHTS), "--out", str(Path(folder) / "r.txt")])
        self.assertIn("under data", str(cm2.exception))

    def test_4_bootstrap_matches_a_hand_computation(self):
        values = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], float)
        idx = np.random.default_rng(42).integers(0, 10, (2000, 10))
        means = values[idx].mean(axis=1)
        expected = (values.mean(), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
        got = ec.boot_ci(values)
        self.assertEqual(tuple(map(float, got)), expected)
        a = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1], float)
        b = np.array([1, 0, 1, 1, 1, 0, 1, 1, 0, 1], float)
        p = ec.paired(a, b)
        d = b - a
        hand = (d.mean(), float(np.percentile(d[idx].mean(axis=1), 2.5)), float(np.percentile(d[idx].mean(axis=1), 97.5)))
        self.assertEqual((p["mean"], p["low"], p["high"]), hand)
        self.assertEqual((p["b_only"], p["a_only"], p["both_or_neither"]), (3, 1, 6), "counted by hand: B right only at 2,3,7; A right only at 1")
        print(f"\nbootstrap on a fake array: {tuple(round(float(x), 4) for x in got)} = the hand computation; paired {p}")

    def test_5_unknown_checkpoint_formats_stop_with_an_error(self):
        released = torch.load(ec.WEIGHTS, map_location="cpu", weights_only=True)
        wrong_shape = dict(released)
        key = next(k for k in wrong_shape if wrong_shape[k].ndim == 2)
        wrong_shape[key] = wrong_shape[key][:1]
        cases = {"a tensor": torch.zeros(3), "other keys": {"w": torch.zeros(2)}, "resume style": {"epoch": 1, "model": released},
                 "a key missing": {k: v for k, v in list(released.items())[1:]}, "a wrong shape": wrong_shape}
        with tempfile.TemporaryDirectory() as folder:
            for name, content in cases.items():
                path = Path(folder) / "x.pt"
                torch.save(content, path)
                with self.assertRaises(SystemExit, msg=name) as cm:
                    ec.load_model(path, torch.float32, torch.device("cpu"))
                self.assertIn("unknown checkpoint format", str(cm.exception), name)
            (Path(folder) / "garbage.pt").write_bytes(b"not a checkpoint")
            with self.assertRaises(SystemExit) as cm:
                ec.load_model(Path(folder) / "garbage.pt", torch.float32, torch.device("cpu"))
            self.assertIn("unknown checkpoint format", str(cm.exception))
            torch.save(released, Path(folder) / "best.pt")                      # the format of train_stgcn.py's best.pt
            _, kind = ec.load_model(Path(folder) / "best.pt", torch.float32, torch.device("cpu"))
            self.assertIn("train_stgcn.py checkpoint", kind)
            _, kind_released = ec.load_model(ec.WEIGHTS, torch.float32, torch.device("cpu"))
            self.assertIn("the released weights", kind_released)
            print(f"\nformat detected: released file -> {kind_released}\n                 other file with the same keys -> {kind}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
