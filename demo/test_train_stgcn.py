"""Tests of train_stgcn.py on CPU with fake data and the 400 pilot clips (data/train_landmarks_pilot, read only). No real training.
    .venv\\Scripts\\python.exe demo\\test_train_stgcn.py
The runs use --dtype float32 only to be quick on a CPU; the upstream recipe is float64 (the default of train_stgcn.py).
"""
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import train_stgcn as t
from dataset_local import preprocess

PILOT = t.DATA / "train_landmarks_pilot"
SETUP = {}


def setUpModule():
    torch.set_default_dtype(torch.float64)          # the upstream dtype, which is what train_stgcn.py uses unless told otherwise


def pilot():
    if not SETUP:
        SETUP["digest"], SETUP["rows"], SETUP["clips"] = t.load_inputs(t.VOCAB, PILOT)
    return SETUP["rows"], SETUP["clips"]


def fake_raw(frames=20, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.random((frames, 75, 2)).astype(np.float32)
    raw[3:6, 33:54] = 0                      # a hand not detected in some frames
    raw[:, 54:75] = 0                        # left hand never detected
    return raw


class MirrorTests(unittest.TestCase):
    def test_1_mirror_twice_returns_the_original(self):
        """x -> 1 - x is not bit-exact twice in floating point: every value except x is exactly the original, x is within one rounding."""
        mirror = t.get_mirror()
        arrays = [fake_raw()] + [c["landmarks"] for c in pilot()[1][:3]]
        arrays += [a.astype(np.float64) for a in arrays]
        worst = {}
        for raw in arrays:
            back = mirror(mirror(raw))
            self.assertEqual(back.dtype, raw.dtype)
            self.assertTrue(np.array_equal(back[:, :, 1], raw[:, :, 1]), "y is exactly the original")
            self.assertTrue(np.array_equal(back == 0, raw == 0), "undetected points are exactly the original zeros")
            diff = float(np.abs(back - raw).max())
            worst[str(raw.dtype)] = max(worst.get(str(raw.dtype), 0.0), diff)
            self.assertLessEqual(diff, 1.3e-7 if raw.dtype == np.float32 else 2.3e-16)
            self.assertFalse(np.array_equal(mirror(raw), raw), "the mirror changes something")
        print(f"\nmirror twice, largest absolute difference to the original (only x, only rounding): {worst}")
        flipped = mirror(fake_raw())
        self.assertTrue(np.all(flipped[3:6, 54:75] == 0), "undetected points stay zero")

    def test_2_training_mirror_is_the_one_of_mirror_tta_and_live_v2(self):
        import mirror_tta
        self.assertIs(t.get_mirror(), mirror_tta.mirror)
        self.assertIn("from mirror_tta import mirror", (Path(t.__file__).parent / "live_v2.py").read_text(encoding="utf-8"))
        worst = 0.0
        for c in pilot()[1][:3]:
            raw = c["landmarks"]
            padded = np.zeros((len(raw), 543, 2), dtype=np.float32)           # the live path passes (frames, 543, 2)
            padded[:, :75] = raw
            worst = max(worst, float(np.abs(mirror_tta.mirror(padded)[:, :75] - t.get_mirror()(raw)).max()))
        print(f"\nmax abs difference, training mirror vs mirror_tta.mirror on the live (T, 543, 2) layout, 3 pilot clips: {worst}")
        self.assertEqual(worst, 0.0)

    def test_3_training_input_equals_dataset_local_preprocess(self):
        worst = 0.0
        for c in pilot()[1][:3]:
            raw = c["landmarks"]
            padded = np.zeros((len(raw), 543, 2), dtype=np.float64)
            padded[:, :75] = raw
            ours = t.model_input(raw).double()
            reference = preprocess(padded)
            self.assertEqual(tuple(ours.shape), (2, 128, 27))
            worst = max(worst, float((ours - reference).abs().max()))
        print(f"\nmax abs difference, model_input vs dataset_local.preprocess, 3 pilot clips (default dtype {torch.get_default_dtype()}): {worst}")
        self.assertEqual(worst, 0.0)

    def test_4_batch_shape_and_labels(self):
        clips = pilot()[1][:6]
        coin = np.random.default_rng(0)
        import pose_transforms
        transforms = pose_transforms.Compose([pose_transforms.ShearTransform(0.1), pose_transforms.RotatationTransform(0.1)])
        x, y = t.batch_of(clips, t.get_mirror(), coin, transforms)
        self.assertEqual(tuple(x.shape), (6, 2, 128, 27))
        self.assertEqual(y.dtype, torch.long)
        self.assertTrue(((y >= 0) & (y <= 2730)).all())
        self.assertTrue(torch.isfinite(x).all())

    def test_5_signer_split_is_deterministic_and_disjoint(self):
        rows, clips = pilot()
        people = [p for p, _ in rows]
        a, b = t.signer_split(people), t.signer_split(list(reversed(people)))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3, "35 signers: the 10th, 20th and 30th")
        self.assertEqual(sorted(a), [sorted(set(people))[i] for i in (9, 19, 29)])
        train, val, held = t.split_clips(rows, clips)
        self.assertEqual(held, 3)
        in_train = {rows[c["clip_id"]][0] for c in train}
        in_val = {rows[c["clip_id"]][0] for c in val}
        self.assertFalse(in_train & in_val)
        self.assertEqual(in_val - a, set())
        self.assertEqual(len(train) + len(val), len(clips))
        print(f"\nheld-out signers {held}, pilot clips: train {len(train)}, held-out {len(val)}")
        self.assertTrue(val, "the pilot has held-out clips")
        self.assertTrue(t.signer_split(people[:5000]) <= set(people), "the split uses the csv, not the extracted clips")

    def test_upstream_values_are_the_ones_in_the_upstream_file(self):
        code = (t.ROOT / "ST-GCN" / "stgcn_training.py").read_text(encoding="utf-8")
        for text in ["lr = 1e-3", "max_epoch = 100", "T_max=10", "batch_size=32", "batch_size=64", "ShearTransform(0.1)", "RotatationTransform(0.1)",
                     "dropout_ratio=0.05", "n_features = 256", "torch.set_default_dtype(torch.float64)", "optim.Adam(pose_model.parameters(), lr=lr)",
                     "scheduler.step(tot_loss * num_steps_per_update / num_iter)", "torch.manual_seed(0)"]:
            self.assertIn(text, code)
        edges = re.search(r"'inward_edges': (\[\[.*?\]\])\}", code, re.S).group(1)
        self.assertEqual(eval(edges), t.GRAPH_ARGS["inward_edges"])
        torch.set_default_dtype(torch.float64)
        model = t.build_network()
        self.assertEqual(model.decoder.classifier.out_features, 2731)
        self.assertTrue(all(p.dtype == torch.float64 for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()) > 0, True)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        pilot()

    def tearDown(self):
        self.temp.cleanup()
        torch.set_default_dtype(torch.float64)

    def args(self, variant, out, *extra):
        return t.parse(["--variant", variant, "--data-dir", str(PILOT), "--out", str(out), "--device", "cpu", "--dtype", "float32",
                        "--max-clips", "64", "--batch-size", "32", *extra])

    def test_6_one_epoch_on_both_variants_then_resume(self):
        for variant in ("baseline", "mirror"):
            out = self.root / variant
            lines = []
            result = t.run(self.args(variant, out, "--epochs", "1"), log=lines.append)
            self.assertEqual(len(result["history"]), 1)
            names = sorted(p.name for p in out.iterdir())
            self.assertEqual(names, ["best.pt", "last.pt", "log.txt", "resume.pt"], "checkpoints written, no temporary file left")
            first = result["history"][0]
            self.assertTrue(math.isfinite(first["train_loss"]) and 0 <= first["held_out_top1"] <= 1)
            expected = 1e-3 * (1 + math.cos(math.pi * first["held_out_loss"] / 10)) / 2
            self.assertAlmostEqual(first["lr_next"], expected, places=12, msg="scheduler.step(validation loss), as upstream")
            text = "\n".join(lines)
            self.assertIn('"held_out_signers": 3', text)
            self.assertIn("held_out_clips", text)
            self.assertIn(f'"variant": "{variant}"', text)
            self.assertIsNone(re.search(r"\bP\d+\b", text), "no participant id in the log")
            self.assertEqual(out.joinpath("log.txt").read_text(encoding="utf-8").strip().splitlines(), lines)
            lines2 = []
            again = t.run(self.args(variant, out, "--epochs", "2", "--resume"), log=lines2.append)
            self.assertTrue(any("resumed after epoch 1" in line for line in lines2))
            self.assertEqual([h["epoch"] for h in again["history"]], [1, 2])
            self.assertEqual(again["history"][0], first, "the first epoch is kept as it was")
            state = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["epoch"], 2)
            print(f"\n{variant}: 1 epoch + resume to 2 epochs ok; held-out top-1 per epoch {[round(h['held_out_top1'], 3) for h in again['history']]}")

    def test_resume_refuses_another_variant(self):
        out = self.root / "x"
        t.run(self.args("baseline", out, "--epochs", "1"), log=lambda s: None)
        with self.assertRaises(SystemExit):
            t.run(self.args("mirror", out, "--epochs", "2", "--resume"), log=lambda s: None)

    def test_7_tiny_overfit_lowers_the_training_loss(self):
        args = t.parse(["--variant", "baseline", "--data-dir", str(PILOT), "--out", str(self.root / "o"), "--device", "cpu", "--dtype", "float32",
                        "--max-clips", "32", "--batch-size", "8", "--epochs", "10"])
        history = t.run(args, log=lambda s: None)["history"]
        losses = [h["train_loss"] for h in history]
        print(f"\ntraining loss per epoch on 32 clips: {[round(v, 3) for v in losses]}")
        self.assertLess(losses[-1], losses[0] - 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
