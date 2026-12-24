"""Test of paired_vs_released.py on fake logits (no model, nothing real is read).
    .venv_train\\Scripts\\python.exe demo\\test_paired_vs_released.py
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import eval_checkpoint as ec
import paired_vs_released as pv

N, S, C = 40, 4, 10
TRUTH = np.stack([np.arange(N) % C, np.arange(N) % S]).astype(np.int64)


def logits(n_right_default, n_right_mirror):
    """(2, N, C): the first n clips are right at top-1 (and top-5), the others are wrong at both (the true class gets the lowest score)."""
    out = np.zeros((2, N, C), np.float32)
    for mode, n_right in enumerate((n_right_default, n_right_mirror)):
        out[mode] = np.arange(C)[None, :] * 0.001
        out[mode, np.arange(N), TRUTH[0]] = np.where(np.arange(N) < n_right, 10.0, -10.0)
    return out


def fake_folder(folder, released, a, b):
    """The files eval_checkpoint.py leaves behind, the texts made with its own functions."""
    folder.mkdir()
    for name, value in (("released_float32_A", released), ("baseline_vs_mirror_A", a), ("baseline_vs_mirror_B", b),
                        ("released_float32_truth", TRUTH), ("baseline_vs_mirror_truth", TRUTH)):
        np.save(folder / f"{name}.npy", value)
    results = {"A": ec.evaluate(a, TRUTH[0]), "B": ec.evaluate(b, TRUTH[0])}
    lines = ["PAIRED"]
    lines += ec.comparison("B default minus A default", results["A"]["default"], results["B"]["default"])
    lines += ec.comparison("B mirror V2 minus A mirror V2", results["A"]["mirror"], results["B"]["mirror"])
    lines += ec.comparison("B default minus A mirror V2 (does training with the mirror beat the test-time mirror?)",
                           results["A"]["mirror"], results["B"]["default"])
    lines += ["", *ec.signer_section(results, TRUTH[1], S)]
    (folder / "baseline_vs_mirror.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = ec.table("checkpoint A", ec.evaluate(released, TRUTH[0]), TRUTH[1], S)
    (folder / "released_float32.txt").write_text("\n".join(table) + "\n", encoding="utf-8")


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="paired-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        released = logits(20, 24)
        fake_folder(self.tmp / "s0", released, logits(30, 26), logits(18, 24))
        fake_folder(self.tmp / "s1", released, logits(22, 24), logits(20, 20))
        self.dirs = {0: self.tmp / "s0", 1: self.tmp / "s1"}
        self.out = self.tmp / "out.txt"

    def test_numbers_self_check_and_signers(self):
        said = []
        pv.run(self.dirs, self.out, said.append)
        self.assertEqual(said, ["seed 0 REPRODUCES: yes", "seed 1 REPRODUCES: yes"])
        text = self.out.read_text(encoding="utf-8")
        block = text.split("A (baseline) default minus released default")[1]
        self.assertIn("top-1: released 20/40 50.00%, model 30/40 75.00%", block)
        self.assertIn("+25.00 points", block.split("signer bootstrap")[0])
        self.assertIn("only model right 10, only released right 0, same 30", block)
        self.assertIn("model better in 4 of 4 signers (equal in 0)", block.split("top-5")[0])                  # clips 20..29 touch every signer
        self.assertIn("signer 1: released 50.00%, model 80.00%, difference +30.00 points", block)        # signer 1: clips 0,4,..,36
        worse = text.split("B (mirror-trained) default minus released default")[1]
        self.assertIn("-5.00 points", worse.split("signer bootstrap")[0])
        self.assertIn("only model right 0, only released right 2, same 38", worse)
        flip = text.split("released mirror V2 minus released default")[1]
        self.assertIn("top-1: default 20/40 50.00%, mirror V2 24/40 60.00%", flip)
        self.assertIn("+10.00 points", flip.split("signer bootstrap")[0])
        self.assertEqual(text.count("minus released default"), 2 * 3)                                 # per seed: A, B and released V2 - default
        expected = ec.signer_ci(np.r_[np.zeros(20), np.ones(10), np.zeros(10)], TRUTH[1], S)
        self.assertIn(f"signer bootstrap: {100 * expected[0]:+.2f} points [{100 * expected[1]:+.2f}, {100 * expected[2]:+.2f}]", block)

    def test_a_saved_number_that_differs_stops_before_writing(self):
        path = self.tmp / "s1" / "baseline_vs_mirror.txt"
        path.write_text(path.read_text(encoding="utf-8").replace("top-1: -", "top-1: +", 1), encoding="utf-8")
        said = []
        with self.assertRaises(SystemExit):
            pv.run(self.dirs, self.out, said.append)
        self.assertEqual(said, ["seed 0 REPRODUCES: yes", "seed 1 REPRODUCES: no"])
        self.assertFalse(self.out.exists())

    def test_other_truth_stops(self):
        np.save(self.tmp / "s0" / "baseline_vs_mirror_truth.npy", TRUTH[:, ::-1])
        with self.assertRaises(SystemExit) as e:
            pv.run(self.dirs, self.out, lambda *_: None)
        self.assertIn("truth arrays", str(e.exception))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
