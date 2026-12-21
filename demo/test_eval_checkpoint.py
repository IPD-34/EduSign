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


# ---- signer-level bootstrap (synthetic data only: fake ids, no model, no files of the project)

GOLDEN_A = 'CHECKPOINT EVALUATION (numbers only: no clip, gloss or participant name)\n\nset: test signers, 40 clips, 5 signers; dtype float32; device cpu; batches of 50\ndefault = one pass; mirror V2 = (original + mirrored logits) / 2; top-1 and top-5 by softmax rank\ncheckpoint A: a.pt, SHA256 baf2539bcad4c55d719a161c042b6787b5498b12fc45165f967ceba677a92278; format: fake format\n\ncheckpoint A\ngroup     clips     default top-1   default top-5   mirror V2 top-1 mirror V2 top-5\nsigner 1      8        1/8 12.50%      1/8 12.50%        3/8 37.50%      5/8 62.50%\nsigner 2      6        1/6 16.67%      2/6 33.33%        2/6 33.33%      3/6 50.00%\nsigner 3      7        2/7 28.57%      3/7 42.86%        2/7 28.57%      4/7 57.14%\nsigner 4      9        2/9 22.22%      3/9 33.33%        5/9 55.56%      6/9 66.67%\nsigner 5     10       2/10 20.00%     5/10 50.00%       4/10 40.00%     4/10 40.00%\npooled       40       8/40 20.00%    14/40 35.00%      16/40 40.00%    22/40 55.00%\npooled default top-1: 20.00% [7.50%, 32.50%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled default top-5: 35.00% [20.00%, 50.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-1: 40.00% [25.00%, 55.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-5: 55.00% [40.00%, 70.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\n\nper-clip logits: r_A.npy; labels and anonymous signer numbers: r_truth.npy\n'

GOLDEN_AB = 'CHECKPOINT EVALUATION (numbers only: no clip, gloss or participant name)\n\nset: test signers, 40 clips, 5 signers; dtype float32; device cpu; batches of 50\ndefault = one pass; mirror V2 = (original + mirrored logits) / 2; top-1 and top-5 by softmax rank\ncheckpoint A: a.pt, SHA256 baf2539bcad4c55d719a161c042b6787b5498b12fc45165f967ceba677a92278; format: fake format\ncheckpoint B: b.pt, SHA256 8c8518c8be0b6b67668c6a736aa86919157609adb72d106ac499764cd896bce6; format: fake format\n\ncheckpoint A\ngroup     clips     default top-1   default top-5   mirror V2 top-1 mirror V2 top-5\nsigner 1      8        1/8 12.50%      1/8 12.50%        3/8 37.50%      5/8 62.50%\nsigner 2      6        1/6 16.67%      2/6 33.33%        2/6 33.33%      3/6 50.00%\nsigner 3      7        2/7 28.57%      3/7 42.86%        2/7 28.57%      4/7 57.14%\nsigner 4      9        2/9 22.22%      3/9 33.33%        5/9 55.56%      6/9 66.67%\nsigner 5     10       2/10 20.00%     5/10 50.00%       4/10 40.00%     4/10 40.00%\npooled       40       8/40 20.00%    14/40 35.00%      16/40 40.00%    22/40 55.00%\npooled default top-1: 20.00% [7.50%, 32.50%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled default top-5: 35.00% [20.00%, 50.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-1: 40.00% [25.00%, 55.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-5: 55.00% [40.00%, 70.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\n\ncheckpoint B\ngroup     clips     default top-1   default top-5   mirror V2 top-1 mirror V2 top-5\nsigner 1      8        4/8 50.00%      6/8 75.00%        1/8 12.50%      4/8 50.00%\nsigner 2      6        3/6 50.00%      3/6 50.00%        2/6 33.33%      2/6 33.33%\nsigner 3      7        3/7 42.86%      3/7 42.86%        4/7 57.14%      5/7 71.43%\nsigner 4      9        3/9 33.33%      3/9 33.33%        4/9 44.44%      6/9 66.67%\nsigner 5     10       3/10 30.00%     4/10 40.00%       5/10 50.00%     5/10 50.00%\npooled       40      16/40 40.00%    19/40 47.50%      16/40 40.00%    22/40 55.00%\npooled default top-1: 40.00% [25.00%, 55.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled default top-5: 47.50% [32.50%, 62.50%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-1: 40.00% [25.00%, 55.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\npooled mirror V2 top-5: 55.00% [40.00%, 70.00%] (95% bootstrap over clips, 2000 resamples, seed 42)\n\nPAIRED DIFFERENCES, B minus A (same clips; interval = 95% bootstrap over clips, 2000 resamples, seed 42)\nB default minus A default\n  top-1: +20.00 points [+7.50, +35.00]; discordant clips: only B right 9, only A right 1, same 30\n  top-5: +12.50 points [-5.00, +27.50]; discordant clips: only B right 8, only A right 3, same 29\nB mirror V2 minus A mirror V2\n  top-1: +0.00 points [-15.00, +15.00]; discordant clips: only B right 5, only A right 5, same 30\n  top-5: +0.00 points [-15.00, +15.00]; discordant clips: only B right 5, only A right 5, same 30\nB default minus A mirror V2 (does training with the mirror beat the test-time mirror?)\n  top-1: +0.00 points [-15.00, +15.00]; discordant clips: only B right 5, only A right 5, same 30\n  top-5: -7.50 points [-20.00, +5.00]; discordant clips: only B right 2, only A right 5, same 33\n\nper-clip logits: r_A.npy, r_B.npy; labels and anonymous signer numbers: r_truth.npy\n'


def fake_world():
    counts = [8, 6, 7, 9, 10]
    rows = []
    for s, n in enumerate(counts):
        for j in range(n):
            rows.append({"clip_id": f"{100 + s}-TEST {j}", "signer": f"S{101 + s}", "gloss": "g", "class_index": str((s * 3 + j) % 10)})
    truth = np.array([int(r["class_index"]) for r in rows])

    def logits_for(seed, boost):
        rng = np.random.default_rng(seed)
        out = rng.normal(size=(2, len(rows), 2731)).astype(np.float32)
        for m in range(2):
            for i, t in enumerate(truth):
                out[m, i, t] += boost[m] * (1 + (i % 3))
        return out
    return rows, {"A": logits_for(1, (1.2, 1.6)), "B": logits_for(2, (1.5, 1.8))}


def run_fake_main(folder, with_b):
    """ec.main with the index, the model loading and the scoring replaced by fake data; returns the text of the results file."""
    import contextlib
    import io
    rows, logits = fake_world()
    folder = Path(folder)
    for name in ("a.pt", "b.pt"):
        (folder / name).write_bytes(name.encode())
    saved = (ec.DATA, ec.read_index, ec.load_model, ec.score)
    ec.DATA = folder
    ec.read_index = lambda set_name, max_clips=None: (rows, folder)
    ec.load_model = lambda path, dtype, device: (Path(path).stem.upper(), "fake format")
    ec.score = lambda model, rows_, poses, dtype, device: logits[model]
    try:
        argv = ["--ckpt", str(folder / "a.pt"), "--out", str(folder / "res" / "r.txt")] + (["--ckpt-b", str(folder / "b.pt")] if with_b else [])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ec.main(argv)
    finally:
        ec.DATA, ec.read_index, ec.load_model, ec.score = saved
    return (folder / "res" / "r.txt").read_text(encoding="utf-8")


def hand_percentiles(sums, sizes, idx):
    """The same statistic as signer_ci, written out with plain loops."""
    values = []
    for row in idx:
        values.append(sum(sums[s] for s in row) / sum(sizes[s] for s in row))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


class SignerBootstrapTests(unittest.TestCase):
    # 3 signers with 2, 2 and 4 clips: signer 0 right on both, signer 1 on one, signer 2 on two of four
    HITS = np.array([1, 1, 0, 1, 1, 1, 0, 0], float)
    SIGNER = np.array([0, 0, 1, 1, 2, 2, 2, 2])

    def test_hand_computed_three_signers(self):
        per = ec.signer_means(self.HITS, self.SIGNER, 3)
        self.assertEqual(per.tolist(), [1.0, 0.5, 0.5], "accuracy per signer, by hand")
        mean, low, high = ec.signer_ci(self.HITS, self.SIGNER, 3)
        self.assertEqual(mean, 5 / 8, "pooled: 5 of 8 clips")
        idx = np.random.default_rng(42).integers(0, 3, (2000, 3))
        want_low, want_high = hand_percentiles([2, 1, 2], [2, 2, 4], idx)
        self.assertEqual((low, high), (want_low, want_high))
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertLess(low, high)
        self.assertEqual(ec.signer_resamples(3).shape, (2000, 3))
        self.assertTrue(((ec.signer_resamples(3) >= 0) & (ec.signer_resamples(3) < 3)).all())

    def test_all_correct_gives_a_degenerate_interval(self):
        self.assertEqual(ec.signer_ci(np.ones(8), self.SIGNER, 3), (1.0, 1.0, 1.0))
        self.assertEqual(ec.signer_ci(np.zeros(8), self.SIGNER, 3), (0.0, 0.0, 0.0))

    def test_one_signer_all_wrong_pulls_the_lower_bound_below_the_point_estimate(self):
        signer = np.repeat([0, 1, 2], 4)
        hits = np.array([1] * 4 + [1] * 4 + [0] * 4, float)
        mean, low, high = ec.signer_ci(hits, signer, 3)
        self.assertAlmostEqual(mean, 2 / 3)
        self.assertLess(low, mean)
        self.assertEqual(high, 1.0, "some resamples never draw the wrong signer")
        self.assertEqual(low, 0.0, "all three draws the wrong signer has probability 1/27 = 3.7%, above 2.5%, so the lower bound is 0")

    def test_paired_difference_uses_the_same_resample_for_a_and_b(self):
        a = np.array([1, 0, 0, 1, 0, 0, 1, 1], float)
        b = np.array([1, 1, 0, 1, 1, 1, 0, 0], float)
        mean, low, high = ec.signer_ci(b - a, self.SIGNER, 3)
        idx = np.random.default_rng(42).integers(0, 3, (2000, 3))
        sizes = np.array([2, 2, 4], float)
        sums_a, sums_b = np.bincount(self.SIGNER, weights=a), np.bincount(self.SIGNER, weights=b)
        one_draw = [(sums_b[r].sum() - sums_a[r].sum()) / sizes[r].sum() for r in idx]
        self.assertEqual((low, high), (float(np.percentile(one_draw, 2.5)), float(np.percentile(one_draw, 97.5))))

    def test_only_the_same_resample_makes_this_difference_exact(self):
        # 3 signers of 4 clips; A is right on 0, 1 and 2 clips of them, B on exactly one clip more in EVERY signer: the difference is +25 points
        # whatever signers are drawn, but only if A and B are drawn together (independent draws would give a wide interval around 25)
        signer = np.repeat([0, 1, 2], 4)
        a = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0], float)
        b = np.array([1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0], float)
        self.assertEqual(ec.signer_ci(b - a, signer, 3), (0.25, 0.25, 0.25))
        idx, other = ec.signer_resamples(3), np.random.default_rng(43).integers(0, 3, (2000, 3))
        sums_a, sums_b, sizes = np.bincount(signer, weights=a), np.bincount(signer, weights=b), np.full(3, 4.0)
        separate = [sums_b[r2].sum() / sizes[r2].sum() - sums_a[r1].sum() / sizes[r1].sum() for r1, r2 in zip(idx, other)]
        self.assertGreater(float(np.percentile(separate, 97.5) - np.percentile(separate, 2.5)), 0.2, "with separate draws the interval is wide")

    def test_b_identical_to_a_gives_zero_and_an_interval_of_zero(self):
        results = {"A": {"default": (self.HITS, self.HITS), "mirror": (self.HITS, self.HITS)}}
        results["B"] = {"default": (self.HITS.copy(), self.HITS.copy()), "mirror": (self.HITS.copy(), self.HITS.copy())}
        self.assertEqual(ec.signer_ci(results["B"]["default"][0] - results["A"]["default"][0], self.SIGNER, 3), (0.0, 0.0, 0.0))
        text = "\n".join(ec.signer_section(results, self.SIGNER, 3))
        self.assertIn("+0.00 points [+0.00, +0.00]", text)
        self.assertIn("B better in 0 of 3 signers (equal in 3)", text)
        self.assertNotIn("B better in 1 of 3", text)

    def test_the_section_reports_the_number_of_signers_and_the_warning(self):
        results = {t: {"default": (self.HITS, self.HITS), "mirror": (self.HITS, self.HITS)} for t in "AB"}
        lines = ec.signer_section(results, self.SIGNER, 3)
        text = "\n".join(lines)
        self.assertIn("With only 3 signers this interval is wide and rough: it is reported next to, never instead of, the clip-level intervals above.", text)
        for line in lines:
            if "[" in line and "%" in line or "points [" in line:
                self.assertIn("3 signers", line)
        self.assertEqual(sum("checkpoint" in l and "pooled" in l for l in lines), 8)
        self.assertIn("seed 42", text)
        self.assertEqual(ec.signer_section({"A": results["A"]}, self.SIGNER, 3), ec.signer_section({"A": results["A"]}, self.SIGNER, 3))
        self.assertNotIn("PAIRED", "\n".join(ec.signer_section({"A": results["A"]}, self.SIGNER, 3)))

    def test_same_seed_gives_identical_output(self):
        with tempfile.TemporaryDirectory() as f1, tempfile.TemporaryDirectory() as f2:
            self.assertEqual(run_fake_main(f1, True), run_fake_main(f2, True))

    def test_the_clip_level_text_is_byte_identical_to_the_one_before_the_change(self):
        with tempfile.TemporaryDirectory() as f1, tempfile.TemporaryDirectory() as f2:
            single, both = run_fake_main(f1, False), run_fake_main(f2, True)
        for text, golden in ((single, GOLDEN_A), (both, GOLDEN_AB)):
            self.assertTrue(text.startswith(golden), "everything the old code wrote is still there, unchanged, in front")
            added = text[len(golden):]
            self.assertTrue(added.startswith("\nSIGNER-LEVEL BOOTSTRAP"), "the only addition is the new section at the end")
            self.assertEqual(added.count("SIGNER-LEVEL BOOTSTRAP"), 1)
        self.assertIn("SIGNER-LEVEL PAIRED DIFFERENCES", both[len(GOLDEN_AB):])
        self.assertNotIn("PAIRED", single[len(GOLDEN_A):])
        self.assertIn("5 signers", both[len(GOLDEN_AB):])
        self.assertNotIn("TEST", both, "no clip id in the output")

    def test_the_clip_level_generator_is_not_used_or_disturbed(self):
        values = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], float)
        before = ec.boot_ci(values)
        ec.signer_ci(self.HITS, self.SIGNER, 3)
        self.assertEqual(tuple(map(float, ec.boot_ci(values))), tuple(map(float, before)))
        self.assertIsNot(ec.signer_resamples(3), ec.signer_resamples(3), "a fresh generator each time: no shared state")


if __name__ == "__main__":
    unittest.main(verbosity=2)
