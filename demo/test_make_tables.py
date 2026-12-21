"""Tests of make_tables.py. The parsers are run on the REAL result files (read-only copies in a temporary folder; a test is skipped, with the reason, when the
file is absent) and on text produced by calling the REAL writers of eval_checkpoint.py and calibrate_checkpoint.py (their main() with the index, the model
and the scoring replaced by synthetic data: no model is loaded, no GPU, no video). No text imitating a format is typed here.
    .venv_train\\Scripts\\python.exe demo\\test_make_tables.py
"""
import contextlib
import hashlib
import io
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import calibrate_checkpoint as cc
import eval_checkpoint as ec
import make_tables as mt
import test_eval_checkpoint as tec

ROOT = Path(__file__).resolve().parent.parent
REAL = {"eval": ROOT / "data" / "eval_checkpoint" / "reproduce_released_float64.txt", "parity": ROOT / "demo" / "results_onnx_parity.txt",
        "browser": ROOT / "web" / "test" / "results_browser_accuracy_pooled.txt", "browser_small": ROOT / "web" / "test" / "results_browser_accuracy.txt",
        "baseline": ROOT / "demo" / "results_test_signers_baseline.txt"}
RELEASED_KIND = "plain state dict, 172 tensors, stored as torch.float32; the released weights (SHA256 as in demo/README.md)"      # the phrase eval_checkpoint tests for


def need(name):
    if not REAL[name].is_file():
        raise unittest.SkipTest(f"the real file {REAL[name].name} is not present on this machine")
    return REAL[name]


def tree(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def real_main(folder, with_b, kind_a="fake format"):
    """eval_checkpoint.main on the fake world of test_eval_checkpoint (its real writer); returns the results text."""
    rows, logits = tec.fake_world()
    folder = Path(folder)
    for name in ("a.pt", "b.pt"):
        (folder / name).write_bytes(name.encode())
    saved = (ec.DATA, ec.read_index, ec.load_model, ec.score)
    ec.DATA = folder
    ec.read_index = lambda set_name, max_clips=None: (rows, folder)
    ec.load_model = lambda path, dtype, device: (Path(path).stem.upper(), kind_a if Path(path).stem == "a" else "fake format")
    ec.score = lambda model, rows_, poses, dtype, device: logits[model]
    try:
        argv = ["--ckpt", str(folder / "a.pt"), "--out", str(folder / "res" / "r.txt")] + (["--ckpt-b", str(folder / "b.pt")] if with_b else [])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ec.main(argv)
    finally:
        ec.DATA, ec.read_index, ec.load_model, ec.score = saved
    return (folder / "res" / "r.txt").read_text(encoding="utf-8")


def real_calibration_report(folder, prefix_name="cal", n=120, classes=30):
    """calibrate_checkpoint.main (its real fit, report and writer) on synthetic scores; returns the report path."""
    folder = Path(folder)
    rng = np.random.default_rng(5)
    y = rng.integers(0, classes, n)
    plain = rng.normal(size=(n, classes)) * 2
    plain[np.arange(n), y] += 3
    mirrored = plain + rng.normal(size=(n, classes)) * 0.5
    coverage = rng.random(n)
    (folder / "x.pt").write_bytes(b"x")
    saved = (cc.DATA, cc.read_validation, ec.load_model, cc.score_clips)
    cc.DATA = folder
    cc.read_validation = lambda max_clips=None: ([f"s{i}" for i in range(n)], y, 4)
    ec.load_model = lambda path, dtype, device: (None, "fake format")
    cc.score_clips = lambda model, stems, dtype, device: (plain, mirrored, coverage)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = cc.main(["--ckpt", str(folder / "x.pt"), "--out-prefix", str(folder / prefix_name)])
    finally:
        cc.DATA, cc.read_validation, ec.load_model, cc.score_clips = saved
    assert code == 0
    values, stats = cc.fit_mode(plain, y, coverage)
    return folder / f"{prefix_name}_report.txt", values, stats


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.eval_dir = self.root / "data" / "eval_checkpoint"
        self.eval_dir.mkdir(parents=True)
        self.out = self.root / "data" / "paper_tables" / "tables.md"
        self.saved = mt.DATA
        mt.DATA = self.root / "data"

    def tearDown(self):
        mt.DATA = self.saved
        self.temp.cleanup()

    def args(self, **given):
        base = {"eval_dir": self.eval_dir, "out": self.out, "calibration_report": None, "parity": self.root / "no_parity.txt",
                "browser": self.root / "no_browser.txt"}
        base.update(given)
        return type("Args", (), base)()

    def tables(self, **given):
        return mt.build(self.args(**given))


class RealFileTests(Base):
    def test_the_real_eval_file_gives_905_of_1500_as_60_33(self):
        shutil.copy(need("eval"), self.eval_dir / "reproduce_released_float64.txt")
        parsed = mt.parse_eval((self.eval_dir / "reproduce_released_float64.txt").read_text(encoding="utf-8"))
        entry = parsed["checkpoints"]["A"]
        self.assertEqual((parsed["clips"], parsed["signers"], parsed["dtype"], entry["released"]), (1500, 5, "float64", True))
        pooled = entry["pooled"]["default1"]
        self.assertEqual((pooled["hits"], pooled["n"], pooled["pct"]), (905, 1500, "60.33"))
        self.assertEqual(mt.percent(905, 1500), "60.33%")
        self.assertEqual((entry["pooled"]["default5"]["hits"], entry["pooled"]["mirror1"]["hits"], entry["pooled"]["mirror5"]["hits"]), (1231, 958, 1287))
        self.assertEqual(entry["intervals"][("default", "top-1")], ("60.33", "57.93", "62.67"))
        self.assertEqual(len(entry["rows"]), 5)
        self.assertEqual(entry["rows"][0]["default1"]["hits"], 177)
        text, status = self.tables()
        self.assertIn("| released weights (float64) | 1500 | 60.33% [57.93%, 62.67%] | 82.07% [80.07%, 84.00%] | 63.87% [61.33%, 66.20%] | "
                      "85.80% [84.07%, 87.60%] |", text)
        self.assertEqual(status["T1"], "partial", "only the released weights exist so far")
        self.assertIn("| S1 | 59.00% (177/300) |", text)
        self.assertIn("| pooled | 60.33% (905/1500) | 63.87% (958/1500) |", text)
        self.assertIn(f"Source: reproduce_released_float64.txt ({mt.sha8(REAL['eval'])}).", text)
        self.assertEqual(status["T2"], "missing")

    def test_the_real_parity_and_browser_files(self):
        parity, browser = need("parity"), need("browser")
        text, status = self.tables(parity=parity, browser=browser)
        self.assertEqual(status["T5"], "complete")
        self.assertIn("| recognizer v1 (released weights) | (a) 20 golden, default | 0.000111 | top-1 20/20, top-5 20/20 | PASS |", text)
        self.assertIn("| (b) 163 demo clips, default" if False else "(b) 163 demo clips, default | 0.000136 | top-1 163/163, top-5 163/163 | PASS |", text)
        self.assertIn("| default | 995 | 60.60% (603/995) | 60.70% (604/995) | 0.10 [-1.51, 1.81] | 86.23% | 88.54% |", text)
        self.assertIn("| mirror | 995 | 64.52% (642/995) | 63.72% (634/995) | -0.80 [-2.41, 0.80] | 86.63% | 89.55% |", text)
        self.assertIn(f"results_onnx_parity.txt ({mt.sha8(parity)}), results_browser_accuracy_pooled.txt ({mt.sha8(browser)})", text)
        small = mt.parse_browser(need("browser_small").read_text(encoding="utf-8"))
        self.assertEqual(small["default"]["python"], ("61.20", "183", "299"))

    def test_no_signer_id_of_the_real_baseline_file_reaches_the_output(self):
        ids = set(re.findall(r"^(P\d+)\s+\d+", need("baseline").read_text(encoding="utf-8"), re.M))
        self.assertTrue(ids)
        shutil.copy(need("eval"), self.eval_dir / "reproduce_released_float64.txt")
        text, _ = self.tables(parity=need("parity"), browser=need("browser"))
        for signer in ids:
            self.assertNotRegex(text, rf"\b{signer}\b")
        self.assertNotIn("TEST", text)


class WriterTests(Base):
    def test_text_of_the_real_eval_writer_with_two_checkpoints(self):
        both = real_main(self.root, True)
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(both, encoding="utf-8")
        parsed = mt.parse_eval(both)
        self.assertEqual((parsed["clips"], parsed["signers"]), (40, 5))
        self.assertEqual(set(parsed["checkpoints"]), {"A", "B"})
        self.assertEqual(len(parsed["paired"]), 6)
        self.assertEqual(len(parsed["signer_level"]["paired"]), 6)
        self.assertEqual(len(parsed["signer_level"]["single"]), 8)
        # every number of the parse equals the one in the file text
        pair = parsed["paired"][("B default minus A default", "top-1")]
        self.assertIn(f"top-1: {pair['diff']} points [{pair['low']}, {pair['high']}]; discordant clips: only B right {pair['b_only']}", both)
        text, status = self.tables()
        self.assertEqual(status["T2"], "complete")
        self.assertEqual(status["T1"], "partial")
        sig = parsed["signer_level"]["paired"][("B default minus A default", "top-1")]
        self.assertIn(f"{sig['diff']} [{sig['low']}, {sig['high']}] ({sig['signers']} signers) | {sig['better']} of {sig['of']} signers |", text)
        self.assertIn("| baseline (ours) (float32) | 40 |", text)
        self.assertIn("| mirror-trained (ours) (float32) | 40 |", text)
        self.assertIn("never instead of, the clip-level interval", text)
        self.assertNotIn("TEST", text, "no clip id of the fake data")

    def test_the_old_format_without_the_signer_section_gives_a_partial_t2(self):
        both = real_main(self.root, True)
        old = both.partition("\nSIGNER-LEVEL BOOTSTRAP")[0]
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(old, encoding="utf-8")
        text, status = self.tables()
        self.assertEqual(status["T2"], "partial")
        self.assertIn("not available yet | not available yet |", text)

    def test_the_released_label_must_match_the_checkpoint(self):
        text_a = real_main(self.root, False, kind_a=RELEASED_KIND)
        (self.eval_dir / "released_float32.txt").write_text(text_a, encoding="utf-8")
        both = real_main(self.root, True)
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(both, encoding="utf-8")
        text, status = self.tables()
        self.assertEqual(status["T1"], "complete")
        self.assertEqual(status["T3"], "complete")
        self.assertIn("| released weights (float32) | 40 |", text)
        (self.eval_dir / "released_float32.txt").write_text(both, encoding="utf-8")                # not the released weights: refused, not mislabelled
        text, status = self.tables()
        self.assertEqual(status["T1"], "partial")
        self.assertIn("not the released weights", text)

    def test_text_of_the_real_calibration_writer(self):
        report, values, stats = real_calibration_report(self.eval_dir)
        parsed = mt.parse_calibration(report.read_text(encoding="utf-8"))
        self.assertEqual(parsed["checkpoint"], "x.pt")
        self.assertEqual(set(parsed["modes"]), {"default mode", "mirror V2"})
        mode = parsed["modes"]["default mode"]
        self.assertEqual(float(mode["temperature"][0]), values["temperature"], "the repr of the writer round-trips exactly")
        self.assertEqual(float(mode["conf_threshold"][0]), values["conf_threshold"])
        self.assertEqual(float(mode["min_coverage"][0]), values["min_coverage"])
        self.assertEqual((mode["ece"][1], mode["ece"][2]), (f"{stats['ece_before']:.4f}", f"{stats['ece_after']:.4f}"))
        self.assertEqual(mode["clips"][:2], ("120", str(stats["top1"])))
        text, status = self.tables()                                                              # found by itself in the eval folder
        self.assertEqual(status["T4"], "complete")
        self.assertIn(f"| cal (x.pt) | default mode | 120 | {stats['top1']} | {values['temperature']!r} | {stats['ece_before']:.4f} -> {stats['ece_after']:.4f} |", text)
        self.assertIn(f"{100 - float(mode['kept'][0]):.1f}%", text)
        self.assertIn(f"cal_report.txt ({mt.sha8(report)})", text)
        self.assertEqual(self.tables(calibration_report=[report])[1]["T4"], "complete")

    def test_two_reports_with_the_same_checkpoint_file_name_are_told_apart_in_t4(self):
        # found in the rehearsal: both variants' checkpoints are called best.pt, so the rows were identical in the label column
        first, _, _ = real_calibration_report(self.eval_dir)
        second = self.eval_dir / "other_report.txt"
        second.write_text(first.read_text(encoding="utf-8"), encoding="utf-8")
        text, status = self.tables(calibration_report=[first, second])
        self.assertEqual(status["T4"], "complete")
        self.assertIn("| cal (x.pt) | default mode |", text)
        self.assertIn("| other (x.pt) | default mode |", text)

    def test_a_parity_file_of_the_candidate_exporter_is_not_a_hand_typed_fixture_here(self):
        # export_onnx_candidate.main builds its text inline (it needs onnx and a model), so no real writer output exists to parse; a wrong file is refused
        (self.eval_dir / "stgcn_v2_baseline_parity.txt").write_text("something else\n", encoding="utf-8")
        text, status = self.tables(parity=self.root / "none.txt", browser=self.root / "none2.txt")
        self.assertEqual(status["T5"], "missing")
        self.assertIn("not a parity file of export_onnx_candidate.py", text)


class BrowserFilesTests(Base):
    def make_files(self):
        folder = self.root / "web" / "test"
        folder.mkdir(parents=True)
        real = need("browser").read_bytes()
        names = ["results_browser_accuracy_pooled.txt", "results_browser_accuracy_pooled_stgcn_v2_baseline_custom_calibration.txt",
                 "results_browser_accuracy_pooled_stgcn_v2_mirror_custom_calibration.txt"]
        for name in names:
            (folder / name).write_bytes(real)
        return [folder / n for n in names]

    def test_t5_has_one_labelled_block_with_its_own_source_line_per_file(self):
        files = self.make_files()
        text, status = self.tables(parity=need("parity"), browser=files)
        self.assertEqual(status["T5"], "complete")
        for label in ("*v1 (tracked default file)*", "*tag: stgcn_v2_baseline_custom_calibration*", "*tag: stgcn_v2_mirror_custom_calibration*"):
            self.assertIn(label, text)
        self.assertLess(text.index("v1 (tracked default file)"), text.index("tag: stgcn_v2_baseline"))
        self.assertLess(text.index("tag: stgcn_v2_baseline"), text.index("tag: stgcn_v2_mirror"))
        for path in files:
            self.assertIn(f"Source: {path.name} ({mt.sha8(path)}).", text)
        self.assertEqual(text.count("| default | 995 | 60.60% (603/995) | 60.70% (604/995) |"), 3)

    def test_without_a_browser_argument_every_pooled_file_that_exists_is_listed(self):
        self.make_files()
        (self.root / "web" / "test" / "results_browser_accuracy_pooled_notes.md").write_text("not a result", encoding="utf-8")
        (self.root / "web" / "test" / "results_browser_accuracy.txt").write_text("the non-pooled file is not part of this", encoding="utf-8")
        saved = mt.ROOT
        mt.ROOT = self.root
        try:
            self.assertEqual([p.name for p in mt.browser_files(None)], ["results_browser_accuracy_pooled.txt",
                             "results_browser_accuracy_pooled_stgcn_v2_baseline_custom_calibration.txt",
                             "results_browser_accuracy_pooled_stgcn_v2_mirror_custom_calibration.txt"])
            text, status = self.tables(parity=need("parity"), browser=None)
        finally:
            mt.ROOT = saved
        self.assertEqual(status["T5"], "complete")
        self.assertEqual(text.count("| default | 995 |"), 3)

    def test_an_unusable_file_among_good_ones_is_named_and_makes_t5_incomplete(self):
        files = self.make_files()
        files[2].write_text("garbage\n", encoding="utf-8")
        text, status = self.tables(parity=need("parity"), browser=files)
        self.assertEqual(status["T5"], "partial")
        self.assertIn("results_browser_accuracy_pooled_stgcn_v2_mirror_custom_calibration.txt: could not be used", text)
        self.assertEqual(text.count("| default | 995 |"), 2)

    def test_a_missing_file_says_not_available_yet_and_the_rest_goes_on(self):
        files = self.make_files()
        files[1].unlink()
        text, status = self.tables(parity=need("parity"), browser=files)
        self.assertEqual(status["T5"], "partial")
        self.assertIn("*tag: stgcn_v2_baseline_custom_calibration*\n\nnot available yet.", text)
        self.assertEqual(text.count("| default | 995 |"), 2)


class BehaviourTests(Base):
    def test_everything_missing_says_not_available_yet_and_lists_the_tables(self):
        text, status = self.tables()
        self.assertEqual(set(status.values()), {"missing"})
        self.assertEqual(text.count("not available yet"), 6 + 1, "five tables, T5 twice, and the last line")
        self.assertTrue(text.rstrip().endswith("Tables complete: none; incomplete: none; not available yet: T1, T2, T3, T4, T5."))

    def test_an_unreadable_file_does_not_stop_the_other_tables(self):
        (self.eval_dir / "released_float32.txt").write_text("garbage\n", encoding="utf-8")
        (self.eval_dir / "baseline_vs_mirror.txt").write_bytes(b"\xff\xfe\x00")
        text, status = self.tables()
        self.assertEqual(status["T1"], "missing")
        self.assertIn("not a results file of eval_checkpoint.py", text)
        self.assertEqual(len(status), 5)

    def test_output_outside_data_is_refused_and_nothing_is_written(self):
        outside = self.root / "elsewhere" / "tables.md"
        before = tree(self.root)
        with self.assertRaises(SystemExit) as cm:
            mt.main(["--eval-dir", str(self.eval_dir), "--out", str(outside)])
        self.assertIn("under data", str(cm.exception))
        self.assertEqual(tree(self.root), before)
        self.assertFalse(outside.parent.exists())

    def test_only_the_out_file_is_written_and_sources_are_untouched(self):
        both = real_main(self.root, True)
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(both, encoding="utf-8")
        real_calibration_report(self.eval_dir)
        before = tree(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            mt.main(["--eval-dir", str(self.eval_dir), "--out", str(self.out), "--parity", str(self.root / "none.txt"), "--browser", str(self.root / "none.txt")])
        after = tree(self.root)
        self.assertEqual({k: v for k, v in after.items() if k not in before}.keys(), {str(self.out.relative_to(self.root))})
        self.assertEqual({k: v for k, v in before.items()}, {k: after[k] for k in before}, "no existing file changed")
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["tables.md"], "no temporary file is left")

    def test_the_same_input_gives_the_same_bytes(self):
        both = real_main(self.root, True)
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(both, encoding="utf-8")
        self.assertEqual(self.tables()[0], self.tables()[0])

    def test_a_count_that_disagrees_with_its_percentage_is_refused(self):
        both = real_main(self.root, True)
        broken = re.sub(r"(pooled +40 +)(\d+)/40", lambda m: m.group(1) + "39/40", both, count=1)
        self.assertNotEqual(broken, both)
        (self.eval_dir / "baseline_vs_mirror.txt").write_text(broken, encoding="utf-8")
        with self.assertRaises(mt.Unreadable):
            mt.table_t1(mt.Loader(), self.eval_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
