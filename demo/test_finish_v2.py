"""Tests of finish_v2.py with FAKES only: a temporary project tree, fake child commands (small python -c scripts), no GPU, no node, no Chrome, no model, no real data.
The text the fake children write comes from the real writers (calibrate_checkpoint.main on synthetic scores, the real tracked browser result file copied
read-only, make_tables.py itself); only the parity file of export_onnx_candidate.py is typed here, because that writer needs onnx and a model.
    .venv_train\\Scripts\\python.exe demo\\test_finish_v2.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibrate_checkpoint as cc
import finish_v2 as fv
import test_make_tables as tmt

DEMO = Path(__file__).resolve().parent
REAL_BROWSER = tmt.REAL["browser"]
PARITY = ("ONNX CANDIDATE PARITY (aggregate numbers only)\nonnx: fake.onnx\n"
          "max abs logit difference 2.500e-05 (tolerance 0.001); top-1 agreement 20/20\nPASS\n")
TEMPLATES = {}


def setUpModule():
    if not REAL_BROWSER.is_file():
        raise unittest.SkipTest(f"the real file {REAL_BROWSER.name} is not present: the fake browser child copies it")
    TEMPLATES["folder"] = tempfile.TemporaryDirectory()
    folder = Path(TEMPLATES["folder"].name)
    tmt.real_calibration_report(folder, "cal")                    # cal.json, cal_mirror.json, cal_report.txt from the real calibrate_checkpoint.main
    TEMPLATES["browser"] = REAL_BROWSER


def tearDownModule():
    if "folder" in TEMPLATES:
        TEMPLATES["folder"].cleanup()


class FakeFinish(fv.Finish):
    """The real class with its five commands replaced by fake children that write what the real scripts would, and a fake node."""
    fail = None                           # a label whose child exits with 3
    protected_prefix = False

    def node(self):
        return "fake-node"

    def marker(self):
        return self.root / "markers.txt"

    def child(self, label, copies=(), also=""):
        code = ("import json, os, shutil, sys\n"
                f"label = {label!r}\n"
                "open(os.path.join(" + repr(str(self.root)) + ", 'markers.txt'), 'a').write(label + '\\n')\n"
                "seen = {k: os.environ.get(k) for k in ('EDUSIGN_ONNX', 'EDUSIGN_CALIBRATION', 'EDUSIGN_CALIBRATION_MIRROR')}\n"
                "open(os.path.join(" + repr(str(self.root)) + ", 'env_' + label + '.json'), 'w').write(json.dumps(seen))\n"
                f"if {self.fail!r} == label:\n    print('fake failure output'); sys.exit(3)\n"
                f"for src, dst in {[(str(a), str(b)) for a, b in copies]!r}:\n    shutil.copy(src, dst)\n" + also)
        return [sys.executable, "-c", code]

    def command_calibrate(self, variant):
        folder = Path(TEMPLATES["folder"].name)
        prefix = self.prefix(variant)
        return self.child(f"calibrate_{variant}", [(folder / "cal.json", prefix.parent / f"{prefix.name}.json"),
                                                    (folder / "cal_mirror.json", prefix.parent / f"{prefix.name}_mirror.json"),
                                                    (folder / "cal_report.txt", prefix.parent / f"{prefix.name}_report.txt")])

    def command_check_v1(self):
        return self.child("check_v1")

    def command_browser(self, variant):
        return self.child(f"browser_{variant}", [(TEMPLATES["browser"], self.browser_result(variant))])

    def command_tables(self):
        code = ("import sys\nfrom pathlib import Path\n"
                f"sys.path.insert(0, {str(DEMO)!r})\nimport make_tables as m\nm.DATA = Path({str(self.data)!r})\n"
                f"open({str(self.root / 'markers.txt')!r}, 'a').write('tables\\n')\nm.main(sys.argv[1:])\n")
        real = super().command_tables()
        return [sys.executable, "-c", code, *real[real.index("--eval-dir"):]]


def make_world(root, extra_browser=True):
    root = Path(root)
    for d in ("demo", "web/test", "data/val_calib", "data/web_check/browser_extra", "data/eval_checkpoint", "weights/train/baseline_seed0",
              "weights/train/mirror_seed0"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "web/test/accuracy_browser_vs_python_pooled.mjs").write_text("// fake harness\n", encoding="utf-8")
    (root / "web/test/results_browser_accuracy_pooled.txt").write_bytes(REAL_BROWSER.read_bytes() if REAL_BROWSER.is_file() else b"tracked")
    if extra_browser:
        (root / "data/web_check/browser_extra/clip_0.json").write_text("{}", encoding="utf-8")
    for v in fv.VARIANTS:
        (root / f"weights/train/{v}_seed0/best.pt").write_bytes(f"best {v}".encode())
        (root / f"weights/stgcn_v2_{v}.onnx").write_bytes(f"onnx {v}".encode())
        (root / f"data/eval_checkpoint/stgcn_v2_{v}_parity.txt").write_text(PARITY, encoding="utf-8")
    (root / "weights/ASL_citizen_stgcn_weights.pt").write_bytes(b"released")
    (root / "demo/calibration.json").write_text("{}", encoding="utf-8")


def tree(root):
    import hashlib
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob("*")) if p.is_file()}


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_world(self.root)
        self.output = io.StringIO()

    def tearDown(self):
        self.temp.cleanup()

    def finish(self, *argv, cls=FakeFinish):
        args, steps = fv.parse(list(argv))
        return cls(args, self.root), steps

    def run_finish(self, *argv, cls=FakeFinish):
        finish, steps = self.finish(*argv, cls=cls)
        with contextlib.redirect_stdout(self.output):
            finish.run(steps)
        return finish

    def markers(self):
        path = self.root / "markers.txt"
        return path.read_text(encoding="utf-8").split() if path.is_file() else []

    def log(self):
        path = self.root / "weights/train/finish_log.txt"
        return path.read_text(encoding="utf-8") if path.is_file() else ""


class DryRunTests(Base):
    def test_dry_run_prints_the_plan_and_runs_and_writes_nothing(self):
        before = tree(self.root)
        finish = self.run_finish("--dry-run", "--check-v1")
        text = self.output.getvalue()
        self.assertEqual(tree(self.root), before)
        self.assertEqual(self.markers(), [])
        for needle in ("step 1 baseline: absent -> run", "step 1 mirror: absent -> run", "step 2 baseline: absent -> run", "EDUSIGN_ONNX=stgcn_v2_baseline.onnx",
                       "EDUSIGN_CALIBRATION=calibration_v2_mirror.json", "EDUSIGN_CALIBRATION_MIRROR=calibration_v2_mirror_mirror.json",
                       "results_browser_accuracy_pooled_stgcn_v2_baseline_custom_calibration.txt", "step 3: run", "step 4: write", "check v1",
                       "preflight: all checks pass", "dry run: nothing was run or written"):
            self.assertIn(needle, text)
        self.assertFalse((self.root / "weights/train/finish_log.txt").exists())

    def test_dry_run_reports_what_would_stop_but_still_exits_normally(self):
        (self.root / "weights/train/mirror_seed0/best.pt").unlink()
        self.run_finish("--dry-run")
        self.assertIn("PREFLIGHT WOULD STOP", self.output.getvalue())
        self.assertIn("mirror: best.pt not found", self.output.getvalue())


class PreflightTests(Base):
    def test_every_problem_is_listed_together_and_nothing_runs(self):
        (self.root / "weights/train/baseline_seed0/best.pt").unlink()
        (self.root / "weights/stgcn_v2_mirror.onnx").unlink()
        (self.root / "data/eval_checkpoint/stgcn_v2_baseline_parity.txt").write_text(PARITY.replace("\nPASS\n", "\nFAIL\n"), encoding="utf-8")
        (self.root / "data/val_calib").rmdir()
        (self.root / "data/web_check/browser_extra/clip_0.json").unlink()
        (self.root / "web/test/accuracy_browser_vs_python_pooled.mjs").unlink()
        class NoNode(FakeFinish):
            def node(self):
                return None
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish(cls=NoNode)
        message = str(cm.exception)
        for needle in ("baseline: best.pt not found", "mirror: stgcn_v2_mirror.onnx not found", "does not say PASS", "val_calib does not exist",
                       "node is not installed", "harness", "browser_extra is missing or empty"):
            self.assertIn(needle, message)
        self.assertEqual(self.markers(), [])

    def test_existing_but_invalid_outputs_are_never_overwritten(self):
        (self.root / "demo/calibration_v2_baseline.json").write_text("{}", encoding="utf-8")            # one of three files: half written
        before = tree(self.root)
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish()
        self.assertIn("not overwriting", str(cm.exception))
        self.assertEqual({k: v for k, v in tree(self.root).items() if not k.endswith("finish_log.txt")}, before)
        self.assertEqual(self.markers(), [])

    def test_the_protected_calibration_names_are_never_outputs(self):
        self.assertEqual(fv.PROTECTED, cc.PROTECTED)
        finish, _ = self.finish()
        for v in fv.VARIANTS:
            self.assertFalse({p.name for p in finish.cal_files(v)} & fv.PROTECTED)

        class Clash(FakeFinish):
            def prefix(self, variant):
                return self.demo / "calibration"
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish(cls=Clash)
        self.assertIn("protected calibration name", str(cm.exception))
        self.assertEqual(self.markers(), [])


class RunTests(Base):
    def test_full_run_makes_everything_and_the_children_see_the_right_environment(self):
        with mock.patch.dict(os.environ, {"EDUSIGN_ONNX": "stale", "EDUSIGN_CALIBRATION": "stale"}):
            finish = self.run_finish()
            self.assertEqual(os.environ["EDUSIGN_ONNX"], "stale", "this process's environment is not touched")
        self.assertEqual(self.markers(), ["calibrate_baseline", "calibrate_mirror", "browser_baseline", "browser_mirror", "tables"])
        for v in fv.VARIANTS:
            self.assertTrue(finish.calibration_valid(v) and finish.browser_valid(v))
            seen = json.loads((self.root / f"env_browser_{v}.json").read_text())
            self.assertEqual(seen, {"EDUSIGN_ONNX": str(finish.onnx(v)), "EDUSIGN_CALIBRATION": str(finish.cal_files(v)[0]),
                                    "EDUSIGN_CALIBRATION_MIRROR": str(finish.cal_files(v)[1])})
            self.assertEqual(json.loads((self.root / f"env_calibrate_{v}.json").read_text()), {k: None for k in fv.ENV_VARS},
                             "no stale value reaches a child that should not have it")
        self.assertNotIn("EDUSIGN_CALIBRATION_MIRROR", os.environ)
        self.assertEqual(json.loads((self.root / "env_tables.json").read_text()) if (self.root / "env_tables.json").exists() else {}, {})
        self.assertTrue(finish.tables_valid())
        self.assertTrue(finish.summary_valid())
        self.assertIn("make_tables: Tables complete:", self.log())
        self.assertIn("Tables complete:", self.output.getvalue())

    def test_the_summary_has_aggregate_numbers_and_hashes_only(self):
        finish = self.run_finish()
        text = finish.summary_path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("FINISH V2 SUMMARY (aggregate numbers only"))
        self.assertTrue(text.rstrip().endswith("END OF SUMMARY"))
        self.assertIn("complete: yes", text)
        self.assertIn("baseline, default mode: 120 clips", text)
        self.assertIn("baseline, default: Python 60.60% (603/995), browser 60.70% (604/995)", text)
        self.assertIn("max abs logit difference 2.500e-05", text)
        self.assertIn("nothing was selected on the test set", text)
        for v in fv.VARIANTS:
            self.assertIn(f"demo\\calibration_v2_{v}_report.txt  {fv.sha8(finish.cal_files(v)[2])}", text)
        for line in text.splitlines():
            if "  " in line and line[-8:].isalnum() and "\\" in line:
                self.assertRegex(line, r"^[\w\\.\-]+  [0-9a-f]{8}$")
        for forbidden in ("clip_0", ".npy", "vocab", "gloss_list"):
            self.assertNotIn(forbidden, text)

    def test_a_second_run_skips_everything(self):
        self.run_finish()
        first = self.markers()
        summary = (self.root / "data/eval_checkpoint/finish_summary.txt").read_bytes()
        self.run_finish()
        self.assertEqual(self.markers(), first, "no child ran the second time")
        self.assertEqual((self.root / "data/eval_checkpoint/finish_summary.txt").read_bytes(), summary)
        for needle in ("baseline: calibration skipped", "mirror: browser accuracy skipped", "tables skipped", "summary skipped"):
            self.assertIn(needle, self.log())

    def test_resume_runs_only_what_is_missing(self):
        finish = self.run_finish()
        finish.browser_result("mirror").unlink()
        finish.summary_path.unlink()
        before = len(self.markers())
        self.run_finish()
        self.assertEqual(self.markers()[before:], ["browser_mirror"], "only the missing browser result is made again; tables and calibration are skipped")
        self.assertTrue(finish.summary_valid())

    def test_an_incomplete_summary_is_replaced_and_a_stale_tables_file_is_regenerated(self):
        finish = self.run_finish()
        finish.summary_path.write_text("PIPELINE ... half\n", encoding="utf-8")
        finish.tables_path.write_text("old tables\n", encoding="utf-8")
        before = len(self.markers())
        self.run_finish("--steps", "3,4")
        self.assertEqual(self.markers()[before:], ["tables"])
        self.assertTrue(finish.summary_valid() and finish.tables_valid())

    def test_a_failing_step_stops_everything_after_it(self):
        class Failing(FakeFinish):
            fail = "calibrate_mirror"
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish(cls=Failing)
        self.assertIn("exit code 3", str(cm.exception))
        self.assertEqual(self.markers(), ["calibrate_baseline", "calibrate_mirror"], "no browser run, no tables, no summary")
        self.assertIn("FAILED (exit code 3)", self.log())
        self.assertIn("| fake failure output", self.log())
        self.assertFalse((self.root / "data/eval_checkpoint/finish_summary.txt").exists())
        with self.assertRaises(SystemExit) as exit_info:                              # main() turns it into a nonzero exit
            args = ["--out-dir", str(self.root / "weights/train2")]
            with mock.patch.object(fv, "Finish", Failing), contextlib.redirect_stdout(self.output):
                fv.main(args + ["--steps", "1"], root=self.root)
        self.assertNotEqual(exit_info.exception.code, 0)

    def test_the_harness_that_skips_itself_is_caught(self):
        class Silent(FakeFinish):
            def command_browser(self, variant):
                return self.child(f"browser_{variant}")                              # exits 0 and writes no results file, as a skipped node test does
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish("--steps", "1,2", cls=Silent)
        self.assertIn("wrote no valid", str(cm.exception))

    def test_the_tracked_result_file_may_not_change(self):
        class Tamper(FakeFinish):
            def command_browser(self, variant):
                tracked = self.tracked_browser
                return self.child(f"browser_{variant}", [(TEMPLATES["browser"], self.browser_result(variant))],
                                  also=f"open({str(tracked)!r}, 'a').write('x')\n")
        with self.assertRaises(fv.Stop) as cm:
            self.run_finish("--steps", "1,2", cls=Tamper)
        self.assertIn("must not", str(cm.exception))

    def test_skip_browser_and_steps_choose_what_runs(self):
        finish = self.run_finish("--skip-browser")
        self.assertEqual(self.markers(), ["calibrate_baseline", "calibrate_mirror", "tables"])
        text = finish.summary_path.read_text(encoding="utf-8")
        self.assertIn("baseline: not run (--skip-browser)", text)
        self.assertIn("complete: no (", text)

    def test_check_v1_is_off_by_default_and_runs_once_when_asked(self):
        self.run_finish("--steps", "1")
        self.assertNotIn("check_v1", self.markers())
        self.run_finish("--steps", "1", "--check-v1")
        self.run_finish("--steps", "1", "--check-v1")
        self.assertEqual(self.markers().count("check_v1"), 1, "a match is remembered")

    def test_make_tables_gets_the_tracked_and_the_v2_browser_files_and_tables_follow_new_results(self):
        finish = self.run_finish("--skip-browser")
        command = finish.command_tables()
        self.assertEqual([command[i + 1] for i, a in enumerate(command) if a == "--browser"], [str(finish.tracked_browser)], "only files that exist are passed")
        text = finish.tables_path.read_text(encoding="utf-8")
        self.assertIn("*v1 (tracked default file)*", text)
        self.assertNotIn("stgcn_v2_baseline_custom_calibration", text)
        before = len(self.markers())
        self.run_finish("--steps", "2,3")                                              # the v2 results appear: tables.md is stale and is made again
        self.assertEqual(self.markers()[before:], ["browser_baseline", "browser_mirror", "tables"])
        text = finish.tables_path.read_text(encoding="utf-8")
        command = finish.command_tables()
        self.assertEqual([Path(command[i + 1]).name for i, a in enumerate(command) if a == "--browser"],
                         ["results_browser_accuracy_pooled.txt", "results_browser_accuracy_pooled_stgcn_v2_baseline_custom_calibration.txt",
                          "results_browser_accuracy_pooled_stgcn_v2_mirror_custom_calibration.txt"])
        for label in ("v1 (tracked default file)", "tag: stgcn_v2_baseline_custom_calibration", "tag: stgcn_v2_mirror_custom_calibration"):
            self.assertIn(label, text)
        for v in fv.VARIANTS:
            self.assertIn(f"{finish.browser_result(v).name} ({fv.sha8(finish.browser_result(v))})", text)
        self.assertTrue(finish.tables_valid())

    def test_the_real_command_lines(self):
        finish, _ = self.finish("--seed", "0")
        real = fv.Finish(finish.args, self.root)
        calibrate = real.command_calibrate("baseline")
        self.assertEqual(calibrate[1:3], ["-I", "-B"])
        self.assertEqual(calibrate[3:], [str(real.demo / "calibrate_checkpoint.py"), "--ckpt",
                                         str(real.best("baseline")), "--dtype", "float32", "--device", "cpu", "--out-prefix", str(real.prefix("baseline"))])
        self.assertEqual(real.command_browser("mirror"), [real.node() or "node", "--test", "test/accuracy_browser_vs_python_pooled.mjs"])
        self.assertEqual(real.env_browser("mirror")["EDUSIGN_ONNX"], str(self.root / "weights" / "stgcn_v2_mirror.onnx"))
        v1 = real.command_check_v1()
        self.assertEqual(v1[v1.index("--dtype") + 1:], ["float64", "--device", "cpu", "--check-against", str(real.demo / "calibration.json")])
        tables = real.command_tables()
        self.assertEqual(tables[tables.index("--calibration-report"):][:2], ["--calibration-report", str(real.cal_files("baseline")[2])])


class InterruptTests(Base):
    def test_ctrl_c_stops_the_child_logs_it_and_exits_130(self):
        class Process:
            terminated = False
            stdout = None

            def __init__(self, *a, **k):
                outer = self

                class Lines:
                    def __iter__(self):
                        return self

                    def __next__(self):
                        raise KeyboardInterrupt

                self.stdout = Lines()
                Process.instance = outer

            def terminate(self):
                Process.terminated = True

            def wait(self, timeout=None):
                return 0
        finish, _ = self.finish()
        with mock.patch.object(fv.subprocess, "Popen", Process), self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(self.output):
            finish.run_command(["fake"])
        self.assertEqual(cm.exception.code, 130)
        self.assertTrue(Process.terminated)
        self.assertIn("stopped by Ctrl+C; run the same command again to continue", self.log())

    def test_ctrl_c_during_a_whole_run_exits_130_and_the_next_run_resumes(self):
        class Interrupted(FakeFinish):
            def command_browser(self, variant):
                return self.child(f"browser_{variant}", [(TEMPLATES["browser"], self.browser_result(variant))]) if variant == "mirror" else \
                    [sys.executable, "-c", "import time; time.sleep(60)"]
        finish, steps = self.finish(cls=Interrupted)
        real_popen = fv.subprocess.Popen

        def popen(command, *a, **k):
            process = real_popen(command, *a, **k)
            if "time.sleep(60)" in " ".join(command):
                class Wrapper:
                    stdout = type("S", (), {"__iter__": lambda s: s, "__next__": lambda s: (_ for _ in ()).throw(KeyboardInterrupt)})()

                    def terminate(self_):
                        process.terminate()

                    def wait(self_, timeout=None):
                        return process.wait(timeout)
                return Wrapper()
            return process
        with mock.patch.object(fv.subprocess, "Popen", popen), self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(self.output):
            finish.run(steps)
        self.assertEqual(cm.exception.code, 130)
        self.assertIn("stopped by Ctrl+C", self.log())
        self.assertFalse(finish.summary_path.exists())
        self.run_finish()                                                              # the same command again finishes the job
        self.assertTrue(finish.summary_valid())


if __name__ == "__main__":
    unittest.main(verbosity=2)
