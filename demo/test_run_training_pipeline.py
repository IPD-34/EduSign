"""Tests of run_training_pipeline.py and export_onnx_candidate.py: tiny, pilot data only (data/train_landmarks_pilot, 64 clips, 1 epoch where training runs).
    .venv_train\\Scripts\\python.exe demo\\test_run_training_pipeline.py
Scratch folders are made under data/pipeline_test_tmp (git-ignored) and removed at the end. The real data/train_landmarks, .venv and sealed signers are not used.
"""
import contextlib
import importlib.util
import io
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import eval_checkpoint
import export_onnx_candidate as xc
import run_training_pipeline as rp

PILOT = rp.DATA / "train_landmarks_pilot"
BASE = rp.DATA / "pipeline_test_tmp"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT = Path(rp.__file__)


def setUpModule():
    BASE.mkdir(exist_ok=True)


def tearDownModule():
    if BASE.resolve() == (rp.DATA / "pipeline_test_tmp").resolve() and BASE.is_dir():
        shutil.rmtree(BASE)                                   # the scratch folder of these tests only


def folders(name):
    root = BASE / name
    return ["--out-dir", str(root / "train"), "--eval-dir", str(root / "eval"), "--onnx-dir", str(root / "onnx"), "--data-dir", str(PILOT),
            "--device", DEVICE], root


class Tests(unittest.TestCase):
    def test_1_dry_run_prints_the_plan_and_writes_nothing(self):
        args, root = folders("t1")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(rp.main(["--dry-run", "--epochs", "1", *args]), 0)
        text = buffer.getvalue()
        print("\n" + text)
        for stage in rp.STAGE_NAMES.values():
            self.assertIn(stage, text)
        self.assertIn("dry run: nothing was written", text)
        self.assertFalse(root.exists(), "the dry run created output folders")
        self.assertIn("held-out clips", text)
        with self.assertRaises(SystemExit) as cm:                                  # stage 1 is defined on the 1,500 clips only
            rp.main(["--dry-run", "--max-clips", "30", *args])
        self.assertIn("do not combine it with --max-clips", str(cm.exception))

    def test_2_preflight_refuses_a_folder_with_no_held_out_clips(self):
        import csv
        with open(rp.DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
            participants = [r["Participant ID"] for r in csv.DictReader(f)]
        held = rp.t.signer_split(participants)
        own = [i for i, p in enumerate(participants) if p not in held][:6]
        fake = BASE / "t2_fake_chunks"
        fake.mkdir(parents=True, exist_ok=True)
        np.savez(fake / "chunk_0000.npz", clip_id=np.array(own, np.int64), gloss_id=np.zeros(6, np.int32))
        args, root = folders("t2")
        args[args.index("--data-dir") + 1] = str(fake)
        with self.assertRaises(SystemExit) as cm:
            rp.main(["--epochs", "1", *args])
        print(f"\nfake folder (1 chunk, 6 clips, all from training signers): {cm.exception}")
        self.assertIn("0 held-out clips", str(cm.exception))
        self.assertFalse(root.exists(), "something was written before the refusal")
        counts = rp.preflight(PILOT)
        print(f"pilot folder preflight: {counts}")
        self.assertGreater(counts["held_clips"], 0)

    def test_3_stages_2_and_3_train_one_epoch_and_a_second_run_skips_them(self):
        args, root = folders("t3")
        argv = ["--stages", "2,3", "--epochs", "1", "--max-clips", "64", *args]
        self.assertEqual(rp.main(argv), 0)
        for variant in ("baseline", "mirror"):
            folder = root / "train" / f"{variant}_seed0"
            for name in ("best.pt", "last.pt", "resume.pt"):
                self.assertTrue((folder / name).is_file(), f"{variant}/{name}")
            self.assertEqual(rp.read_resume(folder)["epoch"], 1)
        before = {v: (root / "train" / f"{v}_seed0" / "log.txt").read_text(encoding="utf-8") for v in ("baseline", "mirror")}
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(rp.main(argv), 0)
        text = buffer.getvalue()
        print("\nsecond invocation:\n" + text)
        self.assertEqual(text.count("skipped:"), 2)
        self.assertNotIn("running:", text)
        for v in ("baseline", "mirror"):
            self.assertEqual(before[v], (root / "train" / f"{v}_seed0" / "log.txt").read_text(encoding="utf-8"), "training ran again")
        log = (root / "train" / "pipeline_log.txt").read_text(encoding="utf-8")
        self.assertRegex(log, r"(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[stage 2\] ", "timestamp and stage in each line")

    def test_4_a_killed_run_resumes(self):
        args, root = folders("t4")
        argv = ["--stages", "2", "--epochs", "12", "--max-clips", "64", *args]
        train_log = root / "train" / "baseline_seed0" / "log.txt"
        process = subprocess.Popen([sys.executable, "-I", "-B", str(SCRIPT), *argv], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 400
            while time.time() < deadline and process.poll() is None:
                if train_log.is_file() and "epoch 1/12" in train_log.read_text(encoding="utf-8"):
                    break
                time.sleep(0.1)
        finally:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)       # the driver I started, and its child
            process.wait()
        time.sleep(1)
        state = rp.read_resume(root / "train" / "baseline_seed0")
        print(f"\nkilled the driver and its child; resume.pt is at epoch {state['epoch']} of 12")
        self.assertTrue(1 <= state["epoch"] < 12)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(rp.main(argv), 0)
        text = buffer.getvalue()
        print("\n".join(l for l in text.splitlines() if "resum" in l or "finished" in l))
        self.assertIn("RESUME", text)
        self.assertIn(f"resumed after epoch {state['epoch']}", train_log.read_text(encoding="utf-8"))
        self.assertEqual(rp.read_resume(root / "train" / "baseline_seed0")["epoch"], 12)

    def test_5_stage_1_stops_on_a_wrong_expected_value(self):
        args, root = folders("t5")
        pipeline = rp.Pipeline(rp.parse(["--stages", "1", *args])[0])
        pipeline.stage = 1
        with self.assertRaises(SystemExit) as cm:
            pipeline.stage_reproduce(expected=(5, 6, 6), n_clips=5)          # 6 right of 5 is impossible: a deliberately wrong value
        print(f"\nwrong expected value: {cm.exception}")
        self.assertIn("not trusted", str(cm.exception))
        path = pipeline.results_path("reproduce_released_float64.txt")
        clips, tables = rp.parse_results(path.read_text(encoding="utf-8"))
        got = (clips, tables[0]["default1"], tables[0]["default5"])
        print(f"measured on {clips} clips (float64, cpu): top-1 {got[1]}, top-5 {got[2]}")
        modified = path.stat().st_mtime_ns
        pipeline.stage_reproduce(expected=got, n_clips=5)                    # the matching value passes, and the file is not re-evaluated
        self.assertEqual(modified, path.stat().st_mtime_ns)
        self.assertIn("MISMATCH", (root / "train" / "pipeline_log.txt").read_text(encoding="utf-8"))
        n, c1, c5 = rp.expected_baseline()
        print(f"expected values read from the baseline file: {n} clips, top-1 {c1}, top-5 {c5}")
        self.assertEqual((n, c1, c5), (1500, 905, 1231))

    def test_6_export_candidate_refusals(self):
        folder = BASE / "t6"
        folder.mkdir(exist_ok=True)
        existing = folder / "x.onnx"
        existing.write_bytes(b"x")
        released = str(rp.RELEASED)
        cases = {"output exists": ["--ckpt", released, "--out", str(existing)],
                 "v1 file": ["--ckpt", released, "--out", str(folder / "stgcn_v1.onnx")],
                 "parity exists": ["--ckpt", released, "--out", str(folder / "y.onnx"), "--parity-out", str(rp.DATA / "csv" / "train.csv")],
                 "parity outside data": ["--ckpt", released, "--out", str(folder / "y.onnx"), "--parity-out", str(rp.ROOT / "demo" / "p.txt")]}
        for name, argv in cases.items():
            with self.assertRaises(SystemExit, msg=name) as cm:
                xc.main(argv)
            print(f"\n{name}: {cm.exception}")
            self.assertTrue(str(cm.exception).startswith("STOP"), name)
        bad = folder / "bad.pt"
        torch.save({"epoch": 1, "model": {}}, bad)
        with self.assertRaises(SystemExit) as cm:
            xc.main(["--ckpt", str(bad), "--out", str(folder / "z.onnx")])
        self.assertIn("unknown checkpoint format", str(cm.exception))
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["bad.pt", "x.onnx"], "a refusal wrote something")
        if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
            with self.assertRaises(SystemExit) as cm:
                xc.main(["--ckpt", released, "--out", str(folder / "z.onnx"), "--parity-out", str(BASE / "z_parity.txt")])
            print(f"\nthis Python has no onnx/onnxruntime: {cm.exception}")
            self.assertIn("not installed", str(cm.exception))

    @unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"), "onnx and onnxruntime are not installed in this Python")
    def test_7_export_candidate_end_to_end(self):
        out, parity = BASE / "t7" / "cand.onnx", BASE / "t7_parity.txt"
        out.parent.mkdir(exist_ok=True)
        xc.main(["--ckpt", str(rp.RELEASED), "--out", str(out), "--parity-out", str(parity), "--parity-clips", "3"])
        self.assertTrue(out.is_file() and parity.is_file() and "PASS" in parity.read_text(encoding="utf-8"))

    def test_8_stages_2_to_6_end_to_end_and_the_summary_holds_only_numbers(self):
        import csv
        import hashlib
        import json
        import re
        v1 = rp.WEIGHTS_DIR / "stgcn_v1.onnx"
        v1_before = hashlib.sha256(v1.read_bytes()).hexdigest() if v1.is_file() else None
        args, root = folders("t8")
        argv = ["--stages", "2,3,4,5,6", "--epochs", "1", "--max-clips", "30", *args]
        self.assertEqual(rp.main(argv), 0)
        for name in ("baseline_vs_mirror.txt", "released_float32.txt", "pipeline_summary.txt", "stgcn_v2_baseline_parity.txt", "stgcn_v2_mirror_parity.txt"):
            self.assertTrue((root / "eval" / name).is_file(), name)
        for name in ("stgcn_v2_baseline.onnx", "stgcn_v2_mirror.onnx"):
            self.assertTrue((root / "onnx" / name).is_file(), name)
        for variant in ("baseline", "mirror"):
            parity = (root / "eval" / f"stgcn_v2_{variant}_parity.txt").read_text(encoding="utf-8")
            self.assertIn("PASS", parity)
            print("\n" + "\n".join(l for l in parity.splitlines() if l.startswith(("clips", "max abs", "PASS", "onnx:"))))
        summary = (root / "eval" / "pipeline_summary.txt").read_text(encoding="utf-8")
        print("\n" + summary)
        self.assertIn("complete: no (reproduce check missing)", summary, "stage 1 was not part of this run, so the summary says so")
        # a second run skips stages 2-5 and runs nothing but the (incomplete) summary again
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(rp.main(argv), 0)
        again = buffer.getvalue()
        self.assertEqual(again.count("skipped:"), 4)
        self.assertNotIn("running:", again)
        # FIXTURE, not a measurement: a copy of the 30-clip results file stands in for the stage-1 file, only to reach a complete summary
        shutil.copy(root / "eval" / "released_float32.txt", root / "eval" / "reproduce_released_float64.txt")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rp.main([*argv[:1], "6", *argv[2:]]), 0)
        summary = (root / "eval" / "pipeline_summary.txt").read_text(encoding="utf-8")
        self.assertIn("complete: yes", summary)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(rp.main([*argv[:1], "6", *argv[2:]]), 0)
        self.assertIn("pipeline_summary.txt exists and is complete", buffer.getvalue())
        print("\nsecond run: stages 2-5 skipped; with a stage-1 fixture the summary becomes complete and the next run skips it")
        # nothing in the summary, the pipeline log or the result files names a clip, a gloss or a participant
        index = eval_checkpoint.read_index("test", 30)[0]
        with open(rp.DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))
        vocab = json.loads(Path(rp.t.VOCAB).read_bytes().decode("utf-8"))
        forbidden = {r["clip_id"] for r in index} | {r["gloss"] for r in index} | {r["signer"] for r in index} | {r["Participant ID"] for r in train_rows}
        texts = {"summary": summary, "pipeline log": (root / "train" / "pipeline_log.txt").read_text(encoding="utf-8"),
                 "pair results": (root / "eval" / "baseline_vs_mirror.txt").read_text(encoding="utf-8"),
                 "released results": (root / "eval" / "released_float32.txt").read_text(encoding="utf-8")}
        for name, text in texts.items():
            words = set(re.findall(r"[A-Za-z0-9_]+", text))
            found = sorted(w for w in words if w in forbidden or w.lower() in {g.lower() for g in forbidden})
            ids = sorted(set(re.findall(r"\bP\d+\b", text)))
            print(f"{name}: names of the 30 evaluated clips, their glosses or any participant found: {found}; participant-like ids: {ids}")
            self.assertEqual(found, [], name)
            self.assertEqual(ids, [], name)
        general = sorted(w for w in set(re.findall(r"[A-Za-z]+", summary)) if w.lower() in {g.lower() for g in vocab})
        print(f"words of the summary that are also somewhere in the 2731-gloss vocabulary (information; ordinary English words): {general}")
        self.assertEqual(hashlib.sha256(v1.read_bytes()).hexdigest() if v1.is_file() else None, v1_before, "stgcn_v1.onnx changed")

    # ---- readers of eval_checkpoint.py output (the format bug found on the real 1,500-clip file)

    @staticmethod
    def printed_text(counts_a, counts_b, clips=1500):
        """A results text made with eval_checkpoint's own table() and comparison() (imported); only the 'set:' line and the paired header are
        literals copied from eval_checkpoint.main, and test 12 checks those against a real main() run."""
        signer = np.repeat(np.arange(5), clips // 5)

        def result(c):
            return {mode: tuple(np.arange(clips) < n for n in pair) for mode, pair in (("default", c[:2]), ("mirror", c[2:]))}
        a, b = result(counts_a), result(counts_b)
        lines = ["CHECKPOINT EVALUATION (numbers only)", "", f"set: test signers, {clips} clips, 5 signers; dtype float64; device cpu; batches of 50"]
        lines += eval_checkpoint.table("checkpoint A", a, signer, 5) + [""] + eval_checkpoint.table("checkpoint B", b, signer, 5)
        lines += ["", "PAIRED DIFFERENCES, B minus A (same clips; interval = 95% bootstrap over clips, 2000 resamples, seed 42)"]
        lines += eval_checkpoint.comparison("B default minus A default", a["default"], b["default"])
        lines += ["", "per-clip logits: x_A.npy"]
        return "\n".join(lines)

    def test_9_parsers_read_the_text_the_real_print_functions_make(self):
        text = self.printed_text((905, 1231, 958, 1287), (1000, 1300, 1010, 1310))
        pooled = [l for l in text.splitlines() if l.startswith("pooled ") and "bootstrap" not in l]
        print("\nthe pooled rows as printed by eval_checkpoint.table:\n" + "\n".join(pooled))
        self.assertRegex(pooled[0], r"%\d+/\d+ ", "the point of the test: a cell touches the next one")
        clips, tables = rp.parse_results(text)
        self.assertEqual(clips, 1500)
        self.assertEqual(tables, [{"clips": 1500, "default1": 905, "default5": 1231, "mirror1": 958, "mirror5": 1287},
                                  {"clips": 1500, "default1": 1000, "default5": 1300, "mirror1": 1010, "mirror5": 1310}])
        paired = rp.paired_section(text)
        self.assertTrue(paired.startswith("PAIRED DIFFERENCES") and "B default minus A default" in paired and "per-clip" not in paired)
        old = re.compile(r"^pooled\s+(\d+)\s+" + r"\s+".join([r"(\d+)/\d+ [\d.]+%"] * 4), re.M)
        self.assertIsNone(old.search(text), "the old pattern fails on this text, so the test would have caught the bug")
        with tempfile.TemporaryDirectory() as folder:
            two = Path(folder) / "baseline.txt"
            two.write_text("signer   clips   top-1   top-5\npooled    1500   905/1500 60.33%  1231/1500 82.07%\n", encoding="utf-8")
            self.assertEqual(rp.expected_baseline(two), (1500, 905, 1231))
            two.write_text("pooled    1500   905/1500 60.33%1231/1500 82.07%\n", encoding="utf-8")
            self.assertEqual(rp.expected_baseline(two), (1500, 905, 1231), "the baseline reader needs no space either")

    def test_10_the_real_reproduce_result_file(self):
        path = rp.DATA / "eval_checkpoint" / "reproduce_released_float64.txt"
        if not path.is_file():
            self.skipTest(f"{path} does not exist (stage 1 has not produced it)")
        clips, tables = rp.parse_results(path.read_text(encoding="utf-8"))
        print(f"\nreal file: {clips} clips, {tables}")
        self.assertEqual(clips, 1500)
        self.assertEqual((tables[0]["default1"], tables[0]["default5"], tables[0]["mirror1"], tables[0]["mirror5"]), (905, 1231, 958, 1287))

    def test_11_stage_1_reuses_an_existing_result_file(self):
        args, root = folders("t11")
        pipeline = rp.Pipeline(rp.parse(["--stages", "1", *args])[0])
        pipeline.stage = 1
        (root / "eval").mkdir(parents=True)
        (root / "eval" / "reproduce_released_float64.txt").write_text(self.printed_text((905, 1231, 958, 1287), (905, 1231, 958, 1287)), encoding="utf-8")
        pipeline.run_command = lambda command: self.fail("the evaluation was started although the result file exists")
        pipeline.stage_reproduce()
        log = (root / "train" / "pipeline_log.txt").read_text(encoding="utf-8")
        print("\n" + log)
        self.assertIn("reproduce: result file exists, checking it", log)
        self.assertIn("reproduce check PASSED", log)
        short = rp.Pipeline(rp.parse(["--stages", "1", *folders("t11b")[0]])[0])
        (short.eval_dir).mkdir(parents=True)
        (short.eval_dir / "reproduce_released_float64.txt").write_text(self.printed_text((3, 3, 3, 3), (3, 3, 3, 3), clips=5 * 3), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            short.stage_reproduce()
        self.assertIn("not a full evaluation", str(cm.exception))

    def test_12_paired_section_of_a_real_two_checkpoint_run(self):
        out = BASE / "t12" / "r.txt"
        eval_checkpoint.main(["--ckpt", str(rp.RELEASED), "--ckpt-b", str(rp.RELEASED), "--dtype", "float32", "--max-clips", "3", "--out", str(out)])
        text = out.read_text(encoding="utf-8")
        clips, tables = rp.parse_results(text)
        paired = rp.paired_section(text)
        print(f"\nreal main(): {clips} clips, {len(tables)} tables; paired section:\n{paired}")
        self.assertEqual((clips, len(tables)), (3, 2))
        for heading in ("B default minus A default", "B mirror V2 minus A mirror V2", "B default minus A mirror V2"):
            self.assertIn(heading, paired)


if __name__ == "__main__":
    unittest.main(verbosity=2)
