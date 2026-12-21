"""Tests of make_kaggle_bundle.py and kaggle_run.py. Synthetic only: fake ids like "123-TEST 1", fake glosses, random landmarks; no GPU, no network, no training
(a fake `train` stands in for train_stgcn.run), nothing real is read. Colab and the zip option are covered too. Run: python demo/test_kaggle_prep.py (from the project folder, the .venv_train python)."""
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

import kaggle_run as kr
import make_kaggle_bundle as mb
import run_training_pipeline as rtp
import train_stgcn as t
from extract_train_landmarks import write_chunk

N_SIGNERS, PER_SIGNER, N_GLOSSES = 45, 3, 7


def fake_world(base):
    """A fake project under base: data/csv/train.csv, a vocab file, finished chunks of about two thirds of the rows, and the real code files."""
    base = Path(base)
    ids = [f"{n}-TEST 1" for n in range(5, 5 + N_SIGNERS)]                    # "10-TEST 1" sorts before "5-TEST 1" as text
    vocab = [f"word-TEST {k}" for k in range(N_GLOSSES)]
    rows = [(ids[i // PER_SIGNER], vocab[(i * 5 + i // 7) % N_GLOSSES]) for i in range(N_SIGNERS * PER_SIGNER)]
    (base / "data" / "csv").mkdir(parents=True)
    with open(base / "data" / "csv" / "train.csv", "w", newline="", encoding="utf-8") as f:
        f.write("Participant ID,Video file,Gloss\n")
        for i, (p, g) in enumerate(rows):
            f.write(f"{p},clip-TEST {i}.mp4,{g}\n")
    vocab_file = base / "vocab.json"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(0)
    done = [i for i in range(len(rows)) if i % 3 != 2]
    rng.shuffle(done)
    chunk_dir = base / "data" / "train_landmarks"
    for number, part in enumerate((done[:50], done[50:])):
        write_chunk(chunk_dir, number, [{"clip_id": i, "gloss_id": vocab.index(rows[i][1]), "T": 5, "decoded": 5,
                                         "landmarks": rng.random((5, 75, 2), dtype=np.float32)} for i in part])
    for name in mb.CODE_FILES:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, base / name)
    return {"base": base, "rows": rows, "vocab": vocab, "vocab_file": vocab_file, "chunks": chunk_dir, "done": sorted(done),
            "vocab_sha": hashlib.sha256(vocab_file.read_bytes()).hexdigest()}


def build_bundle(w, out=None):
    out = out or w["base"] / "data" / "kaggle_bundle"
    said = []
    mb.build(w["base"], out, w["chunks"], w["base"] / "data" / "csv" / "train.csv", w["vocab_file"], w["vocab_sha"], said.append)
    return out, said


class Temp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kaggle-prep-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)


class BundleTests(Temp):
    def test_bundle_has_only_allowed_files_and_the_manifest_matches(self):
        w = fake_world(self.tmp / "p")
        out, said = build_bundle(w)
        files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        expected = {"MANIFEST.txt", "rows.npz"} | {f"landmarks/chunk_{n:04d}.npz" for n in (0, 1)} | {f"code/{n}" for n in mb.CODE_FILES}
        self.assertEqual(files, expected)
        self.assertEqual(mb.verify(out), [])
        manifest = (out / "MANIFEST.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(manifest), len(expected) - 1 + 2)
        for line in manifest[1:-1]:
            digest, size, name = line.split("  ", 2)
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            self.assertEqual((out / name).stat().st_size, int(size))
        total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.txt")
        self.assertIn(f"total size {total} bytes", said[-1])
        self.assertFalse(out.with_name(out.name + ".partial").exists())
        (out / "landmarks" / "chunk_0000.npz").write_bytes(b"x")
        self.assertIn("differs: landmarks/chunk_0000.npz", mb.verify(out))
        (out / "extra.mp4").write_bytes(b"x")
        self.assertIn("not in the manifest: extra.mp4", mb.verify(out))

    def test_no_id_gloss_or_file_name_is_in_the_bundle(self):
        w = fake_world(self.tmp / "p")
        out, said = build_bundle(w)
        for path in out.rglob("*"):
            if path.is_file() and path.relative_to(out).parts[0] != "code":
                self.assertNotIn(b"TEST", path.read_bytes(), path.name)
        self.assertNotIn("TEST", "\n".join(said))
        with np.load(out / "rows.npz", allow_pickle=False) as z:                  # loads without pickle: numbers and one hash string only
            self.assertEqual(sorted(z.files), ["gloss_id", "n_glosses", "signer_rank", "vocab_sha256"])
            self.assertEqual(z["signer_rank"].dtype, np.int32)
            self.assertEqual(z["gloss_id"].dtype, np.int32)
            self.assertEqual(str(z["vocab_sha256"]), w["vocab_sha"])
            self.assertEqual(len(z["signer_rank"]), N_SIGNERS * PER_SIGNER)

    def test_paths_outside_data_are_refused_and_nothing_is_overwritten(self):
        w = fake_world(self.tmp / "p")
        with self.assertRaises(SystemExit) as e:
            build_bundle(w, self.tmp / "elsewhere")
        self.assertIn("must be inside", str(e.exception))
        self.assertFalse((self.tmp / "elsewhere").exists())
        with self.assertRaises(SystemExit):
            build_bundle(w, w["base"] / "data")                                    # data\ itself is not inside data\
        with self.assertRaises(SystemExit):
            build_bundle(w, w["base"] / "data" / ".." / "up")
        with self.assertRaises(SystemExit) as e:
            mb.build(w["base"], w["base"] / "data" / "b", self.tmp / "outside_chunks", w["base"] / "data" / "csv" / "train.csv", w["vocab_file"], w["vocab_sha"], print)
        self.assertIn("--landmarks", str(e.exception))
        out, _ = build_bundle(w)
        before = (out / "rows.npz").read_bytes()
        with self.assertRaises(SystemExit) as e:
            build_bundle(w)
        self.assertIn("never overwrites", str(e.exception))
        self.assertEqual((out / "rows.npz").read_bytes(), before)

    def test_a_chunk_with_another_array_or_a_wrong_gloss_or_a_wrong_vocab_refuses(self):
        w = fake_world(self.tmp / "p")
        chunk = w["chunks"] / "chunk_0000.npz"
        with np.load(chunk) as z:
            data = {k: z[k] for k in z.files}
        np.savez(chunk, **data, video_name=np.array(["clip-TEST 1.mp4"]))
        with self.assertRaises(SystemExit) as e:
            build_bundle(w)
        self.assertIn("other arrays", str(e.exception))
        self.assertFalse((w["base"] / "data" / "kaggle_bundle.partial").exists())
        data["gloss_id"] = (data["gloss_id"] + 1) % N_GLOSSES
        np.savez(chunk, **data)
        with self.assertRaises(SystemExit) as e:
            build_bundle(w)
        self.assertIn("does not match", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            mb.build(w["base"], w["base"] / "data" / "b", w["chunks"], w["base"] / "data" / "csv" / "train.csv", w["vocab_file"], "0" * 64, print)
        self.assertIn("not the required file", str(e.exception))


class LoaderTests(Temp):
    def test_replacement_loader_equals_train_stgcn_load_inputs_and_the_split(self):
        w = fake_world(self.tmp / "p")
        out, _ = build_bundle(w)
        with mock.patch.object(t, "DATA", w["base"] / "data"), mock.patch.object(t, "VOCAB_SHA256", w["vocab_sha"]), mock.patch.object(t, "N_CLASSES", N_GLOSSES):
            digest, rows, clips = t.load_inputs(w["vocab_file"], w["chunks"])
            new_digest, new_rows, new_clips = kr.anonymous_loader(out / "rows.npz", t)(Path("not-read.json"), out / "landmarks")
            self.assertEqual(new_digest, digest)
            self.assertEqual(len(new_rows), len(rows))
            self.assertEqual([g for _, g in new_rows], [g for _, g in rows], "gloss ids identical")
            self.assertEqual([c["clip_id"] for c in new_clips], [c["clip_id"] for c in clips])
            self.assertEqual([c["clip_id"] for c in new_clips], w["done"])
            for a, b in zip(new_clips, clips):
                self.assertEqual((a["gloss_id"], a["T"], a["decoded"]), (b["gloss_id"], b["T"], b["decoded"]))
                np.testing.assert_array_equal(a["landmarks"], b["landmarks"])
            for max_clips in (None, 6):
                train_a, val_a, held_a = t.split_clips(rows, clips, max_clips)
                train_b, val_b, held_b = t.split_clips(new_rows, new_clips, max_clips)
                self.assertEqual([c["clip_id"] for c in train_b], [c["clip_id"] for c in train_a])
                self.assertEqual([c["clip_id"] for c in val_b], [c["clip_id"] for c in val_a])
                self.assertEqual(held_b, held_a)
            self.assertEqual(held_a, N_SIGNERS // t.HELD_OUT_EVERY)
            self.assertTrue(val_a and train_a, "both sides are present, so the comparison is not empty")
            # which clips are held out: the ones of the every-10th signer of the sorted TEXT ids (not of the numeric order)
            sorted_ids = sorted({p for p, _ in w["rows"]})
            held_ids = set(sorted_ids[t.HELD_OUT_EVERY - 1::t.HELD_OUT_EVERY])
            held_clips = sorted(i for i in w["done"] if w["rows"][i][0] in held_ids)
            _, full_val, _ = t.split_clips(new_rows, new_clips)
            self.assertEqual(sorted(c["clip_id"] for c in full_val), held_clips)
            self.assertNotEqual(sorted(f"{n}-TEST 1" for n in range(5, 5 + N_SIGNERS)), [f"{n}-TEST 1" for n in range(5, 5 + N_SIGNERS)], "text order differs from number order")

    def test_replacement_loader_refuses_a_wrong_vocab_hash_class_count_or_gloss(self):
        w = fake_world(self.tmp / "p")
        out, _ = build_bundle(w)
        load = kr.anonymous_loader(out / "rows.npz", t)
        with mock.patch.object(t, "VOCAB_SHA256", "0" * 64), mock.patch.object(t, "N_CLASSES", N_GLOSSES):
            with self.assertRaises(SystemExit):
                load(None, out / "landmarks")
        with mock.patch.object(t, "VOCAB_SHA256", w["vocab_sha"]), mock.patch.object(t, "N_CLASSES", N_GLOSSES + 1):
            with self.assertRaises(SystemExit):
                load(None, out / "landmarks")
        with np.load(out / "rows.npz") as z:
            data = {k: z[k] for k in z.files}
        data["gloss_id"] = (data["gloss_id"] + 1) % N_GLOSSES
        np.savez(out / "rows.npz", **data)
        with mock.patch.object(t, "VOCAB_SHA256", w["vocab_sha"]), mock.patch.object(t, "N_CLASSES", N_GLOSSES):
            with self.assertRaises(SystemExit) as e:
                load(None, out / "landmarks")
            self.assertIn("does not match rows.npz", str(e.exception))


class MirrorTests(unittest.TestCase):
    def test_loaded_mirror_equals_the_real_mirror_tta_mirror(self):
        import mirror_tta
        loaded = kr.load_mirror(DEMO / "mirror_tta.py")
        rng = np.random.default_rng(3)
        for points in (75, 543):
            a = rng.random((9, points, 2)).astype(np.float32)
            a[2, 33:54] = 0                                                          # an undetected left hand in one frame
            a[4, 54:75] = 0                                                          # an undetected right hand
            a[5, [2, 5, 11, 13]] = 0                                                 # undetected pose points of the swapped pairs
            a[6] = 0                                                                 # a frame with nothing detected
            np.testing.assert_array_equal(loaded(a), mirror_tta.mirror(a))
            np.testing.assert_allclose(loaded(loaded(a)), a, atol=1e-6)                 # x -> 1 - x twice: exact only up to float32 rounding
            m = loaded(a)
            np.testing.assert_array_equal(m[0, 33:54, 1], a[0, 54:75, 1], "hands are swapped, joint order kept")
            self.assertTrue((m[6] == 0).all() and (m[2, 54:75] == 0).all(), "undetected points stay 0")
        self.assertEqual(mirror_tta.POSE_PAIRS, ((2, 5), (11, 12), (13, 14)))

    def test_a_mirror_that_uses_anything_else_stops(self):
        tmp = Path(tempfile.mkdtemp(prefix="kaggle-prep-test-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        source = tmp / "m.py"
        source.write_text("POSE_PAIRS = ((2, 5),)\ndef mirror(a):\n    return helper(a)\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as e:
            kr.load_mirror(source)
        self.assertIn("helper", str(e.exception))
        source.write_text("POSE_PAIRS = ((2, 5),)\ndef mirror(a):\n    return hd.flip(a)\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            kr.load_mirror(source)
        source.write_text("def mirror(a):\n    return a\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            kr.load_mirror(source)

    def test_install_registers_the_function_only_for_the_mirror_variant(self):
        with mock.patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop("mirror_tta", None)
            with mock.patch.object(t, "load_inputs", t.load_inputs):
                kr.install(t, Path("rows.npz"), "mirror", DEMO / "mirror_tta.py")
                self.assertIs(t.get_mirror(), sys.modules["mirror_tta"].mirror)


def fake_bundle(base):
    base = Path(base)
    (base / "landmarks").mkdir(parents=True)
    (base / "rows.npz").write_bytes(b"fake")
    return base


def fake_resume(folder, epoch, variant="baseline", seed=1, batch=32, log_upto=None, epochs=100):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"variant": variant, "seed": seed, "epochs": epochs, "dtype": "float32", "batch_size": batch, "train_clips": 10, "held_out_clips": 2}
    history = [{"epoch": e, "train_loss": 1.0, "held_out_loss": 1.0, "held_out_top1": 0.1, "lr_next": 1e-3, "seconds": 3.0} for e in range(1, epoch + 1)]
    torch.save({"epoch": epoch, "config": cfg, "history": history, "best_epoch": 1, "best_acc": 0.1}, folder / "resume.pt")
    (folder / "best.pt").write_bytes(b"b")
    (folder / "last.pt").write_bytes(b"l")
    (folder / "log.txt").write_text("".join(f"epoch {e}/100 ...\n" for e in range(1, (epoch if log_upto is None else log_upto) + 1)), encoding="utf-8")
    return history


def fake_trainer(calls, epochs_done=None, seconds=2.0, clock=None, probe=None):
    """Stands in for train_stgcn.run: parses the argv with the real parser, writes the real layout, calls log like the trainer does."""
    def train(argv, log):
        args = t.parse(argv)
        calls.append((argv, args))
        start = 0
        if args.resume:
            state = torch.load(Path(args.out) / "resume.pt", weights_only=False)
            start = state["epoch"]
        for e in range(start + 1, (epochs_done or args.epochs) + 1):
            fake_resume(args.out, e, args.variant, args.seed, args.batch_size, log_upto=e - 1, epochs=args.epochs)     # the trainer saves resume.pt, then logs
            if clock:
                clock[0] += seconds
            text = f"epoch {e}/{args.epochs} train loss 1.0000 held-out loss 1.0000 held-out top-1 0.1000 lr next 1.00e-03 {seconds} s (best epoch 1, 0.1000)"
            log(text)                                                                # may raise StopForTime: the screen call comes before the file write
            with open(Path(args.out) / "log.txt", "a", encoding="utf-8") as f:
                f.write(text + "\n")
            if probe:                                                                # what Drive holds right after this epoch
                probe.append(torch.load(probe[0] / "resume.pt", weights_only=False)["epoch"] if (probe[0] / "resume.pt").is_file() else None)
        return {"history": [{"seconds": seconds}] * (epochs_done or args.epochs)}
    return train


def run_main(argv, **kw):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = kr.main(argv, **kw)
    return code, buffer.getvalue()


class RunnerTests(Temp):
    def common(self):
        bundle = fake_bundle(self.tmp / "input" / "ds")
        return bundle, ["--bundle", str(bundle), "--input-root", str(self.tmp / "input"), "--work-root", str(self.tmp / "work")]

    def test_command_lines_for_both_variants(self):
        for variant in ("baseline", "mirror"):
            argv = kr.train_argv(variant, 1, 100, 32, "cuda", "/kaggle/input/ds/landmarks", "/kaggle/working/weights/train/x")
            self.assertEqual(argv, ["--variant", variant, "--data-dir", "/kaggle/input/ds/landmarks", "--out", "/kaggle/working/weights/train/x",
                                    "--epochs", "100", "--seed", "1", "--batch-size", "32", "--device", "cuda", "--dtype", "float32"])
            args = t.parse(argv)                                                    # the real parser of train_stgcn.py accepts it
            self.assertEqual((args.variant, args.seed, args.epochs, args.batch_size, args.dtype, args.device, args.resume),
                             (variant, 1, 100, 32, "float32", "cuda", False))
            self.assertTrue(t.parse(kr.train_argv(variant, 1, 100, 32, "cuda", "d", "o", resume=True)).resume)
        calls = []
        bundle, common = self.common()
        code, text = run_main(["--variant", "mirror", "--session-hours", "5"] + common, train=fake_trainer(calls, 2), clock=lambda: 0.0)
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][1].out, Path(self.tmp / "work" / "weights" / "train" / "mirror_seed1"))
        self.assertEqual(calls[0][1].data_dir, bundle / "landmarks")
        self.assertIn("assumed session limit 5.0 h", text)

    def test_output_layout_is_what_the_pipeline_treats_as_finished(self):
        _, common = self.common()
        run_main(["--variant", "baseline", "--session-hours", "5"] + common, train=fake_trainer([]), clock=lambda: 0.0)
        run_main(["--variant", "mirror", "--session-hours", "5"] + common, train=fake_trainer([]), clock=lambda: 0.0)
        train_dir = self.tmp / "work" / "weights" / "train"
        self.assertEqual(sorted(p.name for p in (train_dir / "baseline_seed1").iterdir()), ["best.pt", "last.pt", "log.txt", "resume.pt"])
        args, _ = rtp.parse(["--seed", "1", "--out-dir", str(train_dir), "--eval-dir", str(ROOT / "data" / "x"), "--onnx-dir", str(self.tmp / "onnx")])
        pipeline = rtp.Pipeline(args)
        self.assertEqual(pipeline.status(2)[0], "skip")
        self.assertEqual(pipeline.status(3)[0], "skip")
        self.assertIn("epoch 100 of 100", pipeline.status(2)[1])
        pipeline.args.epochs = 120                                                  # not finished for 120 epochs: the pipeline would continue it
        self.assertEqual(pipeline.status(2)[0], "resume")
        pipeline.args.epochs, pipeline.args.seed = 100, 0
        self.assertEqual(rtp.Pipeline(pipeline.args).status(2)[0], "run", "seed 0 folders are another run")

    def test_bench_prints_a_timing_line_and_stops(self):
        _, common = self.common()
        calls = []
        code, text = run_main(["--variant", "baseline", "--bench-epochs", "1"] + common, train=fake_trainer(calls, seconds=12.5))
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1].epochs, 1)
        self.assertRegex(text, r"BENCH baseline seed 1: 1 epoch\(s\), 12\.5 s per epoch")
        self.assertIn("x 100 epochs is about 0.3 h", text)
        self.assertFalse((self.tmp / "work" / "weights").exists(), "the benchmark does not write into the real layout")
        self.assertTrue((self.tmp / "work" / "bench" / "baseline_seed1" / "resume.pt").is_file())
        with self.assertRaises(SystemExit):
            run_main(["--variant", "baseline", "--bench-epochs", "1"] + common, train=fake_trainer([]))     # does not reuse a benchmark folder

    def test_stop_before_the_time_limit_then_resume_in_the_next_session(self):
        _, common = self.common()
        clock = [1000.0]
        # limit 1 h, safety 10 min: 3000 s of work; epochs of 600 s: after epoch 4 less than 1.25 x 600 s is left
        code, text = run_main(["--variant", "baseline", "--session-hours", "1"] + common, train=fake_trainer([], seconds=600.0, clock=clock), clock=lambda: clock[0])
        self.assertEqual(code, 0)
        self.assertIn("STOPPED FOR TIME after epoch 4 of 100", text)
        out = self.tmp / "work" / "weights" / "train" / "baseline_seed1"
        self.assertEqual(torch.load(out / "resume.pt", weights_only=False)["epoch"], 4)
        self.assertEqual(len([l for l in (out / "log.txt").read_text(encoding="utf-8").splitlines() if l.startswith("epoch ")]), 4, "the stopping epoch's line is in the log")
        # the next session: the earlier output is an input; --resume copies it and continues
        session2 = self.tmp / "s2"
        shutil.copytree(self.tmp / "work", session2 / "input" / "prev_output")
        bundle = fake_bundle(session2 / "input" / "ds")
        common2 = ["--bundle", str(bundle), "--input-root", str(session2 / "input"), "--work-root", str(session2 / "work")]
        with self.assertRaises(SystemExit) as e:                                    # no silent restart over an earlier run
            run_main(["--variant", "baseline", "--session-hours", "1"] + common2, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("--resume", str(e.exception))
        calls = []
        code, text = run_main(["--variant", "baseline", "--session-hours", "9", "--resume"] + common2, train=fake_trainer(calls), clock=lambda: 0.0)
        self.assertTrue(calls[0][1].resume)
        self.assertIn("FINISHED baseline seed 1", text)
        done = session2 / "work" / "weights" / "train" / "baseline_seed1"
        self.assertEqual(torch.load(done / "resume.pt", weights_only=False)["epoch"], 100)
        self.assertEqual(len(torch.load(done / "resume.pt", weights_only=False)["history"]), 100)
        self.assertEqual(rtp.Pipeline(rtp.parse(["--seed", "1", "--out-dir", str(done.parent), "--eval-dir", str(ROOT / "data" / "x")])[0]).status(2)[0], "skip")

    def test_session_limit_is_required_and_resume_needs_something_to_resume(self):
        _, common = self.common()
        with self.assertRaises(SystemExit):
            run_main(["--variant", "baseline"] + common, train=fake_trainer([]))
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "baseline", "--session-hours", "5", "--resume"] + common, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("no resume.pt", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "baseline", "--session-hours", "0.1", "--safety-minutes", "10"] + common, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("leaves no time", str(e.exception))

    def test_find_bundle_and_previous(self):
        root = self.tmp / "input"
        fake_bundle(root / "a")
        self.assertEqual(kr.find_bundle(root, here=self.tmp / "x" / "y"), root / "a")
        fake_bundle(root / "b")
        with self.assertRaises(SystemExit):
            kr.find_bundle(root, here=self.tmp / "x" / "y")
        fake_resume(root / "out1" / "weights" / "train" / "baseline_seed1", 30)
        fake_resume(root / "out2" / "weights" / "train" / "baseline_seed1", 60)
        fake_resume(root / "out2" / "weights" / "train" / "mirror_seed1", 90, "mirror")
        self.assertEqual(kr.find_previous(root, "baseline", 1), root / "out2" / "weights" / "train" / "baseline_seed1")
        self.assertIsNone(kr.find_previous(root, "baseline", 2))


class ColabTests(Temp):
    def setUp(self):
        super().setUp()
        self.bundle = fake_bundle(self.tmp / "content" / "bundle")
        self.drive = self.tmp / "drive" / "MyDrive" / "private"
        self.drive.mkdir(parents=True)
        self.common = ["--platform", "colab", "--bundle", str(self.bundle), "--work-root", str(self.tmp / "content" / "work"), "--drive-dir", str(self.drive)]
        self.folder = lambda variant="baseline", seed=1: self.drive / "weights" / "train" / f"{variant}_seed{seed}"

    def test_command_lines_for_both_variants_on_colab(self):
        for variant in ("baseline", "mirror"):
            calls = []
            code, text = run_main(["--variant", variant, "--seed", "1"] + self.common, train=fake_trainer(calls, 2), clock=lambda: 0.0)
            self.assertEqual(code, 0)
            args = calls[0][1]
            self.assertEqual(calls[0][0], kr.train_argv(variant, 1, 100, 32, "cuda", self.bundle / "landmarks", self.tmp / "content" / "work" / "weights" / "train" / f"{variant}_seed1"))
            self.assertEqual((args.variant, args.seed, args.epochs, args.batch_size, args.dtype, args.device, args.resume), (variant, 1, 100, 32, "float32", "cuda", False))
            self.assertIn("no session limit given", text)
            self.assertEqual(args.data_dir, self.bundle / "landmarks", "training reads the copy on the local disk")
            self.assertNotIn(str(self.drive), " ".join(calls[0][0]), "training writes locally; Drive gets the copies")

    def test_every_epoch_is_on_drive_before_the_next_one_starts(self):
        probe = [self.folder()]
        code, text = run_main(["--variant", "baseline"] + self.common, train=fake_trainer([], 5, probe=probe), clock=lambda: 0.0)
        self.assertEqual(probe[1:], [1, 2, 3, 4, 5])
        self.assertEqual(sorted(p.name for p in self.folder().iterdir()), ["best.pt", "last.pt", "log.txt", "resume.pt"], "no temporary file is left")
        lines = [l for l in (self.folder() / "log.txt").read_text(encoding="utf-8").splitlines() if l.startswith("epoch ")]
        self.assertEqual(len(lines), 5, "the epoch line of the trainer is in the Drive log too")
        self.assertIn(f"FINISHED baseline seed 1: {self.folder()}", text)

    def test_resume_is_automatic_for_the_same_settings_and_the_layout_is_finished(self):
        fake_resume(self.folder(), 30)
        calls = []
        code, text = run_main(["--variant", "baseline"] + self.common, train=fake_trainer(calls), clock=lambda: 0.0)
        self.assertTrue(calls[0][1].resume)
        self.assertIn("resuming from the Drive folder: resume.pt is at epoch 30 of 100", text)
        state = torch.load(self.folder() / "resume.pt", weights_only=False)
        self.assertEqual((state["epoch"], len(state["history"])), (100, 100))
        args, _ = rtp.parse(["--seed", "1", "--out-dir", str(self.drive / "weights" / "train"), "--eval-dir", str(ROOT / "data" / "x")])
        self.assertEqual(rtp.Pipeline(args).status(2)[0], "skip", "copying the Drive folder to weights\\train\\ is enough")
        code, text = run_main(["--variant", "baseline"] + self.common, train=fake_trainer(calls := []), clock=lambda: 0.0)
        self.assertIn("ALREADY FINISHED", text)
        self.assertEqual(calls, [], "a finished run is not trained again")

    def test_a_cell_rerun_in_the_same_runtime_restarts_from_drive(self):
        fake_resume(self.folder(), 30)
        local = self.tmp / "content" / "work" / "weights" / "train" / "baseline_seed1"
        fake_resume(local, 31, log_upto=31)                                              # the runtime is one epoch ahead of Drive
        calls = []
        code, text = run_main(["--variant", "baseline"] + self.common, train=fake_trainer(calls), clock=lambda: 0.0)
        self.assertTrue(calls[0][1].resume)
        self.assertIn("resume.pt is at epoch 30 of 100", text)
        lines = [l for l in (self.folder() / "log.txt").read_text(encoding="utf-8").splitlines() if l.startswith("epoch ")]
        self.assertEqual(len(lines), 100, "no epoch line twice: the local log was replaced by Drive's")
        fake_resume(local, 5)                                                            # a local run that Drive never got: not silently mixed
        for p in self.folder().iterdir():
            p.unlink()
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "baseline"] + self.common, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("Drive folder does not", str(e.exception))

    def test_resume_refuses_other_settings_and_leaves_drive_untouched(self):
        fake_resume(self.folder(), 30)
        before = {p.name: p.read_bytes() for p in self.folder().iterdir()}
        for extra, word in ((["--epochs", "120"], "epochs"), (["--batch-size", "16"], "batch size")):
            with self.assertRaises(SystemExit) as e:
                run_main(["--variant", "baseline"] + extra + self.common, train=fake_trainer(calls := []), clock=lambda: 0.0)
            self.assertIn(word, str(e.exception))
            self.assertEqual(calls, [])
        fake_resume(self.folder("mirror"), 30, variant="baseline")                      # a baseline run sitting in the mirror folder
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "mirror"] + self.common, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("variant", str(e.exception))
        fake_resume(self.folder("baseline", 2), 30, seed=1)                             # a seed 1 run sitting in the seed 2 folder
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "baseline", "--seed", "2"] + self.common, train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("seed", str(e.exception))
        self.assertEqual({p.name: p.read_bytes() for p in self.folder().iterdir()}, before)

    def test_colab_needs_a_mounted_drive_folder_and_bench_does_not_touch_drive(self):
        with self.assertRaises(SystemExit):
            run_main(["--variant", "baseline", "--platform", "colab", "--bundle", str(self.bundle), "--work-root", str(self.tmp / "w")], train=fake_trainer([]))
        with self.assertRaises(SystemExit) as e:
            run_main(["--variant", "baseline", "--platform", "colab", "--bundle", str(self.bundle), "--work-root", str(self.tmp / "w"),
                      "--drive-dir", str(self.tmp / "not-mounted")], train=fake_trainer([]), clock=lambda: 0.0)
        self.assertIn("mount Drive", str(e.exception))
        code, text = run_main(["--variant", "mirror", "--bench-epochs", "1", "--platform", "colab", "--bundle", str(self.bundle),
                               "--work-root", str(self.tmp / "w")], train=fake_trainer([], seconds=7.0))
        self.assertIn("BENCH mirror seed 1: 1 epoch(s), 7.0 s per epoch", text)
        self.assertEqual(list(self.drive.iterdir()), [])
        with self.assertRaises(SystemExit):                                              # --drive-dir is not for kaggle
            run_main(["--variant", "baseline", "--session-hours", "5", "--drive-dir", str(self.drive), "--bundle", str(self.bundle)], train=fake_trainer([]))

    def test_an_optional_session_limit_still_stops_and_syncs_on_colab(self):
        clock = [0.0]
        code, text = run_main(["--variant", "baseline", "--session-hours", "1"] + self.common, train=fake_trainer([], seconds=600.0, clock=clock), clock=lambda: clock[0])
        self.assertIn("STOPPED FOR TIME after epoch 4 of 100", text)
        self.assertIn("the resume is automatic", text)
        self.assertEqual(torch.load(self.folder() / "resume.pt", weights_only=False)["epoch"], 4)
        self.assertEqual(len([l for l in (self.folder() / "log.txt").read_text(encoding="utf-8").splitlines() if l.startswith("epoch ")]), 4)


class ZipTests(Temp):
    def test_zip_manifest_hash_matches_and_the_zip_holds_exactly_the_bundle(self):
        import zipfile
        w = fake_world(self.tmp / "p")
        out, _ = build_bundle(w)
        said = []
        archive, digest, size = mb.make_zip(out, w["base"], said.append)
        self.assertEqual(archive, out.with_name("kaggle_bundle.zip"))
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), digest)
        self.assertEqual(archive.stat().st_size, size)
        manifest = (out.with_name("kaggle_bundle.zip.manifest.txt")).read_text(encoding="utf-8").splitlines()
        self.assertEqual(manifest[1], f"{digest}  {size}  kaggle_bundle.zip")
        self.assertIn((out / "MANIFEST.txt").read_text(encoding="utf-8").splitlines()[1], manifest, "the inner manifest lines are copied")
        self.assertNotIn("TEST", "\n".join(manifest) + "\n".join(said))
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(sorted(z.namelist()), sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()))
            unpacked = self.tmp / "unpacked"
            z.extractall(unpacked)
        self.assertEqual(mb.verify(unpacked), [], "the unzipped copy matches the manifest inside it")
        self.assertTrue((unpacked / "rows.npz").is_file() and (unpacked / "code" / "demo" / "kaggle_run.py").is_file(), "layout at the top level")
        self.assertFalse(list(out.parent.glob("*.partial")))

    def test_zip_refuses_to_overwrite_a_bad_bundle_or_a_path_outside_data(self):
        w = fake_world(self.tmp / "p")
        out, _ = build_bundle(w)
        mb.make_zip(out, w["base"], lambda *_: None)
        with self.assertRaises(SystemExit) as e:
            mb.make_zip(out, w["base"], lambda *_: None)
        self.assertIn("never overwrites", str(e.exception))
        (out.with_name("kaggle_bundle.zip")).unlink()
        (out.with_name("kaggle_bundle.zip.manifest.txt")).unlink()
        (out / "landmarks" / "chunk_0000.npz").write_bytes(b"x")
        with self.assertRaises(SystemExit) as e:
            mb.make_zip(out, w["base"], lambda *_: None)
        self.assertIn("does not match its manifest", str(e.exception))
        self.assertFalse(out.with_name("kaggle_bundle.zip").exists())
        with self.assertRaises(SystemExit):
            mb.make_zip(self.tmp / "elsewhere", w["base"], lambda *_: None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
