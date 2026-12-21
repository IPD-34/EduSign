"""Chunk writing and resume logic of extract_train_landmarks.py with fake data (no network, no video, no MediaPipe).
    .venv\\Scripts\\python.exe demo\\test_extract_train_landmarks.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import extract_train_landmarks as e


def fake(clip_id, frames=5, decoded=None):
    rng = np.random.default_rng(clip_id)
    return {"clip_id": clip_id, "gloss_id": clip_id % 7, "T": frames, "decoded": frames if decoded is None else decoded,
            "landmarks": rng.random((frames, 75, 2), dtype=np.float32)}


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name) / "out"

    def tearDown(self):
        self.temp.cleanup()

    def test_round_trip_keeps_every_value_and_the_decoded_count(self):
        clips = [fake(9, 4), fake(2, 7, decoded=5), fake(5, 1)]
        size = e.write_chunk(self.out, 0, clips)
        self.assertEqual(size, e.chunk_path(self.out, 0).stat().st_size)
        back = e.read_chunk(e.chunk_path(self.out, 0))
        self.assertEqual([c["clip_id"] for c in back], [2, 5, 9], "sorted by clip_id")
        for got in back:
            want = next(c for c in clips if c["clip_id"] == got["clip_id"])
            self.assertEqual((got["gloss_id"], got["T"], got["decoded"]), (want["gloss_id"], want["T"], want["decoded"]))
            self.assertEqual(got["landmarks"].dtype, np.float32)
            self.assertTrue(np.array_equal(got["landmarks"], want["landmarks"]))
        self.assertEqual([c["decoded"] for c in back], [5, 1, 4], "T 7 with 5 decoded frames is kept as it is")

    def test_only_integers_and_floats_are_saved(self):
        e.write_chunk(self.out, 0, [fake(1)])
        with np.load(e.chunk_path(self.out, 0)) as chunk:
            self.assertEqual(set(chunk.files), set(e.FIELDS))
            self.assertTrue(all(chunk[name].dtype.kind in "iuf" for name in chunk.files), "no string arrays")

    def test_wrong_shape_is_refused_and_leaves_nothing(self):
        bad = fake(1)
        bad["landmarks"] = bad["landmarks"][:, :, :1]
        with self.assertRaises(ValueError):
            e.write_chunk(self.out, 0, [bad])
        self.assertEqual(list(self.out.glob("chunk_*")) if self.out.exists() else [], [])

    def test_resume_skips_clips_in_finished_chunks_and_ignores_temporary_files(self):
        e.write_chunk(self.out, 0, [fake(i) for i in (3, 4, 5)])
        e.write_chunk(self.out, 1, [fake(i) for i in (8, 9)])
        (self.out / "chunk_0002.npz.tmp").write_bytes(b"half written")           # an interrupted write
        self.assertEqual(e.done_clips(self.out), {3, 4, 5, 8, 9})
        self.assertEqual(list(e.finished_chunks(self.out)), [0, 1])
        self.assertEqual(e.next_chunk_number(self.out), 2)
        chosen = [1, 3, 4, 6, 8]
        self.assertEqual([c for c in chosen if c not in e.done_clips(self.out)], [1, 6])

    def test_numbering_starts_at_zero_in_an_empty_folder(self):
        self.out.mkdir(parents=True)
        self.assertEqual(e.next_chunk_number(self.out), 0)
        self.assertEqual(e.done_clips(self.out), set())

    def test_rewriting_a_chunk_is_atomic_and_replaces_it(self):
        e.write_chunk(self.out, 0, [fake(1, 3)])
        e.write_chunk(self.out, 0, [fake(1, 6)])
        self.assertEqual(e.read_chunk(e.chunk_path(self.out, 0))[0]["T"], 6)
        self.assertEqual([p.name for p in self.out.iterdir()], ["chunk_0000.npz"], "no temporary file is left")

    def test_the_sample_is_fixed_by_the_seed_and_has_no_repeats(self):
        a, b = e.pick(range(1000), 50, 42), e.pick(range(1000), 50, 42)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 50)
        self.assertNotEqual(a, e.pick(range(1000), 50, 43))
        self.assertEqual(e.pick(range(10), None, 42), list(range(10)), "no limit: every clip, in order")


class RowsMergeVerifyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out, self.other = self.root / "out", self.root / "other"

    def tearDown(self):
        self.temp.cleanup()

    def ids(self, folder):
        return sorted(e.done_clips(folder))

    def test_defaults_are_unchanged_and_rows_takes_two_numbers(self):
        a = e.parse([])
        self.assertEqual((a.rows, a.merge_from, a.verify_only, a.verify, a.workers, a.limit, a.seed), (None, None, False, None, 1, None, 42))
        self.assertEqual(e.parse(["--rows", "3", "9"]).rows, [3, 9])
        self.assertEqual(e.in_rows(range(10), None), list(range(10)))

    def test_rows_is_half_open_and_keeps_the_order_of_the_choice(self):
        self.assertEqual(e.in_rows(range(10), (3, 6)), [3, 4, 5])
        self.assertEqual(e.in_rows([9, 2, 5, 3, 6], (3, 6)), [5, 3], "order kept; 6 (END) is out, 3 (START) is in")
        self.assertEqual(e.in_rows(e.pick(range(100), 30, 42), (10, 20)), [c for c in e.pick(range(100), 30, 42) if 10 <= c < 20])
        self.assertEqual(e.in_rows(range(10), (0, 10)), list(range(10)))

    def test_rows_outside_the_file_are_refused(self):
        for bad in [(5, 5), (6, 5), (-1, 5), (0, 11)]:
            with self.assertRaises(SystemExit, msg=str(bad)):
                e.check_rows(bad[0], bad[1], 10)
        e.check_rows(0, 10, 10)

    def test_atomic_write_leaves_no_temporary_file_and_a_failed_write_changes_nothing(self):
        e.write_chunk(self.out, 0, [fake(1), fake(2)])
        before = e.chunk_path(self.out, 0).read_bytes()
        with self.assertRaises(ValueError):
            e.write_chunk(self.out, 0, [{**fake(3), "T": 9}])
        self.assertEqual(e.chunk_path(self.out, 0).read_bytes(), before)
        self.assertEqual([p.name for p in self.out.iterdir()], ["chunk_0000.npz"])

    def test_merge_renames_to_the_next_free_numbers_and_never_overwrites(self):
        e.write_chunk(self.out, 0, [fake(1)])
        e.write_chunk(self.out, 1, [fake(2)])
        e.write_chunk(self.other, 0, [fake(10), fake(11)])
        e.write_chunk(self.other, 5, [fake(12)])
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        counts = e.merge_chunks(self.other, self.out, say=lambda *_: None)
        self.assertEqual((counts["copied"], counts["refused"], counts["clips_added"]), (2, 0, 3))
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["chunk_0000.npz", "chunk_0001.npz", "chunk_0002.npz", "chunk_0003.npz"])
        for name, data in before.items():
            self.assertEqual((self.out / name).read_bytes(), data, "existing chunks are untouched")
        self.assertEqual((self.out / "chunk_0002.npz").read_bytes(), e.chunk_path(self.other, 0).read_bytes())
        self.assertEqual((self.out / "chunk_0003.npz").read_bytes(), e.chunk_path(self.other, 5).read_bytes())
        self.assertEqual(self.ids(self.out), [1, 2, 10, 11, 12])
        again = e.merge_chunks(self.other, self.out, say=lambda *_: None)
        self.assertEqual((again["copied"], again["refused"]), (0, 2), "a second merge copies nothing: every clip is already there")
        self.assertEqual(len(list(self.out.iterdir())), 4)

    def test_merge_refuses_a_file_with_a_duplicate_clip_id_and_goes_on_with_the_others(self):
        e.write_chunk(self.out, 0, [fake(1), fake(2)])
        e.write_chunk(self.other, 0, [fake(7), fake(2)])       # 2 is already present
        e.write_chunk(self.other, 1, [fake(8), fake(9)])
        counts = e.merge_chunks(self.other, self.out, say=lambda *_: None)
        self.assertEqual((counts["copied"], counts["refused"], counts["clips_added"]), (1, 1, 2))
        self.assertEqual(self.ids(self.out), [1, 2, 8, 9], "nothing of the refused file (clip 7) was copied")
        self.assertEqual(len(list(self.out.iterdir())), 2)

    def test_merge_refuses_a_repeat_inside_a_file_nan_bad_t_wrong_dtype_and_garbage(self):
        good = fake(20)
        e.write_chunk(self.other, 0, [good])
        np.savez(self.other / "chunk_0001.npz", **{n: v for n, v in np.load(e.chunk_path(self.other, 0)).items()})   # same clip 20 again
        nan = fake(21)
        nan["landmarks"][0, 0, 0] = np.nan
        e.write_chunk(self.other, 2, [nan])
        arrays = {n: v for n, v in np.load(e.chunk_path(self.other, 0)).items()}
        np.savez(self.other / "chunk_0003.npz", **{**arrays, "clip_id": arrays["clip_id"] + 100, "T": arrays["T"] + 1})
        np.savez(self.other / "chunk_0004.npz", **{**arrays, "clip_id": arrays["clip_id"] + 200, "landmarks": arrays["landmarks"].astype(np.float64)})
        np.savez(self.other / "chunk_0005.npz", **{**arrays, "clip_id": arrays["clip_id"] + 300, "landmarks": arrays["landmarks"][:, :70]})
        np.savez(self.other / "chunk_0006.npz", clip_id=np.array([1]))
        (self.other / "chunk_0007.npz").write_bytes(b"not an npz")
        np.savez(self.other / "chunk_0008.npz", **{**arrays, "clip_id": np.array([400, 400], np.int64), "gloss_id": np.zeros(2, np.int32), "T": np.array([5, 0], np.int32),
                                                   "decoded": np.zeros(2, np.int32), "offsets": np.array([0, 5, 5], np.int64)})
        counts = e.merge_chunks(self.other, self.out, say=lambda *_: None)
        self.assertEqual((counts["copied"], counts["refused"], counts["clips_added"]), (1, 8, 1))
        self.assertEqual(self.ids(self.out), [20])
        text = str(counts["reasons"])
        for phrase in ["NaN", "offsets", "dtype", "shape", "arrays differ", "readable", "repeated"]:
            self.assertIn(phrase, text)

    def test_merge_stops_on_the_same_folder_or_a_missing_folder(self):
        e.write_chunk(self.out, 0, [fake(1)])
        with self.assertRaises(SystemExit):
            e.merge_chunks(self.out, self.out, say=lambda *_: None)
        with self.assertRaises(SystemExit):
            e.merge_chunks(self.root / "nowhere", self.out, say=lambda *_: None)

    def test_verify_only_counts_duplicates_gaps_and_the_rows_inside_a_range(self):
        e.write_chunk(self.out, 0, [fake(0), fake(1), fake(2), fake(5)])
        e.write_chunk(self.out, 1, [fake(2), fake(6), fake(9)])             # 2 twice
        (self.out / "chunk_0002.npz").write_bytes(b"broken")
        (self.out / "chunk_0003.npz.tmp").write_bytes(b"temporary")
        lines = []
        result = e.verify_only(self.out, 12, (4, 8), say=lines.append)
        self.assertEqual((result["files"], result["valid"], result["invalid"]), (3, 2, 1))
        self.assertEqual((result["clips"], result["distinct"], result["duplicate_ids"], result["extra_copies"]), (7, 6, 1, 1))
        self.assertEqual(result["missing"], 6)
        self.assertEqual(result["missing_ranges"], [(3, 4), (7, 8), (10, 11)])
        self.assertEqual((result["range_rows"], result["range_missing"]), (4, 2), "rows 4..7: 5 and 6 present, 4 and 7 missing")
        self.assertIn("3-4, 7-8, 10-11", "\n".join(lines))
        self.assertNotIn("broken", "\n".join(lines))

    def test_verify_only_on_an_empty_folder_and_on_clean_data_and_it_writes_nothing(self):
        self.out.mkdir()
        empty = e.verify_only(self.out, 5, say=lambda *_: None)
        self.assertEqual((empty["files"], empty["missing"], empty["missing_ranges"]), (0, 5, [(0, 4)]))
        e.write_chunk(self.out, 0, [fake(i) for i in range(5)])
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        clean = e.verify_only(self.out, 5, say=lambda *_: None)
        self.assertEqual((clean["missing"], clean["duplicate_ids"], clean["invalid"]), (0, 0, 0))
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)
        with self.assertRaises(SystemExit):
            e.verify_only(self.out, 5, (3, 9), say=lambda *_: None)

    def test_merged_folders_verify_without_duplicates(self):
        e.write_chunk(self.out, 0, [fake(i) for i in range(0, 4)])
        e.write_chunk(self.other, 0, [fake(i) for i in range(6, 10)])
        e.merge_chunks(self.other, self.out, say=lambda *_: None)
        result = e.verify_only(self.out, 10, say=lambda *_: None)
        self.assertEqual((result["valid"], result["duplicate_ids"], result["missing_ranges"]), (2, 0, [(4, 5)]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
