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


if __name__ == "__main__":
    unittest.main(verbosity=2)
