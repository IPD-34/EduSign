"""Landmarks of the TRAIN clips, one video at a time, into chunk files. Local only: nothing from this goes into git.

    python demo/extract_train_landmarks.py --limit 200 --seed 42 --workers 1 --out data/train_landmarks_pilot   # pilot
    python demo/extract_train_landmarks.py --workers 4                                                         # the full run
    python demo/extract_train_landmarks.py --verify 20 --out data/train_landmarks_pilot                         # re-extract and compare

Per clip: the video is fetched with download_test.fetch (the same RemoteZip code and URL as the 300 test clips) into a fresh
folder of the OS temp directory, extract_poses.extract (the same function and MediaPipe options as the 300 test clips) reads
it, and the video is deleted at once, also after a failure. Only the first 75 points of each frame are kept (pose 0:33, right
hand 33:54, left hand 54:75; undetected points are zero) as float32 (T, 75, 2). T is the header frame count, exactly as for the
test clips; frames that could not be decoded stay zero at the end, and the decoded count is saved per clip.

Chunks: <out>/chunk_XXXX.npz, 500 clips each, written to a temporary name and renamed (atomic). Arrays: clip_id (row number in
train.csv, 0-based), gloss_id (position in vocab.json), T, decoded, offsets (clip i is landmarks[offsets[i]:offsets[i+1]]) and
landmarks (float32, all clips one after the other). No file name and no gloss string is saved.
Resumable: clips in a finished chunk are skipped. A chunk is written when 500 clips are collected, and for the last, smaller
one at the end; clips of an interrupted, unfinished chunk are fetched again. A failed clip is counted by its row number and the
exception type, and the run goes on; it is tried again at the next run.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np

DATA = DEMO.parent / "data"
CHUNK_CLIPS = 500
POINTS = 75
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
FIELDS = ("clip_id", "gloss_id", "T", "decoded", "offsets", "landmarks")


# ---- chunk files (numpy only, tested with fake data)

def chunk_path(out, number):
    return Path(out) / f"chunk_{number:04d}.npz"


def finished_chunks(out):
    """{number: path} of the finished chunks; temporary files (.tmp) are not finished."""
    found = {}
    for path in Path(out).glob("chunk_*.npz"):
        digits = path.stem[len("chunk_"):]
        if digits.isdigit():
            found[int(digits)] = path
    return dict(sorted(found.items()))


def done_clips(out):
    """clip_id of every clip in a finished chunk."""
    done = set()
    for path in finished_chunks(out).values():
        with np.load(path) as chunk:
            done.update(chunk["clip_id"].tolist())
    return done


def write_chunk(out, number, clips):
    """clips: dicts with clip_id, gloss_id, T, decoded, landmarks (T, 75, 2) float32. Atomic. Returns the bytes written."""
    clips = sorted(clips, key=lambda c: c["clip_id"])
    arrays = [np.ascontiguousarray(c["landmarks"], dtype=np.float32) for c in clips]
    for c, a in zip(clips, arrays):
        if a.shape != (c["T"], POINTS, 2):
            raise ValueError(f"landmarks of a clip have shape {a.shape}, expected ({c['T']}, {POINTS}, 2)")
    offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
    final = chunk_path(out, number)
    temporary = final.with_name(final.name + ".tmp")
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(temporary, "wb") as f:
        np.savez(f, clip_id=np.array([c["clip_id"] for c in clips], dtype=np.int64),
                 gloss_id=np.array([c["gloss_id"] for c in clips], dtype=np.int32),
                 T=np.array([c["T"] for c in clips], dtype=np.int32),
                 decoded=np.array([c["decoded"] for c in clips], dtype=np.int32),
                 offsets=offsets, landmarks=np.concatenate(arrays) if arrays else np.zeros((0, POINTS, 2), np.float32))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, final)
    return final.stat().st_size


def read_chunk(path):
    with np.load(path) as chunk:
        data = {name: chunk[name] for name in FIELDS}
    clips = []
    for i in range(len(data["clip_id"])):
        clips.append({"clip_id": int(data["clip_id"][i]), "gloss_id": int(data["gloss_id"][i]), "T": int(data["T"][i]),
                      "decoded": int(data["decoded"][i]), "landmarks": data["landmarks"][data["offsets"][i]:data["offsets"][i + 1]]})
    return clips


def next_chunk_number(out):
    numbers = finished_chunks(out)
    return max(numbers) + 1 if numbers else 0


def pick(rows, limit, seed):
    """The clips of this run, in a fixed random order: row numbers of train.csv."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return order[:limit] if limit else sorted(order)


# ---- one clip (fetch, extract, delete the video)

def process(job):
    """job: (clip_id, video file name). Returns a result dict, or {"failed": exception type name}."""
    clip_id, video = job
    folder = tempfile.mkdtemp(prefix="asl_clip_")
    try:
        import download_test
        import extract_poses
        download_test.OUT = Path(folder)
        began = time.perf_counter()
        size = download_test.fetch(video)
        fetched = time.perf_counter()
        feature, decoded = extract_poses.extract(str(Path(folder) / video))
        extracted = time.perf_counter()
        landmarks = np.ascontiguousarray(feature[:, :POINTS, :], dtype=np.float32)
        return {"clip_id": clip_id, "T": int(len(landmarks)), "decoded": int(decoded), "landmarks": landmarks,
                "download_s": fetched - began, "extract_s": extracted - fetched, "video_bytes": int(size)}
    except Exception as error:
        return {"clip_id": clip_id, "failed": type(error).__name__}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def load_inputs(vocab_path):
    raw = Path(vocab_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != VOCAB_SHA256:
        sys.exit(f"STOP: vocab.json SHA256 {digest} is not the required file")
    position = {gloss: i for i, gloss in enumerate(json.loads(raw.decode("utf-8")))}
    with open(DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["Video file"] for r in rows]
    if len(set(names)) != len(names) or not all(Path(n).name == n for n in names):
        sys.exit("STOP: unexpected video names in train.csv")
    glosses = [position.get(r["Gloss"].strip(), -1) for r in rows]
    if min(glosses) < 0:
        sys.exit("STOP: a train gloss is not in vocab.json")
    return names, glosses


def summarise(label, values, unit):
    return f"{label}: mean {statistics.mean(values):.2f} {unit}, median {statistics.median(values):.2f} {unit}"


def run(args):
    names, glosses = load_inputs(args.vocab)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = pick(names, args.limit, args.seed)
    done = done_clips(out)
    todo = [c for c in chosen if c not in done]
    print(f"train clips {len(names)}, this run {len(chosen)}, already in finished chunks {len(chosen) - len(todo)}, to do {len(todo)}, "
          f"workers {args.workers}, output {out}", flush=True)

    began = time.perf_counter()
    buffer, results, failures, written, chunks = [], [], {}, 0, 0
    number = next_chunk_number(out)
    pool = multiprocessing.Pool(args.workers)
    try:
        for result in pool.imap_unordered(process, [(c, names[c]) for c in todo]):
            if "failed" in result:
                failures[result["failed"]] = failures.get(result["failed"], 0) + 1
                print(f"failed: row {result['clip_id']}, {result['failed']}", flush=True)
                continue
            results.append({k: v for k, v in result.items() if k != "landmarks"})
            buffer.append({**result, "gloss_id": glosses[result["clip_id"]]})
            if len(buffer) == CHUNK_CLIPS:
                written += write_chunk(out, number, buffer)
                number, chunks, buffer = number + 1, chunks + 1, []
            if len(results) % 25 == 0:
                print(f"{len(results)}/{len(todo)} {time.perf_counter() - began:.0f}s", flush=True)
        pool.close()
        pool.join()
    except BaseException:
        pool.terminate()
        raise
    if buffer:
        written += write_chunk(out, number, buffer)
        chunks += 1
    wall = time.perf_counter() - began

    print("---- aggregate (no clip or gloss names)")
    print(f"clips extracted {len(results)}, failed {sum(failures.values())} {failures or ''}, chunks written {chunks}")
    if results:
        print(summarise("download", [r["download_s"] for r in results], "s per clip"))
        print(summarise("extraction", [r["extract_s"] for r in results], "s per clip"))
        print(summarise("T (header frames)", [r["T"] for r in results], "frames"))
        print(f"decoded frames differ from T in {sum(r['T'] != r['decoded'] for r in results)} of {len(results)} clips")
        print(f"video bytes fetched: mean {statistics.mean(r['video_bytes'] for r in results) / 1e6:.2f} MB per clip")
        print(f"bytes written: {written} in chunk files, {written / len(results) / 1e6:.3f} MB per clip")
    print(f"total wall time {wall:.1f} s, {wall / max(len(results), 1):.2f} s per clip (all workers together)")
    leftover = [p for p in Path(tempfile.gettempdir()).glob("asl_clip_*")]
    print(f"video folders left in the temp directory: {len(leftover)}")


def verify(args):
    """Re-extract `args.verify` clips of the finished chunks with the same function; the largest absolute difference."""
    names, _ = load_inputs(args.vocab)
    saved = {}
    for path in finished_chunks(args.out).values():
        for clip in read_chunk(path):
            saved[clip["clip_id"]] = clip
    ids = sorted(saved)
    picked = random.Random(args.seed).sample(ids, min(args.verify, len(ids)))
    worst, bad = 0.0, 0
    with multiprocessing.Pool(args.workers) as pool:
        for fresh in pool.imap_unordered(process, [(c, names[c]) for c in picked]):
            if "failed" in fresh:
                bad += 1
                continue
            old = saved[fresh["clip_id"]]
            if old["landmarks"].shape != fresh["landmarks"].shape or old["decoded"] != fresh["decoded"]:
                bad += 1
                continue
            worst = max(worst, float(np.abs(old["landmarks"].astype(np.float64) - fresh["landmarks"].astype(np.float64)).max()))
    print(f"verified {len(picked)} clips, shape or decoded mismatch or failure in {bad}, largest absolute difference {worst:.3e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1, help="separate processes, each with its own MediaPipe")
    parser.add_argument("--limit", type=int, help="a random sample of this many train clips (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DATA / "train_landmarks")
    parser.add_argument("--vocab", type=Path, default=VOCAB)
    parser.add_argument("--verify", type=int, help="re-extract this many saved clips and compare, instead of extracting")
    args = parser.parse_args()
    verify(args) if args.verify else run(args)


if __name__ == "__main__":
    main()
