"""Landmarks of the TRAIN clips, one video at a time, into chunk files. Local only: nothing from this goes into git.

    python demo/extract_train_landmarks.py --limit 200 --seed 42 --workers 1 --out data/train_landmarks_pilot   # pilot
    python demo/extract_train_landmarks.py --workers 4                                                         # the full run
    python demo/extract_train_landmarks.py --verify 20 --out data/train_landmarks_pilot                         # re-extract and compare
    python demo/extract_train_landmarks.py --workers 4 --rows 20000 40154 --out data/train_landmarks_b         # only these train.csv rows
    python demo/extract_train_landmarks.py --merge-from data/train_landmarks_b --out data/train_landmarks_all  # copy finished chunks in
    python demo/extract_train_landmarks.py --verify-only --out data/train_landmarks_all [--rows 0 20000]        # counts only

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

--rows START END: only the clips whose train.csv row number r has START <= r < END (half-open). Default: every row. Chunk numbers stay in write
order and "done" stays by clip_id (every chunk_*.npz of --out), so two machines can work on different row ranges into their own folders.
--merge-from DIR: copy the finished chunk files of DIR into --out under the next free chunk numbers (never overwriting). A file is copied only if
it is valid (opens, the same arrays, dtypes and shapes as write_chunk makes, T consistent with the offsets, no NaN or infinity) and none of its
clip_ids is already in --out (nor repeated in the file); otherwise nothing of it is copied. Counts only are printed. Do not merge into a folder that
an extraction is writing to: a running extraction fixes its chunk number at its start and could overwrite a merged file.
--verify-only: read-only; chunks present and valid, clips, duplicate clip_ids, rows missing (as index ranges) between 0 and the last train.csv
row, and the rows inside --rows if given. Counts only.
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
DTYPES = {"clip_id": np.int64, "gloss_id": np.int32, "T": np.int32, "decoded": np.int32, "offsets": np.int64, "landmarks": np.float32}   # as write_chunk
MAX_RANGES_PRINTED = 200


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


def check_chunk(path):
    """(None, clip_ids) for a valid chunk file, else (reason, None). A reason is a fixed phrase: it never holds an id or a name."""
    try:
        with np.load(path, allow_pickle=False) as chunk:
            if set(chunk.files) != set(FIELDS):
                return "the arrays differ from ours", None
            data = {name: chunk[name] for name in FIELDS}
    except Exception:
        return "not a readable .npz file", None
    if any(data[name].dtype != dtype for name, dtype in DTYPES.items()):
        return "a dtype differs from ours", None
    n = len(data["clip_id"])
    landmarks, offsets = data["landmarks"], data["offsets"]
    if (not all(data[k].ndim == 1 and len(data[k]) == n for k in ("clip_id", "gloss_id", "T", "decoded")) or offsets.shape != (n + 1,)
            or landmarks.ndim != 3 or landmarks.shape[1:] != (POINTS, 2)):
        return "a shape differs from ours", None
    if offsets[0] != 0 or offsets[-1] != len(landmarks) or np.any(np.diff(offsets) != data["T"]):
        return "T does not match the offsets", None
    if not np.isfinite(landmarks).all():
        return "NaN or infinite values", None
    if n and data["clip_id"].min() < 0:
        return "a negative clip_id", None
    return None, data["clip_id"]


def check_rows(start, end, total):
    """STOP unless 0 <= start < end <= total (train.csv has `total` rows)."""
    if not (0 <= start < end <= total):
        sys.exit(f"STOP: --rows START END must satisfy 0 <= START < END <= {total} (train.csv has {total} rows); got {start} {end}")


def in_rows(chosen, rows):
    """chosen row numbers restricted to START <= row < END; rows None: all of them."""
    return list(chosen) if rows is None else [c for c in chosen if rows[0] <= c < rows[1]]


def merge_chunks(source, out, say=print):
    """Copy the valid finished chunks of `source` into `out` under the next free numbers. Returns the counts."""
    source, out = Path(source), Path(out)
    if not source.is_dir():
        sys.exit("STOP: --merge-from is not a folder")
    if source.resolve() == out.resolve():
        sys.exit("STOP: --merge-from and --out are the same folder")
    out.mkdir(parents=True, exist_ok=True)
    leftover = len(list(out.glob("chunk_*.npz.tmp")))
    say("note: merge only into a folder that no extraction is writing to (a running extraction fixes its chunk number at its start)"
        + (f"; WARNING: {leftover} temporary chunk file(s) in the output folder, a write may be in progress" if leftover else ""))
    present = done_clips(out)
    copied = refused = added = 0
    reasons = {}
    for path in finished_chunks(source).values():
        problem, ids = check_chunk(path)
        if problem is None:
            if len(np.unique(ids)) != len(ids):
                problem = "a clip_id is repeated inside the file"
            elif not present.isdisjoint(ids.tolist()):
                problem = "a clip_id is already in the output folder"
        if problem:
            refused += 1
            reasons[problem] = reasons.get(problem, 0) + 1
            continue
        final = chunk_path(out, next_chunk_number(out))
        if final.exists():
            sys.exit("STOP: the next chunk number is taken; nothing is overwritten")
        temporary = final.with_name(final.name + ".tmp")
        with open(temporary, "wb") as f:
            f.write(path.read_bytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, final)
        present.update(ids.tolist())
        copied += 1
        added += len(ids)
    say(f"files copied {copied}, files refused {refused}{' ' + str(reasons) if reasons else ''}, clips added {added}")
    return {"copied": copied, "refused": refused, "clips_added": added, "reasons": reasons}


def as_ranges(numbers):
    """Sorted row numbers -> 'a-b' index ranges (a single row as 'a')."""
    ranges, start, previous = [], None, None
    for r in numbers:
        if start is None:
            start = previous = r
        elif r == previous + 1:
            previous = r
        else:
            ranges.append((start, previous))
            start = previous = r
    if start is not None:
        ranges.append((start, previous))
    return ranges


def show_ranges(ranges):
    text = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges[:MAX_RANGES_PRINTED])
    return text + (f", ... and {len(ranges) - MAX_RANGES_PRINTED} more ranges" if len(ranges) > MAX_RANGES_PRINTED else "") if ranges else "none"


def verify_only(out, total, rows=None, say=print):
    """Read-only check of a folder, by clip_id only. `total`: rows of train.csv. Returns the counts."""
    files = finished_chunks(out)
    valid, invalid, all_ids = 0, {}, []
    for path in files.values():
        problem, ids = check_chunk(path)
        if problem:
            invalid[problem] = invalid.get(problem, 0) + 1
        else:
            valid += 1
            all_ids.append(ids)
    ids = np.concatenate(all_ids) if all_ids else np.zeros(0, np.int64)
    distinct = np.unique(ids)
    counted, extra = np.unique(ids, return_counts=True)
    inside = distinct[distinct < total]
    have = np.zeros(total, bool)
    have[inside] = True
    missing = np.flatnonzero(~have).tolist()
    say(f"chunk files present {len(files)}, valid {valid}, invalid {sum(invalid.values())}{' ' + str(invalid) if invalid else ''}")
    say(f"clips in valid chunks {len(ids)}, distinct clip_ids {len(distinct)}, clip_ids beyond the last train.csv row {int(len(distinct) - len(inside))}")
    say(f"duplicate clip_ids across the folder: {int((extra > 1).sum())} clip_ids appear more than once ({len(ids) - len(distinct)} extra copies)")
    say(f"rows missing between 0 and {total - 1}: {len(missing)} in {len(as_ranges(missing))} ranges: {show_ranges(as_ranges(missing))}")
    result = {"files": len(files), "valid": valid, "invalid": sum(invalid.values()), "clips": len(ids), "distinct": len(distinct),
              "duplicate_ids": int((extra > 1).sum()), "extra_copies": len(ids) - len(distinct), "missing": len(missing), "missing_ranges": as_ranges(missing)}
    if rows is not None:
        check_rows(rows[0], rows[1], total)
        gone = [r for r in missing if rows[0] <= r < rows[1]]
        say(f"rows {rows[0]} to {rows[1]} (half-open): {rows[1] - rows[0]} rows, present {rows[1] - rows[0] - len(gone)}, missing {len(gone)}: "
            f"{show_ranges(as_ranges(gone))}")
        result.update({"range_rows": rows[1] - rows[0], "range_missing": len(gone)})
    return result


def train_row_count():
    with open(DATA / "csv" / "train.csv", newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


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
    if args.rows is not None:
        check_rows(args.rows[0], args.rows[1], len(names))
        chosen = in_rows(chosen, args.rows)
    done = done_clips(out)
    todo = [c for c in chosen if c not in done]
    print(f"train clips {len(names)}, this run {len(chosen)}, already in finished chunks {len(chosen) - len(todo)}, to do {len(todo)}, "
          f"workers {args.workers}, output {out}" + (f", rows {args.rows[0]} to {args.rows[1]}" if args.rows is not None else ""), flush=True)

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


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1, help="separate processes, each with its own MediaPipe")
    parser.add_argument("--limit", type=int, help="a random sample of this many train clips (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DATA / "train_landmarks")
    parser.add_argument("--vocab", type=Path, default=VOCAB)
    parser.add_argument("--verify", type=int, help="re-extract this many saved clips and compare, instead of extracting")
    parser.add_argument("--rows", type=int, nargs=2, metavar=("START", "END"), help="only train.csv rows START <= row < END (default: all)")
    parser.add_argument("--merge-from", type=Path, metavar="DIR", help="copy the valid finished chunks of DIR into --out, under the next free numbers")
    parser.add_argument("--verify-only", action="store_true", help="read-only check of --out by clip_id: counts only")
    args = parser.parse_args(argv)
    if sum(bool(m) for m in (args.verify, args.merge_from, args.verify_only)) > 1:
        parser.error("--verify, --merge-from and --verify-only are separate modes: give one")
    if args.rows is not None and args.merge_from:
        parser.error("--rows does not apply to --merge-from")
    return args


def main(argv=None):
    args = parse(argv)
    if args.verify_only:
        verify_only(args.out, train_row_count(), args.rows)
    elif args.merge_from:
        merge_chunks(args.merge_from, args.out)
    elif args.verify:
        verify(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
