"""Clips of the 6 SEALED test signers -> data/sealed_signers/. Extraction only; the model is never run on them.
    python demo/extract_sealed_signers.py [--vocab PATH]
The structure of extract_test_signers.py. Sealed signers: the test signers of data/csv/test.csv other than the 5 already
extracted (P15, P17, P35, P48, P49). Per signer 300 clips, random with seed 42, no gloss twice (all distinct glosses if a
signer has fewer), none of the 300 clips of data/test_sample.csv. Download is download_test.fetch (RemoteZip, 6 threads);
landmarks are extract_val_calib.extract_one (extract_poses.extract, 6 worker processes), stored raw (frames, 543, 2) as for
the other sets; the model input is not stored (only its shape is checked, as extract_test_signers.py does). Resumable per
clip. Videos are kept in data/sealed_signers/videos (never commit or share). Writes data/sealed_signers_index.csv only if
the self-checks pass. SEALED: no features, logits, accuracy or any other model-dependent number is computed; this script
does not load the model.
"""
import argparse
import collections
import csv
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import download_test
import extract_val_calib as val_calib
from dataset_local import preprocess
from extract_val_calib import THREADS, WORKERS, read_csv

DATA = DEMO.parent / "data"
ROOT = DATA / "sealed_signers"
VIDEOS, POSES = ROOT / "videos", ROOT / "poses"
INDEX = DATA / "sealed_signers_index.csv"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
SEED, SIGNERS, PER_SIGNER = 42, 6, 300
EXTRACTED = ("P15", "P17", "P35", "P48", "P49")


def number(signer):
    return int(signer[1:])


def use_folders():
    """Point the reused download and extraction code at data/sealed_signers (also in each worker)."""
    download_test.OUT = VIDEOS
    val_calib.VIDEOS, val_calib.POSES = VIDEOS, POSES


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, index not written")


def other_sets():
    """Clip IDs of everything already extracted or sampled for the other sets."""
    ids = set()
    for folder in ("poses", "videos_test", "test_signers/videos", "test_signers/poses", "val_calib/videos", "val_calib/poses"):
        ids |= {p.stem for p in (DATA / folder).glob("*") if p.suffix in (".mp4", ".npy")}
    ids |= {Path(r["Video file"]).stem for r in read_csv(DATA / "test_sample.csv")}
    ids |= {Path(r["Video file"]).stem for r in read_csv(DATA / "val_calib" / "sample.csv")}
    ids |= {r["clip_id"] for r in read_csv(DATA / "test_signers_index.csv")}
    return ids


def select():
    test = read_csv(DATA / "csv" / "test.csv")
    used = {r["Video file"] for r in read_csv(DATA / "test_sample.csv")}
    signers = {r["Participant ID"] for r in test}
    sealed = sorted(signers - set(EXTRACTED), key=number)
    print(f"test signers: {len(signers)}; sealed: {', '.join(sealed)}")
    rng = np.random.default_rng(SEED)
    picked, short = [], {}
    for signer in sealed:
        rows = sorted((r for r in test if r["Participant ID"] == signer and r["Video file"] not in used),
                      key=lambda r: r["Video file"])
        glosses, mine = set(), []
        for i in rng.permutation(len(rows)):
            gloss = rows[i]["Gloss"].strip()
            if gloss not in glosses:
                glosses.add(gloss)
                mine.append(rows[i])
                if len(mine) == PER_SIGNER:
                    break
        if len(mine) < PER_SIGNER:
            short[signer] = len(mine)
        picked += sorted(mine, key=lambda r: r["Video file"])
    return picked, sealed, short, used, signers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=VOCAB, help="path to vocab.json")
    args = parser.parse_args()
    raw = args.vocab.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    print(f"vocab.json SHA256 {digest}: {'PASS' if digest == VOCAB_SHA256 else 'FAIL'}")
    if digest != VOCAB_SHA256:
        sys.exit("STOP: vocab.json is not the required file")
    class_of = {gloss: i for i, gloss in enumerate(json.loads(raw.decode("utf-8")))}

    picked, sealed, short, used, test_signers = select()
    videos = [r["Video file"] for r in picked]
    signers = [r["Participant ID"] for r in picked]
    glosses = [r["Gloss"].strip() for r in picked]
    ids = [Path(v).stem for v in videos]
    test_videos = {r["Video file"] for r in read_csv(DATA / "csv" / "test.csv")}
    per_signer = collections.Counter(signers)
    others = other_sets()
    for s, n in short.items():
        print(f"note: {s} has only {n} distinct glosses; all are taken")
    check([(f"exactly {SIGNERS} signers, all in the test split, none of {', '.join(EXTRACTED)}",
            len(per_signer) == SIGNERS and len(sealed) == SIGNERS and set(videos) <= test_videos
            and set(per_signer) <= test_signers and not set(per_signer) & set(EXTRACTED)),
           (f"{PER_SIGNER} clips per signer (or all distinct glosses if fewer)", all(per_signer[s] == short.get(s, PER_SIGNER) for s in sealed)),
           ("0 overlap with the existing 300 clips", not set(ids) & {Path(v).stem for v in used}),
           (f"0 overlap with every clip already extracted for the other sets ({len(others)} clip IDs)", not set(ids) & others),
           ("no duplicate clip IDs", len(set(ids)) == len(ids) and all(Path(v).name == v for v in videos)),
           ("every gloss in vocab.json", all(g in class_of for g in glosses)),
           ("no signer has a repeated gloss", len(set(zip(signers, glosses))) == len(glosses))])

    VIDEOS.mkdir(parents=True, exist_ok=True)
    POSES.mkdir(parents=True, exist_ok=True)
    use_folders()
    todo = [v for v in videos if not val_calib.pose_path(v).exists()]
    print(f"{len(videos) - len(todo)} clips already extracted, {len(todo)} to do", flush=True)
    start = time.time()
    with ThreadPoolExecutor(THREADS) as pool:
        futures = [pool.submit(download_test.fetch, v) for v in todo]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % 50 == 0 or done == len(todo):
                    print(f"downloaded {done}/{len(todo)} {time.time() - start:.0f}s", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    start = time.time()
    if todo:
        with multiprocessing.Pool(WORKERS, initializer=use_folders) as pool:
            for done, _ in enumerate(pool.imap_unordered(val_calib.extract_one, todo), 1):
                if done % 25 == 0 or done == len(todo):
                    print(f"extracted {done}/{len(todo)} {time.time() - start:.0f}s", flush=True)

    missing = sum(not val_calib.pose_path(v).exists() for v in videos)
    if missing:
        sys.exit(f"STOP: {missing} landmark files missing")
    shapes_ok = all(tuple(preprocess(np.load(val_calib.pose_path(v))).shape) == (2, 128, 27) for v in videos)
    check([("model input shape is (2, 128, 27) for every clip", shapes_ok)])

    temporary = INDEX.with_name(INDEX.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clip_id", "signer", "gloss", "class_index"])
        writer.writerows((i, s, g, class_of[g]) for i, s, g in zip(ids, signers, glosses))
    temporary.replace(INDEX)
    print("\nclips per signer:", ", ".join(f"{s} {per_signer[s]}" for s in sealed))
    print(f"N = {len(ids)}")
    print("gloss types per signer:", ", ".join(f"{s} {len({g for t, g in zip(signers, glosses) if t == s})}" for s in sealed))
    print(f"wrote {INDEX}")
    print("SHA256:", hashlib.sha256(INDEX.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
