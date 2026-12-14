"""Landmarks for 1,000 clips of the 6 validation signers -> data/val_calib/.
    python demo/extract_val_calib.py
Clips: about equal per signer (a signer with fewer clips gives all of them, the rest is shared), random
with seed 42, any word; none of the 300 test clips. Download is download_test.fetch (RemoteZip, 6
threads), landmarks are extract_poses.extract (6 worker processes). Resumable per clip: a finished
video or landmark file is not redone. Videos are kept in data/val_calib/videos (never commit or share).
"""
import csv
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
import extract_poses

DATA = DEMO.parent / "data"
ROOT = DATA / "val_calib"
VIDEOS, POSES, SAMPLE = ROOT / "videos", ROOT / "poses", ROOT / "sample.csv"
N, SEED, SIGNERS, WORKERS, THREADS = 1000, 42, 6, 6, download_test.THREADS


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def quotas(sizes, total):
    """About equal per signer, never more than the signer has."""
    out, left, todo = {}, total, sorted(sizes, key=lambda s: (sizes[s], int(s[1:])))
    for i, signer in enumerate(todo):
        out[signer] = min(sizes[signer], left // (len(todo) - i))
        left -= out[signer]
    if left:
        sys.exit(f"STOP: only {total - left} clips available")
    return out


def select():
    splits = {name: read_csv(DATA / "csv" / f"{name}.csv") for name in ("train", "val", "test")}
    people = {name: {r["Participant ID"] for r in rows} for name, rows in splits.items()}
    if len(people["val"]) != SIGNERS or people["val"] & (people["train"] | people["test"]):
        sys.exit(f"STOP: expected {SIGNERS} val signers, none in train or test; found {sorted(people['val'])}")
    used = {r["Video file"] for r in read_csv(DATA / "test_sample.csv")}
    pool = {}
    for row in splits["val"]:
        if row["Video file"] not in used:
            pool.setdefault(row["Participant ID"], []).append(row)
    take = quotas({s: len(rows) for s, rows in pool.items()}, N)
    rng = np.random.default_rng(SEED)
    picked = []
    for signer in sorted(pool, key=lambda s: int(s[1:])):
        rows = sorted(pool[signer], key=lambda r: r["Video file"])
        picked += [rows[i] for i in sorted(rng.choice(len(rows), take[signer], replace=False))]
    names = [r["Video file"] for r in picked]
    assert len(set(names)) == len(names) == N and not set(names) & used
    assert all(Path(v).name == v for v in names), "unexpected path in video name"
    assert len({Path(v).stem for v in names}) == N
    return picked, take


def pose_path(video):
    return POSES / (Path(video).stem + ".npy")


def extract_one(video):
    """extract_poses.extract, saved through a temporary file so an interrupted clip is redone."""
    feature, decoded = extract_poses.extract(str(VIDEOS / video))
    temporary = pose_path(video).with_suffix(".tmp.npy")
    np.save(temporary, feature)
    temporary.replace(pose_path(video))
    return decoded


def main():
    picked, take = select()
    videos = [r["Video file"] for r in picked]
    print("clips per val signer:", ", ".join(f"{s} {take[s]}" for s in sorted(take, key=lambda s: int(s[1:]))))
    VIDEOS.mkdir(parents=True, exist_ok=True)
    POSES.mkdir(parents=True, exist_ok=True)
    if SAMPLE.exists():
        if [r["Video file"] for r in read_csv(SAMPLE)] != videos:
            sys.exit(f"STOP: {SAMPLE} holds a different selection; not overwriting it")
    else:
        with open(SAMPLE, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(picked[0]))
            writer.writeheader()
            writer.writerows(picked)
    todo = [v for v in videos if not pose_path(v).exists()]
    print(f"{N - len(todo)} clips already extracted, {len(todo)} to do", flush=True)

    start = time.time()
    download_test.OUT = VIDEOS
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
        with multiprocessing.Pool(WORKERS) as pool:
            for done, _ in enumerate(pool.imap_unordered(extract_one, todo), 1):
                if done % 25 == 0 or done == len(todo):
                    print(f"extracted {done}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    missing = sum(not pose_path(v).exists() for v in videos)
    print(f"landmark files: {N - missing}/{N} in {POSES}")
    if missing:
        sys.exit("STOP: landmarks missing")


if __name__ == "__main__":
    main()
