"""Step 4: pick 300 TEST clips (seed 42) and download only those videos from the remote zip."""
import csv
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from remotezip import RemoteZip

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "videos_test"
PREFIX = "ASL_Citizen/videos/"
N, SEED, THREADS = 300, 42, 6

local = threading.local()


def read_csv(name):
    with open(DATA / "csv" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch(video):
    if not hasattr(local, "zip"):
        local.zip = RemoteZip(URL, support_suffix_range=False)
    info = local.zip.getinfo(PREFIX + video)
    dst = OUT / video
    if dst.exists() and dst.stat().st_size == info.file_size:
        return info.file_size
    data = local.zip.read(info)  # zipfile verifies the CRC
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return len(data)


def main():
    train, test = read_csv("train.csv"), read_csv("test.csv")
    train_p = {r["Participant ID"] for r in train}
    test_p = {r["Participant ID"] for r in test}
    overlap = train_p & test_p
    print(f"train participants={len(train_p)} test participants={len(test_p)} overlap={sorted(overlap)}")
    if overlap:
        sys.exit("STOP: test participants appear in train")

    picked = random.Random(SEED).sample(test, N)
    videos = [r["Video file"] for r in picked]
    assert len(set(videos)) == N, "duplicate video names in sample"
    assert all(Path(v).name == v for v in videos), "unexpected path in video name"

    names = set((DATA / "zip_names.txt").read_text(encoding="utf-8").splitlines())
    missing = [v for v in videos if PREFIX + v not in names]
    if missing:
        sys.exit(f"STOP: {len(missing)} videos not in zip, e.g. {missing[:5]}")

    with open(DATA / "test_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(picked[0]))
        w.writeheader()
        w.writerows(picked)

    OUT.mkdir(parents=True, exist_ok=True)
    start, total, done = time.time(), 0, 0
    with ThreadPoolExecutor(THREADS) as pool:
        futures = [pool.submit(fetch, v) for v in videos]
        try:
            for fut in as_completed(futures):
                total += fut.result()
                done += 1
                if done % 50 == 0:
                    print(f"{done}/{N} {total / 1e6:.0f} MB {time.time() - start:.0f}s", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    print(f"downloaded {done} videos, {total / 1e6:.1f} MB in {time.time() - start:.0f}s")
    print("files on disk:", len(list(OUT.glob("*.mp4"))))


if __name__ == "__main__":
    main()
