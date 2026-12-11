import os
import random
import re
import threading
import time
import tracemalloc
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest

from lookup import load_index, text_to_sign
from player import get_sign_payload, make_server


@pytest.fixture(scope="module")
def index():
    path = os.environ.get("SIGN_INDEX_CSV")
    if not path or not Path(path).is_file():
        pytest.skip("SIGN_INDEX_CSV is unset or missing")
    return load_index(path)


@pytest.fixture(scope="module")
def sample(index):
    return random.Random(0).sample(sorted(index), 20)


def test_t3_1_paths(index, sample):
    for word in sample:
        expected = text_to_sign(word, index)
        payload = get_sign_payload(word, index)
        assert payload["clip_path"] == expected["clip_path"]
        assert payload["landmark_path"] == expected["landmark_path"]


def test_t3_2_frames(index, sample):
    for word in sample:
        payload = get_sign_payload(word, index)
        assert payload["n_frames"] == np.load(payload["landmark_path"], mmap_mode="r").shape[0]


def test_t3_3_missing_blocks_and_points(index):
    for word in index:
        payload = get_sign_payload(word, index)
        source = np.load(payload["landmark_path"], mmap_mode="r")
        for key, start, end in (("pose", 0, 33), ("right", 33, 54), ("left", 54, 75)):
            for frame, block in zip(source, payload[key]):
                if not np.any(frame[start:end]):
                    assert block is None, (word, key)
                if block is not None:
                    assert all(point is None or point != [0, 0] for point in block), (word, key)


def test_t3_4_html_local(index):
    server = make_server(index, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/") as response:
            html = response.read().decode("utf-8")
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    for url in re.findall(r'https?://[^\s"\'<>]+', html, flags=re.I):
        assert re.match(r'https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/|$)', url)
    assert not re.search(r'<script\b[^>]*\bsrc\s*=', html, flags=re.I)
    assert not re.search(r'<link\b[^>]*\bhref\s*=', html, flags=re.I)


def test_t3_5_timing(index):
    word = sorted(index)[0]
    durations = []
    tracemalloc.start()
    try:
        for _ in range(50):
            started = time.perf_counter()
            get_sign_payload(word, index)
            durations.append(time.perf_counter() - started)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"first call: {durations[0]:.6f}s; fiftieth call: {durations[-1]:.6f}s; tracemalloc peak: {peak} bytes")
    assert durations[-1] < 3 * durations[0] + 0.05
