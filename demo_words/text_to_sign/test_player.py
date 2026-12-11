import json
import csv
import os
import random
import re
import threading
import time
import tracemalloc
from pathlib import Path
from urllib.request import urlopen
from urllib.request import Request
from urllib.error import HTTPError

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
        assert not {"face", "face_indices", "face_connections"} & payload.keys()
        assert payload["face_radius"] is not None and np.isfinite(payload["face_radius"]) and payload["face_radius"] > 0
        for frame, center in zip(source, payload["face_center"]):
            assert (center is None) == (not np.any(frame[75:543])), word
            assert center is None or center != [0, 0]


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


def test_t3_7_view(index):
    for word in index:
        payload = get_sign_payload(word, index)
        view = payload["view"]
        width, height = view["maxx"] - view["minx"], view["maxy"] - view["miny"]
        assert width > 0 and height > 0
        assert abs(width / height - payload["aspect"]) < 1e-6
        for center in payload["face_center"]:
            if center is not None:
                radius = payload["face_radius"]
                assert view["minx"] <= center[0] - radius and center[0] + radius <= view["maxx"]
                assert view["miny"] <= center[1] - radius and center[1] + radius <= view["maxy"]
        for key, limit in (("pose", 23), ("right", 21), ("left", 21)):
            for block in payload[key]:
                if block is None:
                    continue
                for point in block[:limit]:
                    if point is not None:
                        assert view["minx"] <= point[0] <= view["maxx"] and view["miny"] <= point[1] <= view["maxy"], (word, key)


def test_t3_8_timing_and_largest_payload(index):
    test_t3_5_timing(index)
    word = max(index, key=lambda item: int(index[item][0]["n_frames"]))
    payload = get_sign_payload(word, index)
    print(f"largest clip by frame count: {word}; payload JSON size: {len(json.dumps(payload).encode('utf-8'))} bytes")


def test_review_post(index, tmp_path):
    log = tmp_path / "review.csv"
    server = make_server(index, 0, log)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    word = sorted(index)[0]
    def post(path, value):
        request = Request(base + path, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"}, method="POST")
        return urlopen(request)
    try:
        for path, value, status in (("/api/review", {"word": "unknownwordxyz", "verdict": "right"}, 400),
                                    ("/api/review", {"word": word, "verdict": "bad"}, 400),
                                    ("/wrong", {"word": word, "verdict": "right"}, 404)):
            with pytest.raises(HTTPError) as error:
                post(path, value)
            assert error.value.code == status
            assert not log.exists()
        with post("/api/review", {"word": word, "verdict": "right"}) as response:
            assert response.status == 204
        with log.open(newline="", encoding="utf-8") as source:
            saved = list(csv.DictReader(source))
        assert len(saved) == 1
        assert saved[0]["word"] == word and saved[0]["verdict"] == "right" and saved[0]["timestamp"]
        with urlopen(base + "/api/review-status") as response:
            state = json.load(response)
        assert state["next"] == 1
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
