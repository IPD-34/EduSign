"""Check local player cold start and dictionary responses."""

import importlib.metadata
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv-extract" / "Scripts" / "python.exe"
PLAYER = ROOT / "demo_words" / "text_to_sign" / "player.py"
WORDS = ("hello", "please", "sorry", "love", "tomorrow", "friday", "book", "family", "student", "happy", "thank", "food")
OPENER = build_opener(ProxyHandler({}))


def request(word):
    url = "http://127.0.0.1:8000/api/sign?" + urlencode({"word": word})
    with OPENER.open(url, timeout=3) as response:
        return json.load(response)


def main():
    print("Python:", sys.version, flush=True)
    for package in ("numpy", "opencv-python", "mediapipe"):
        print(package + ":", importlib.metadata.version(package), flush=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 8000))
    started = time.perf_counter()
    process = subprocess.Popen([str(PYTHON), str(PLAYER)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = []
    try:
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Player exited with code {process.returncode}")
            if time.perf_counter() - started >= 30:
                raise TimeoutError("Player did not return hello within 30 seconds")
            try:
                hello = request("hello")
                break
            except URLError:
                time.sleep(0.1)
        cold = time.perf_counter() - started
        results.append(("hello", hello, cold))
        for word in WORDS[1:]:
            then = time.perf_counter()
            try:
                result = request(word)
            except Exception as error:
                result = {"status": "error", "message": str(error)}
            results.append((word, result, time.perf_counter() - then))
        print(f"Cold start: {cold:.3f} s; under 30 s: {'PASS' if cold < 30 else 'FAIL'}")
        print(f"{'word':<10} {'status':<16} seconds")
        failed = cold >= 30
        for i, (word, result, elapsed) in enumerate(results):
            status = result.get("status", "error")
            print(f"{word:<10} {status:<16} {elapsed:.3f}")
            if i < 10:
                failed |= status != "ok"
            else:
                failed |= status != "not_available" or not (result.get("message") or result.get("suggestions"))
        return int(failed)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    sys.exit(main())
