"""SYNTHETIC test vectors for the preprocessing port: demo/preprocess_fixture.json. Nothing comes from the dataset.
    python demo/make_fixtures.py
Inputs are random numbers (numpy default_rng, seed 12345) around hand-picked positions, rounded to 6 decimals; the
expected outputs are preprocess_np's on those rounded inputs, rounded to 6 decimals.
"""
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import preprocess_np as pp

SEED = 12345
OUT = DEMO / "preprocess_fixture.json"
CASES = (("t40_both_hands", 40, True), ("t128_right_hand_missing_20_frames", 128, True),
         ("t150_both_hands", 150, True), ("t40_no_hands", 40, False))


def clip(rng, frames, hands):
    a = np.zeros((frames, 75, 2))
    body = rng.uniform(0.2, 0.9, (33, 2))                    # a made-up pose, jittered per frame
    body[pp.SHOULDER_A], body[pp.SHOULDER_B] = (0.62, 0.45), (0.38, 0.45)
    a[:, :33] = body + rng.uniform(-0.01, 0.01, (frames, 33, 2))
    if hands:
        for points, wrist in ((pp.RIGHT_HAND, (0.35, 0.65)), (pp.LEFT_HAND, (0.65, 0.65))):
            shape = rng.uniform(-0.06, 0.06, (21, 2))
            path = np.linspace(rng.uniform(-0.1, 0.1, 2), rng.uniform(-0.1, 0.1, 2), frames)
            a[:, points] = np.array(wrist) + shape + path[:, None] + rng.uniform(-0.005, 0.005, (frames, 21, 2))
    return a


def main():
    rng = np.random.default_rng(SEED)
    cases = []
    for name, frames, hands in CASES:
        a = clip(rng, frames, hands)
        if "missing" in name:
            a[50:70, pp.RIGHT_HAND] = 0.0
        a = np.round(a, 6)
        cases.append({"name": name, "input_shape": list(a.shape), "input": a.tolist(),
                      "preprocess": np.round(pp.preprocess(a).astype(np.float64), 6).tolist(),
                      "preprocess_mirrored": np.round(pp.preprocess_mirrored(a).astype(np.float64), 6).tolist()})
    data = {"synthetic": True, "seed": SEED, "note": "random numbers, nothing derived from any dataset; outputs are (2, 128, 27)", "cases": cases}
    blob = (json.dumps(data, separators=(",", ":")) + "\n").encode("utf-8")
    OUT.write_bytes(blob)
    print("seed:", SEED)
    for c in cases:
        counts = [np.asarray(c[k]).size for k in ("input", "preprocess", "preprocess_mirrored")]
        print(f"  {c['name']}: input {tuple(c['input_shape'])}, outputs (2, 128, 27) x 2; values {counts}")
    print("number of values:", sum(np.asarray(c[k]).size for c in cases for k in ("input", "preprocess", "preprocess_mirrored")))
    print(f"{OUT.name}: {len(blob)} bytes, SHA256 {hashlib.sha256(blob).hexdigest()}")


if __name__ == "__main__":
    main()
