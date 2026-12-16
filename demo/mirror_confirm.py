"""PRE-REGISTERED CONFIRMATION, SEALED SIGNERS: mirror test-time augmentation, variant V2 only.
    python demo/mirror_confirm.py [--vocab PATH] [--part I/N]
The 1,800 clips of the 6 sealed test signers (extract_sealed_signers.py) are scored on the original and on the mirrored landmarks
with mirror_tta.py's own functions, imported: mirror, score_batch and do_unit (CPU, float64, released weights, preprocess, batches
of 50 in the order of data/sealed_signers_index.csv). V2 = mean of the original and the mirrored logits. Nothing else is tried, no
parameter is changed, no clip or signer is excluded. PRIMARY RULE: the constants MIN_GAIN and MIN_LOW below, fixed before any
sealed clip was scored. Each batch is saved in data/mirror_confirm_progress/ (a stopped run resumes at the next batch; --part I/N
scores every N-th batch, then stops). Before scoring, the script stops unless vocab.json, the index and a fresh scoring of the
first 50 P15 clips (against data/features_test_signers.npz) check out. Writes demo/results_mirror_confirm.txt; run twice, the
second run reuses the saved batches and checks that the results file has the same hash.
"""
import argparse
import hashlib
import inspect
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import handedness_diag as hd
import handedness_wrist as hw
import mirror_tta as mt
from dataset_local import DATA
from extract_val_calib import read_csv
from reliability_eval import N_BOOT, SEED as BOOT_SEED, hits

# PRIMARY RULE, fixed before any sealed clip was scored
MIN_GAIN = 2.0          # pooled top-1 gain, V2 minus baseline, percentage points: at least this
MIN_LOW = 0.0           # and the lower end of its 95% interval strictly above this
RULE = (f"PASS if the pooled top-1 gain (V2 minus baseline) is at least +{MIN_GAIN:.1f} points AND the 95% lower bound is above {MIN_LOW:.0f}; otherwise FAIL.")
# secondary, reported only
BIG, LOSS = 250, 3.0                    # signers with at least BIG clips; top-1 loss of more than LOSS points
LEFT_MIN, LEFT_FACTOR = 30.0, 2.0       # left-lean: left-dominant share above LEFT_MIN % and above LEFT_FACTOR x the right-dominant share

INDEX = DATA / "sealed_signers_index.csv"
INDEX_SHA256 = "23548639dacfa51f80dfd4660b45ce8c02b2bba4aacb12659fdf15c027cd68a7"
POSES = DATA / "sealed_signers" / "poses"
REPORT = DEMO / "results_mirror_confirm.txt"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
# lines of the imported scripts that are inline there (not functions) and are therefore written again below
V2_LINE = '"V2 mean of original and mirrored logits": (L0 + LM) / 2,'
HAND_LINE = "left = valid & (L > hd.RATIO * R); right = valid & (R > hd.RATIO * L)"

development_clips_of = mt.clips_of


def use_sealed(ids):
    """Point mirror_tta's scoring functions at the sealed clips and at this script's progress folder."""
    mt.PROGRESS = DATA / "mirror_confirm_progress"
    mt.SETS["sealed"] = (INDEX, POSES)
    mt.clips_of = lambda tag: ids if tag == "sealed" else development_clips_of(tag)


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")


def preflight(vocab):
    raw = vocab.read_bytes()
    rows = read_csv(INDEX)
    signer = np.array([r["signer"] for r in rows])
    names = sorted(set(signer.tolist()), key=mt.g1.number)
    checks = [(f"vocab.json SHA256 equals {VOCAB_SHA256}", hashlib.sha256(raw).hexdigest() == VOCAB_SHA256),
              (f"data\\sealed_signers_index.csv is the file written by extract_sealed_signers.py (SHA256 {INDEX_SHA256})", mt.sha(INDEX) == INDEX_SHA256),
              ("6 signers with 300 clips each: " + ", ".join(f"{s} {int((signer == s).sum())}" for s in names),
               len(names) == 6 and all(int((signer == s).sum()) == 300 for s in names) and len({r["clip_id"] for r in rows}) == 1800)]
    d = np.load(mt.SETS["test"][0])
    again = mt.score_batch("test", 0)["orig"]
    saved, y = d["logits"][:mt.BATCH], d["true_idx"][:mt.BATCH]
    diff = float(np.abs(again - saved).max())
    same = all(np.array_equal(a, b) for a, b in zip(hits(again, y), hits(saved, y)))
    checks.append((f"the pipeline reproduces the saved logits of the first 50 clips of P15 (data\\features_test_signers.npz): top-1 and top-5 hits identical "
                   f"clip by clip; maximum absolute logit difference {diff:.2g}", same and diff < 1e-9 and set(d["signer"][:mt.BATCH].tolist()) == {"P15"}))
    hw_source, mt_source = inspect.getsource(hw.main), inspect.getsource(mt.main)
    checks.append(("the V2 line of mirror_tta.py and the left/right line of handedness_wrist.py are as written again here", V2_LINE in mt_source and HAND_LINE in hw_source))
    check(checks)
    return rows, names, checks


def handedness(ids):
    """(left-dominant %, right-dominant %) by the pose-wrist measure of handedness_wrist.py (left = wrist 15, right = wrist 16)."""
    L, R = [], []
    for c in ids:
        a, scale = np.load(POSES / f"{c}.npy"), hd.analyse(POSES / f"{c}.npy")["scale"]
        L.append(hw.wrist_path(a, 15, scale)[0])
        R.append(hw.wrist_path(a, 16, scale)[0])
    L, R = np.array(L), np.array(R)
    valid = np.isfinite(L) & np.isfinite(R)
    left = valid & (L > hd.RATIO * R); right = valid & (R > hd.RATIO * L)
    return 100 * left.mean(), 100 * right.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=VOCAB, help="path to vocab.json")
    parser.add_argument("--part", help="I/N: score only every N-th batch, starting at I, then stop")
    args = parser.parse_args()
    rows, names, checks = preflight(args.vocab)
    ids = [r["clip_id"] for r in rows]
    signer = np.array([r["signer"] for r in rows])
    y = np.array([int(r["class_index"]) for r in rows])
    use_sealed(ids)
    batches = range((len(ids) + mt.BATCH - 1) // mt.BATCH)
    if args.part:
        i, n = map(int, args.part.split("/"))
        for b in batches:
            if b % n == i:
                mt.do_unit("sealed", b)
        print(f"part {args.part} finished")
        return
    parts = [mt.do_unit("sealed", b) for b in batches]
    L0 = np.concatenate([p["orig"] for p in parts])
    LM = np.concatenate([p["mir"] for p in parts])
    V2 = (L0 + LM) / 2
    readme = (DEMO / "README.md").read_text(encoding="utf-8")
    missing = sorted(p.name for p in DEMO.glob("*.py") if f"**`{p.name}`**" not in readme)
    more = [("mirroring twice returns the original landmarks exactly (every sealed clip, array_equal)", all(bool(p["exact"].all()) for p in parts)),
            ("the mirrored arrays carry the swapped blocks' and pose pairs' y values exactly", all(bool(p["swap_ok"].all()) for p in parts)),
            (f"every clip has finite logits, original and mirrored ({len(y)} clips scored, none excluded)", L0.shape == V2.shape == (len(ids), L0.shape[1]) and bool(np.isfinite(L0).all() and np.isfinite(LM).all())),
            ("all scripts in demo\\*.py are documented in README.md", not missing)]
    check(more)
    checks += more

    (b1, b5), (v1, v5) = hits(L0, y), hits(V2, y)
    d1, d5 = v1 - b1, v5 - b5
    head = f"{'group':<28}{'n':>6}{'base top-1':>11}{'V2 top-1':>10}  {'top-1 difference [95% CI]':<28}{'base top-5':>11}{'V2 top-5':>10}  top-5 difference [95% CI]"

    def line(label, m):
        if not m.any():
            return f"{label:<28}{0:>6}  (no signer)"
        c1, c5 = mt.g1.interval(d1[m])[0], mt.g1.interval(d5[m])[0]
        return (f"{label:<28}{int(m.sum()):>6}{100 * b1[m].mean():>10.2f}%{100 * v1[m].mean():>9.2f}%  {c1:<28}"
                f"{100 * b5[m].mean():>10.2f}%{100 * v5[m].mean():>9.2f}%  {c5}")

    every = np.ones(len(y), bool)
    gain = 100 * d1.sum() / len(d1)
    low = 100 * mt.g1.interval(d1)[2]
    verdict = "PASS" if gain >= MIN_GAIN and low > MIN_LOW else "FAIL"
    hand = {s: handedness([c for c, t in zip(ids, signer) if t == s]) for s in names}
    lean = [s for s in names if hand[s][0] > LEFT_MIN and hand[s][0] > LEFT_FACTOR * hand[s][1]]
    others = [s for s in names if s not in lean]
    big_losers = [(s, 100 * d1[signer == s].mean()) for s in names if (signer == s).sum() >= BIG and 100 * d1[signer == s].mean() < -LOSS]
    xmin, xmax = min(float(p["xmin"]) for p in parts), max(float(p["xmax"]) for p in parts)

    text = ["PRE-REGISTERED CONFIRMATION, SEALED SIGNERS", "",
            "Mirror test-time augmentation, variant V2 only: logits = mean of the logits on the original and on the mirrored landmarks.",
            f"{len(y)} clips of the 6 sealed test signers ({', '.join(names)}), 300 each; no clip or signer excluded. Scoring functions imported from mirror_tta.py (mirror, score_batch, do_unit).",
            f"Raw landmark x range over every detected point: min {xmin:.4f}, max {xmax:.4f}; mirrored as in mirror_tta.py (x -> 1 - x for detected points).",
            f"Differences are V2 minus baseline in percentage points, paired on the same clips; 95% bootstrap intervals over clips ({N_BOOT} resamples, seed {BOOT_SEED}).", "",
            "PRIMARY RULE (fixed before any sealed clip was scored)", RULE, "",
            f"pooled top-1 gain: {gain:+.4f} points", f"95% lower bound:   {low:+.4f} points", f"PRIMARY RESULT: {verdict}", "",
            "PER SIGNER AND POOLED", head]
    text += [line(s, signer == s) for s in names] + [line("pooled", every)]
    text += ["", "SECONDARY (reported only, not part of the rule)",
             f"pooled top-5 gain [95% CI]: {mt.g1.interval(d5)[0]}",
             f"signers with {BIG} or more clips losing more than {LOSS:.0f} points top-1: " + (", ".join(f"{s} ({v:+.2f})" for s, v in big_losers) or "none"),
             f"left-lean rule: left-dominant share above {LEFT_MIN:.0f}% and above {LEFT_FACTOR:.0f} x the right-dominant share; a clip is left-dominant if the left wrist path (pose 15) > {hd.RATIO} x the right (pose 16),",
             "right-dominant the other way round (measure of handedness_wrist.py).",
             f"{'signer':<8}{'left-dom':>10}{'right-dom':>11}  left-lean"]
    text += [f"{s:<8}{hand[s][0]:>9.1f}%{hand[s][1]:>10.1f}%  {'yes' if s in lean else 'no'}" for s in names]
    text += ["", head, line(f"left-lean ({', '.join(lean) or 'none'})", np.isin(signer, lean)), line(f"others ({', '.join(others) or 'none'})", np.isin(signer, others))]
    text += [""] + [f"PASS  {name}" for name, _ in checks]
    text += ["", "SHA256"] + [f"  {mt.sha(p)}  data\\{p.name}" for p in (INDEX, mt.SETS["test"][0])]
    text += [f"  {mt.sha(DEMO / n)}  demo\\{n}" for n in ("mirror_confirm.py", "mirror_tta.py", "handedness_wrist.py", "handedness_diag.py", "extract_sealed_signers.py",
                                                          "dataset_local.py", "extract_poses.py", "enrol_g1.py", "reliability_eval.py", "live.py")]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    if REPORT.exists():
        same = REPORT.read_bytes() == blob
        print(f"{'PASS' if same else 'FAIL'}  second run gives the same results-file hash")
        if not same:
            sys.exit("STOP: the results file differs from the first run's; not overwriting it")
    else:
        REPORT.write_bytes(blob)
        print("first run: results written; run again for the repeat check")
    print("\n".join(text))
    print(f"SHA256 {mt.sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
