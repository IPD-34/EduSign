"""Per-clip differences and bootstrap intervals for enrolment pilot v1.

    python demo/enrol_stats.py

Fitting, enrolment draws and lambda choice are enrol_pilot.py's (imported). Writes
data/enrol_pilot_perclip.npz and demo/results_enrol_pilot_stats.txt, only if the self-checks pass.
Signers are fitted one at a time, single-threaded as in the pilot (low memory). Each finished signer
is kept in the system temp folder, so an interrupted run resumes where it stopped.
"""
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

import enrol_pilot as pilot
from reliability_eval import N_BOOT, SEED, boot_ci, hits

PERCLIP = pilot.DATA / "enrol_pilot_perclip.npz"
OUT = DEMO / "results_enrol_pilot_stats.txt"
UNCHECKED = Path(tempfile.gettempdir()) / "enrol_pilot_perclip_unchecked.npz"   # only if a check fails
PROGRESS = Path(tempfile.gettempdir()) / "enrol_pilot_progress"
KS = (5, 10)
FIELDS = ("clip_id", "signer", "K", "draw", "baseline_top1", "enrolled_top1", "baseline_top5", "enrolled_top5")


def eval_positions(word, index, k, draw):
    """(enrolled positions, evaluation positions) for one signer and draw, as in the pilot."""
    enrolled = index[pilot.enrolment(word[index], k, draw)]
    words = set(word[enrolled])
    evaluate = np.array([i for i in index if word[i] not in words and i not in set(enrolled)])
    assert len(words) == k and not words & set(word[evaluate]), "enrolled word in the evaluation set"
    return enrolled, evaluate


def usable(word, signer, k):
    for name in sorted(set(signer), key=lambda s: int(s[1:])):
        index = np.flatnonzero(signer == name)
        if len(index) >= k + pilot.MIN_EVAL and pilot.enrolment(word[index], k, 0) is not None:
            yield name, index


def start_worker():
    global FC, DATA_
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    DATA_ = dict(np.load(pilot.FEATURES))
    FC = pilot.load_model()[0].decoder.classifier
    FC.eval()
    for p in FC.parameters():
        p.requires_grad_(False)


def run_signer(job):
    k, name = job
    feats = torch.from_numpy(DATA_["feats"])
    logits, y, word = DATA_["logits"], DATA_["true_idx"], DATA_["word_key"]
    saved1, saved5 = hits(logits, y)
    index = np.flatnonzero(DATA_["signer"] == name)
    rows = []
    for draw in range(pilot.DRAWS):
        enrolled, evaluate = eval_positions(word, index, k, draw)
        f_enrol, y_enrol = feats[enrolled], torch.from_numpy(y[enrolled])
        lam = pilot.choose_lambda(FC, f_enrol, y_enrol)
        e1, e5 = hits(pilot.apply(FC, feats[evaluate], *pilot.fit(FC, f_enrol, y_enrol, lam)), y[evaluate])
        rows += [(str(DATA_["clip_id"][i]), name, k, draw, int(saved1[i]), int(e1[j]), int(saved5[i]), int(e5[j]))
                 for j, i in enumerate(evaluate)]
    print(f"K={k} {name} done", file=sys.stderr, flush=True)
    return rows


def expected_rows(data):
    word, signer = data["word_key"], data["signer"]
    return sum(len(eval_positions(word, index, k, d)[1])
               for k in KS for _, index in usable(word, signer, k) for d in range(pilot.DRAWS))


def per_clip_rows():
    """The saved npz bytes: loaded if the row count matches, otherwise refitted."""
    data = dict(np.load(pilot.FEATURES))
    want = expected_rows(data)
    for path in (PERCLIP, UNCHECKED):
        if path.exists():
            if len(np.load(path)["clip_id"]) == want:
                print(f"loaded {path} ({want} rows)", file=sys.stderr)
                return path.read_bytes()
            if path == PERCLIP:
                sys.exit(f"STOP: {PERCLIP} exists with a different row count; not overwriting it")
    PROGRESS.mkdir(exist_ok=True)
    stamp = hashlib.sha256(pilot.FEATURES.read_bytes() + Path(pilot.__file__).read_bytes()).hexdigest()[:12]
    rows, started = [], False
    for k in KS:
        for name, _ in usable(data["word_key"], data["signer"], k):
            saved = PROGRESS / f"{stamp}_K{k}_{name}.json"
            if saved.exists():
                block = [tuple(row) for row in json.loads(saved.read_text(encoding="utf-8"))]
            else:
                if not started:
                    start_worker()
                    started = True
                block = run_signer((k, name))
                temporary = saved.with_suffix(".tmp")
                temporary.write_text(json.dumps(block), encoding="utf-8")
                temporary.replace(saved)
            rows += block
    if len(rows) != want:
        sys.exit(f"STOP: {len(rows)} rows, expected {want}")
    buffer = io.BytesIO()
    np.savez(buffer, **{name: np.array(column) for name, column in zip(FIELDS, zip(*rows))})
    return buffer.getvalue()


def pilot_pooled():
    """{K: (base top-1, enr top-1, base top-5, enr top-5)} as strings, from the pilot's table."""
    found, k = {}, None
    for line in pilot.OUT.read_text(encoding="utf-8").splitlines():
        if line.startswith("K = "):
            k = int(line[4:])
        elif line.startswith("POOLED") and k in KS:
            b1, b5, e1, e5 = [v.rstrip("%") for v in line.split()[-4:]]
            found[k] = (b1, e1, b5, e5)
    return found


def interval(values):
    mean, low, high = boot_ci(values)
    return f"{100 * mean:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]", float(high - low)


def main():
    torch.set_num_threads(1)
    blob = per_clip_rows()
    t = np.load(io.BytesIO(blob))
    lines, zero_width, identical, mismatches = [], [], [], []
    say = lines.append
    say("ENROLMENT PILOT v1: per-clip differences, enrolled minus baseline, in percentage points")
    say("For each clip the difference is averaged over the draws in which it was evaluated; means are over clips.")
    say(f"95% bootstrap intervals: {N_BOOT} resamples, seed {SEED}. CLIPS are resampled, not signers.")
    say("(These means weight each clip equally; the pilot's pooled figures weight each clip-draw equally.)")

    reference = pilot_pooled()
    for k in KS:
        m = t["K"] == k
        mine = tuple(f"{100 * t[n][m].mean():.2f}" for n in
                     ("baseline_top1", "enrolled_top1", "baseline_top5", "enrolled_top5"))
        if mine != reference.get(k):
            mismatches.append(f"K={k}: here {mine}, pilot table {reference.get(k)}")

        clips = np.unique(t["clip_id"][m])
        owner, diff = {}, {1: [], 5: []}
        for clip in clips:
            c = m & (t["clip_id"] == clip)
            owner[clip] = str(t["signer"][c][0])
            for n in (1, 5):
                diff[n].append((t[f"enrolled_top{n}"][c] - t[f"baseline_top{n}"][c]).mean())
        diff = {n: np.array(v) for n, v in diff.items()}
        owners = np.array([owner[c] for c in clips])

        say("")
        say(f"K = {k}: {len(clips)} distinct evaluation clips, {int(m.sum())} clip-draw outcomes")
        say(f"  pooled outcomes, baseline -> enrolled: top-1 {mine[0]}% -> {mine[1]}%, top-5 {mine[2]}% -> {mine[3]}%")
        for n in (1, 5):
            text, width = interval(diff[n])
            say(f"  pooled mean difference top-{n}: {text}")
            if not width > 0:
                (identical if np.ptp(diff[n]) == 0 else zero_width).append(f"K={k} pooled top-{n}")
        say(f"  {'signer':<7}{'clips':>6}   {'top-1 difference [95% CI]':<30}{'top-5 difference [95% CI]'}")
        tally = {1: [0, 0, 0], 5: [0, 0, 0]}
        for name in sorted(set(owners), key=lambda s: int(s[1:])):
            own = owners == name
            cells = []
            for n in (1, 5):
                text, width = interval(diff[n][own])
                cells.append(text)
                mean = diff[n][own].mean()
                tally[n][0 if mean > 1e-12 else 1 if mean < -1e-12 else 2] += 1
                if not width > 0:
                    (identical if np.ptp(diff[n][own]) == 0 else zero_width).append(f"K={k} {name} top-{n}")
            say(f"  {name:<7}{own.sum():>6}   {cells[0]:<30}{cells[1]}")
        for n in (1, 5):
            say(f"  signers by mean top-{n} difference: {tally[n][0]} improve, {tally[n][1]} worse, "
                f"{tally[n][2]} unchanged")

    say("")
    say(f"Intervals of zero width because every clip in the group has the same difference: {len(identical)}"
        + "".join(f"\n  {item}" for item in identical))
    table = "\n".join(lines) + "\n"
    print(table, end="")
    checks = [("pooled baseline/enrolled top-1/top-5 per K equal results_enrol_pilot_v1.txt", mismatches),
              ("every interval has width > 0, unless all its differences are identical", zero_width)]
    for name, problems in checks:
        print(f"{'FAIL' if problems else 'PASS'}  {name}" + "".join(f"\n      {p}" for p in problems))
    if mismatches or zero_width:
        UNCHECKED.write_bytes(blob)
        sys.exit(f"STOP: self-check failed, nothing written in the project (fits kept in {UNCHECKED})")

    if not PERCLIP.exists():
        PERCLIP.write_bytes(blob)
    OUT.write_bytes(table.encode("utf-8"))
    for path in (OUT, PERCLIP):
        print(f"SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")


if __name__ == "__main__":
    main()
