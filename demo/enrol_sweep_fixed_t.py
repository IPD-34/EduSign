"""EXPLORATORY, POST-HOC fixed-lambda sweep rerun with a positive temperature; the G1 verdict is not affected.
    python demo/enrol_sweep_fixed_t.py [--part I/N]
enrol_sweep.py's design (imported constants; enrol_pilot.enrolment for the draws; same evaluation sets and bootstrap),
with the fit of enrol_fixed_t.py (T = exp(tau)). For every fit the ORIGINAL fit (free T) is run as well, on the same
clips, so that the original and corrected results can be compared fit by fit; the original numbers are also read from
demo/results_enrol_sweep.txt and the recomputed original numbers are checked against them. Each (K, signer) unit is saved
in data/enrol_sweep_fixed_t_progress/ (resumable; --part I/N runs every N-th unit, then stops). Writes
demo/results_enrol_sweep_fixed_t.txt. Run twice: the second run checks that the results file has the same hash.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_fixed_t as ft
import enrol_pilot as pilot
import enrol_sweep as sweep
from reliability_eval import N_BOOT, SEED as BOOT_SEED, hits

PROGRESS = pilot.DATA / "enrol_sweep_fixed_t_progress"
REPORT = DEMO / "results_enrol_sweep_fixed_t.txt"
ORIGINAL = DEMO / "results_enrol_sweep.txt"
KS, LAMBDAS, DRAWS = sweep.KS, sweep.LAMBDAS, sweep.DRAWS
CELL = re.compile(r"[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]")
KNOWN_NEGATIVE = {(10, "P15", 100.0, 5), (10, "P15", 1000.0, 5), (10, "P48", 10.0, 1), (10, "P49", 1.0, 6)}   # diag_negative_t.py
W = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start():
    if W:
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = dict(np.load(sweep.FEATURES))
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    base1, base5 = hits(data["logits"], data["true_idx"])
    W.update(data=data, fc=fc, frozen=[p.clone() for p in fc.parameters()], feats=torch.from_numpy(data["feats"]),
             base1=base1, base5=base5)


def draw_sets(k, name, draw):
    data = W["data"]
    word = data["word_key"]
    index = np.flatnonzero(data["signer"] == name)
    enrolled = index[pilot.enrolment(word[index], k, draw)]
    words, chosen = set(word[enrolled].tolist()), set(enrolled.tolist())
    evaluate = np.array([i for i in index if word[i] not in words and int(i) not in chosen])
    assert len(enrolled) == k == len(words), "enrolment is not K clips of K distinct words"
    assert not chosen & set(evaluate.tolist()), "an enrolled clip is in the evaluation set"
    assert not words & set(word[evaluate].tolist()), "an enrolled word is in the evaluation set"
    assert len(evaluate) == sum(word[i] not in words for i in index), "evaluation set is not all clips whose word is not enrolled"
    return enrolled, evaluate


def run_fit(k, name, draw, lam):
    """Corrected and original fit of one (K, signer, lambda, draw): outcomes on the evaluation clips and both T."""
    data, fc, feats = W["data"], W["fc"], W["feats"]
    y = data["true_idx"]
    enrolled, evaluate = draw_sets(k, name, draw)
    f, labels = feats[enrolled], torch.from_numpy(y[enrolled])
    out = {}
    for tag, fit in (("n", ft.checked_fit), ("o", ft.original_fit)):
        s, b, T = fit(fc, f, labels, lam)
        e1, e5 = hits(pilot.apply(fc, feats[evaluate], s, b, T), y[evaluate])
        out[tag + "1"], out[tag + "5"], out["t" + tag] = [int(v) for v in e1], [int(v) for v in e5], float(T)
    return out


def do_unit(stamp, k, name):
    path = PROGRESS / f"{stamp}_K{k}_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    start()
    unit = {}
    for draw in range(DRAWS):
        for lam in LAMBDAS:
            unit[f"{draw}_{lam:g}"] = run_fit(k, name, draw, lam)
        print(f"K={k} {name} draw {draw + 1}/{DRAWS}", file=sys.stderr, flush=True)
    assert all(torch.equal(a, b) for a, b in zip(W["frozen"], W["fc"].parameters())), "FC weights changed"
    PROGRESS.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(unit), encoding="utf-8")
    temporary.replace(path)
    return unit


def parse_original(text):
    lines, cells = text.splitlines(), {}
    for i, line in enumerate(lines):
        m = re.match(r"K = (\d+), lambda = ([\d.]+): \d+ distinct evaluation clips", line)
        if m:
            for row in lines[i + 2:i + 8]:
                found = CELL.findall(row)
                assert len(found) == 2, row
                cells[int(m.group(1)), float(m.group(2)), row.split()[0]] = tuple(found)
    assert len(cells) == len(KS) * len(LAMBDAS) * 6
    return cells


def aggregate(units, names, stamp):
    start()
    data = W["data"]
    y, signer = data["true_idx"], data["signer"]
    base1, base5 = W["base1"], W["base5"]
    identity = pilot.apply(W["fc"], W["feats"], torch.ones(256), torch.zeros(256), torch.ones(()))
    p1, p5 = hits(identity, y)
    # per (K, lambda, signer): per-clip mean differences, corrected and original; per-fit comparison
    clip = {}
    fits = []
    overlap_ok = True
    for k in KS:
        for name in names:
            for draw in range(DRAWS):
                _, evaluate = draw_sets(k, name, draw)
                for lam in LAMBDAS:
                    r = units[k, name][f"{draw}_{lam:g}"]
                    overlap_ok &= len(r["n1"]) == len(evaluate) == len(r["o1"])
                    store = clip.setdefault((k, lam, name), {})
                    for j, i in enumerate(evaluate):
                        c = store.setdefault(int(i), [[], [], [], []])
                        c[0].append(r["n1"][j] - base1[i]); c[1].append(r["n5"][j] - base5[i])
                        c[2].append(r["o1"][j] - base1[i]); c[3].append(r["o5"][j] - base5[i])
                    fits.append(dict(k=k, name=name, lam=lam, draw=draw, tn=r["tn"], to=r["to"], n=len(evaluate),
                                     dn=100 * (np.array(r["n1"]) - base1[evaluate]).mean(), do=100 * (np.array(r["o1"]) - base1[evaluate]).mean(),
                                     dn5=100 * (np.array(r["n5"]) - base5[evaluate]).mean(), do5=100 * (np.array(r["o5"]) - base5[evaluate]).mean(),
                                     f1=int((np.array(r["n1"]) != np.array(r["o1"])).sum()), f5=int((np.array(r["n5"]) != np.array(r["o5"])).sum())))
    sample = []
    for k in KS:
        for lam in LAMBDAS:
            again = run_fit(k, names[0], 0, lam)
            sample.append(again == units[k, names[0]][f"0_{lam:g}"])
    negative = [f for f in fits if f["to"] <= 0]
    rest = [f for f in fits if f["to"] > 0]
    found = {(f["k"], f["name"], f["lam"], f["draw"]) for f in negative}
    new_bad = [f for f in fits if f["tn"] <= 0]
    original_cells = parse_original(ORIGINAL.read_text(encoding="utf-8"))
    table, mismatch = {}, 0
    for (k, lam, name), store in clip.items():
        pass
    done_ok = all(sum(1 for f in fits if (f["k"], f["name"], f["lam"]) == (k, n, lam)) == DRAWS for k in KS for n in names for lam in LAMBDAS)
    checks_head = [
        ("K = 0 path equals the saved logits' top-1 and top-5, clip by clip, on all 1500 clips",
         bool(np.array_equal(p1, base1) and np.array_equal(p5, base5))),
        (f"K = 0 baseline pooled top-1 = {int(base1.sum())}/1500 (required 905/1500)", int(base1.sum()) == 905 and len(y) == 1500),
        (f"enrolment and evaluation clips never overlap and no enrolled word is in an evaluation set "
         f"({len(KS) * len(names) * DRAWS} draws, every K and signer; asserted)", bool(overlap_ok)),
        (f"T > 0 in every corrected fit: {len(fits)} fits, {len(new_bad)} with T <= 0; smallest fitted T "
         f"{min(f['tn'] for f in fits):.5f}", not new_bad),
        (f"every (K, lambda, signer) has results from exactly {DRAWS} draws ({len(KS) * len(LAMBDAS) * len(names)} cells)", done_ok),
        ("the fits whose ORIGINAL T <= 0 are exactly the 4 listed by diag_negative_t.py", found == KNOWN_NEGATIVE),
        ("a fresh run of draw 0 of the first signer for every K and lambda equals the saved results", all(sample)),
        ("FC weights unchanged (asserted in every unit)", True)]
    text_cells = {}
    lines = []
    ok_recompute = True
    for k in KS:
        for lam in LAMBDAS:
            ids = {}
            block = [f"K = {k}, lambda = {lam:g}",
                     f"{'signer':<8}{'top-1 original':<28}{'top-1 corrected':<28}{'top-5 original':<28}top-5 corrected"]
            pooled = {i: [] for i in range(4)}
            for name in names + ["pooled"]:
                if name == "pooled":
                    arrays = [np.concatenate([np.array([np.mean(c[i]) for c in clip[k, lam, n].values()]) for n in names]) for i in range(4)]
                else:
                    arrays = [np.array([np.mean(c[i]) for c in clip[k, lam, name].values()]) for i in range(4)]
                cells = [sweep.interval(a) for a in arrays]          # new1, new5, old1, old5
                ok_recompute &= (cells[2], cells[3]) == original_cells[k, lam, name]
                block.append(f"{name:<8}{original_cells[k, lam, name][0]:<28}{cells[0]:<28}{original_cells[k, lam, name][1]:<28}{cells[1]}")
                text_cells[k, lam, name] = cells
            lines += [""] + block
    checks = checks_head + [("the recomputed original results (free T) equal the cells of results_enrol_sweep.txt, every K, lambda, signer, pooled and per signer, top-1 and top-5", ok_recompute)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    def gap(group):
        return (f"{len(group)} fits; fits with different top-1 outcomes on at least one clip: {sum(f['f1'] > 0 for f in group)}; "
                f"clip outcomes that differ: top-1 {sum(f['f1'] for f in group)} of {sum(f['n'] for f in group)}, "
                f"top-5 {sum(f['f5'] for f in group)} of {sum(f['n'] for f in group)}; "
                f"max |top-1 difference corrected - original| on one fit {max(abs(f['dn'] - f['do']) for f in group):.2f} points, "
                f"max |top-5| {max(abs(f['dn5'] - f['do5']) for f in group):.2f} points")
    text = ["EXPLORATORY, POST-HOC; the G1 verdict is not affected", "",
            "FIXED-LAMBDA SWEEP WITH A POSITIVE TEMPERATURE, 5 TEST SIGNERS (1,500 clips). No pass/fail decision.", "",
            "The only change to enrol_sweep.py: T = exp(tau), tau a free scalar initialised to 0 (T starts at 1), instead of a free T.",
            f"Same K in {list(KS)}, lambda in {list(LAMBDAS)} fixed, {DRAWS} draws, seed 42 + draw, evaluation sets and bootstrap",
            f"({N_BOOT} resamples, seed {BOOT_SEED}, clips resampled). Differences are enrolled minus baseline, percentage points.",
            "'original' = demo/results_enrol_sweep.txt (free T), recomputed here and checked equal; 'corrected' = T = exp(tau).", "",
            "diff of the copy against the original source lines:"] + ft.source_diff()
    text += ["", "SUMMARY: pooled top-1 difference [95% CI], original -> corrected, rows K, columns lambda"]
    text += [f"{'K':<5}" + "".join(f"lambda {lam:g}" .ljust(60) for lam in LAMBDAS)]
    text += [f"{k:<5}" + "".join(f"{text_cells[k, lam, 'pooled'][2]} -> {text_cells[k, lam, 'pooled'][0]}".ljust(60) for lam in LAMBDAS) for k in KS]
    text += ["", "SUMMARY: pooled top-5 difference [95% CI], original -> corrected"]
    text += [f"{'K':<5}" + "".join(f"lambda {lam:g}".ljust(60) for lam in LAMBDAS)]
    text += [f"{k:<5}" + "".join(f"{text_cells[k, lam, 'pooled'][3]} -> {text_cells[k, lam, 'pooled'][1]}".ljust(60) for lam in LAMBDAS) for k in KS]
    text += ["", "TEMPERATURE", f"{len(fits)} fits per version (K x lambda x signer x draw); corrected fits with T <= 0: {len(new_bad)}; "
             f"original fits with T <= 0: {len(negative)}, per K: " + ", ".join(f"K={k}: {sum(f['k'] == k for f in negative)}" for k in KS)
             + "; per lambda: " + ", ".join(f"{lam:g}: {sum(f['lam'] == lam for f in negative)}" for lam in LAMBDAS)]
    for f in negative:
        text.append(f"  (K={f['k']}, {f['name']}, lambda {f['lam']:g}, draw {f['draw']}): original T {f['to']:.5f}, corrected T {f['tn']:.5f}; "
                    f"top-1 difference on this draw {f['do']:+.2f} -> {f['dn']:+.2f} points, top-5 {f['do5']:+.2f} -> {f['dn5']:+.2f}")
    text += ["", "FIT BY FIT: corrected against original, fits whose original T > 0 (the other 996 fits)",
             "  " + gap(rest), "  These fits are not identical: the trajectory changes slightly when T = exp(tau).",
             "", "FIT BY FIT: the 4 fits whose original T <= 0", "  " + gap(negative)]
    text += lines + [""] + [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    text += ["", "SHA256", f"  {sha(sweep.FEATURES)}  data\\features_test_signers.npz", f"  {sha(ORIGINAL)}  demo\\results_enrol_sweep.txt"]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("enrol_sweep_fixed_t.py", "enrol_fixed_t.py", "enrol_sweep.py", "enrol_pilot.py")]
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", help="I/N: run only every N-th unit, starting at I, then stop")
    args = parser.parse_args()
    data = np.load(sweep.FEATURES)
    names = sorted(set(data["signer"].tolist()), key=lambda s: int(s[1:]))
    assert (pilot.SEED, pilot.DRAWS) == (42, DRAWS)
    ft.install()
    print("\n".join(ft.source_diff()))
    stamp = hashlib.sha256(sweep.FEATURES.read_bytes() + Path(pilot.__file__).read_bytes() + Path(ft.__file__).read_bytes()
                           + repr((KS, LAMBDAS, DRAWS)).encode()).hexdigest()[:12]
    todo = [(k, n) for k in sorted(KS, reverse=True) for n in names]
    if args.part:
        i, n = map(int, args.part.split("/"))
        todo = [u for j, u in enumerate(todo) if j % n == i]
    units = {u: do_unit(stamp, *u) for u in todo}
    if args.part:
        print(f"part {args.part}: {len(todo)} units finished")
        return
    text = aggregate(units, names, stamp)
    blob = text.encode("utf-8")
    if REPORT.exists():
        same = REPORT.read_bytes() == blob
        print(f"{'PASS' if same else 'FAIL'}  second run gives the same results-file hash")
        if not same:
            sys.exit("STOP: the results file differs from the first run's; not overwriting it")
    else:
        REPORT.write_bytes(blob)
        print("first run: results written; run again for the repeat check")
    print(text)
    print(f"SHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
