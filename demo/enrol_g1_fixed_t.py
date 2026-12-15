"""G1 rerun with the temperature kept positive (T = exp(tau), enrol_fixed_t.py); the only change to enrol_g1.py's method.
    python demo/enrol_g1_fixed_t.py [--part I/N]
enrol_g1.py is imported and its run_draw, start and per_clip are used as they are; enrol_fixed_t.install() replaces
pilot.fit and pilot.apply first, so choose_lambda (leave-one-out) and the final fit both use the positive T. Same
signers, K in {5, 10, 20}, 10 draws, seed 42 + draw, lambda grid, word_key rule, evaluation sets, bootstrap and
G1 rule as enrol_g1.py. The original numbers are read from demo/results_enrol_g1.txt and its cached units
(data/enrol_g1_progress/), and shown beside the corrected ones. Each (K, signer) unit is saved in
data/enrol_g1_fixed_t_progress/ (resumable; --part I/N runs every N-th unit, then stops). Writes
data/enrol_g1_fixed_t_perclip.npz (local only) and demo/results_enrol_g1_fixed_t.txt. Run twice: the second run checks
that the results file has the same hash.
"""
import argparse
import collections
import hashlib
import io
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
import enrol_g1 as g1
import enrol_pilot as pilot
from enrol_features_test_signers import npz_bytes
from reliability_eval import N_BOOT, SEED as BOOT_SEED, hits

PROGRESS = g1.DATA / "enrol_g1_fixed_t_progress"
PERCLIP = g1.DATA / "enrol_g1_fixed_t_perclip.npz"
REPORT = DEMO / "results_enrol_g1_fixed_t.txt"
ORIGINAL = DEMO / "results_enrol_g1.txt"
KS, LAMBDAS, DRAWS, SIGNERS, CLIPS = g1.KS, g1.LAMBDAS, g1.DRAWS, g1.SIGNERS, g1.CLIPS
CELL = re.compile(r"[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def old_stamp():
    return hashlib.sha256(g1.FEATURES.read_bytes() + Path(pilot.__file__).read_bytes()
                          + repr((KS, LAMBDAS, DRAWS, CLIPS)).encode()).hexdigest()[:12]


def new_stamp():
    return hashlib.sha256(g1.FEATURES.read_bytes() + Path(pilot.__file__).read_bytes() + Path(ft.__file__).read_bytes()
                          + repr((KS, LAMBDAS, DRAWS, CLIPS)).encode()).hexdigest()[:12]


def unit_path(stamp, k, name):
    return PROGRESS / f"{stamp}_K{k}_{name}.json"


def do_unit(stamp, k, name, previous):
    path = unit_path(stamp, k, name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    g1.start()
    W = g1.W
    old_rows, old_lams = g1.load_unit(g1.unit_path(previous, k, name))
    data, fc, feats = W["data"], W["fc"], W["feats"]
    y, word = data["true_idx"], data["word_key"]
    index = np.flatnonzero(data["signer"] == name)
    unit = {"rows": [], "lams": [], "fits": [], "min_t": [], "t_old": []}
    for draw in range(DRAWS):
        ft.RECORD.clear()
        rows, lam = g1.run_draw(k, name, draw)
        unit["rows"] += rows
        unit["lams"].append(lam)
        unit["fits"].append(len(ft.RECORD))
        unit["min_t"].append(min(ft.RECORD))
        enrolled = index[pilot.enrolment(word[index], k, draw)]
        unit["t_old"].append(float(ft.original_fit(fc, feats[enrolled], torch.from_numpy(y[enrolled]), old_lams[draw])[2]))
        print(f"K={k} {name} draw {draw + 1}/{DRAWS} lambda {lam:g}", file=sys.stderr, flush=True)
    assert all(torch.equal(a, b) for a, b in zip(W["frozen"], W["fc"].parameters())), "FC weights changed"
    PROGRESS.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(unit), encoding="utf-8")
    temporary.replace(path)
    return unit


def parse_original(text):
    """(K, signer or pooled) -> (top-1 cell, top-5 cell); lambda count lines; decision lines."""
    lines, cells, k = text.splitlines(), {}, None
    for i, line in enumerate(lines):
        m = re.match(r"K = (\d+): \d+ distinct evaluation clips", line)
        if m:
            k = int(m.group(1))
            for row in lines[i + 2:i + 8]:
                found = CELL.findall(row)
                assert len(found) == 2, row
                cells[k, row.split()[0]] = tuple(found)
    counts = [l for l in lines if re.match(r"K = \d+: 0\.1: ", l)]
    decision = [l for l in lines if l.startswith(("  FAIL  ", "  PASS  ", "  G1 "))]
    assert len(counts) == 3 and len(decision) == 4 and len(cells) == 18
    return cells, counts, decision


def aggregate(units, names, previous):
    g1.start()
    W = g1.W
    data = W["data"]
    rows = [tuple(r) for k in KS for n in names for r in units[k, n]["rows"]]
    lam_value = [x for k in KS for n in names for x in units[k, n]["lams"]]
    blob = npz_bytes({**{f: np.array(c) for f, c in zip(g1.FIELDS, zip(*rows))},
                      "lam_K": np.array([k for k in KS for _ in names for _ in range(DRAWS)]),
                      "lam_signer": np.array([n for _ in KS for n in names for _ in range(DRAWS)]),
                      "lam_draw": np.array([d for _ in KS for _ in names for d in range(DRAWS)]),
                      "lam_value": np.array(lam_value),
                      "fits": np.array([x for k in KS for n in names for x in units[k, n]["fits"]]),
                      "min_t": np.array([x for k in KS for n in names for x in units[k, n]["min_t"]]),
                      "t_old_final_fit": np.array([x for k in KS for n in names for x in units[k, n]["t_old"]])})
    t = dict(np.load(io.BytesIO(blob)))
    y, signer = data["true_idx"], data["signer"]
    identity = pilot.apply(W["fc"], W["feats"], torch.ones(256), torch.zeros(256), torch.ones(()))
    p1, p5 = hits(identity, y)
    per_signer = {n: (int(W["saved1"][signer == n].sum()), int((signer == n).sum())) for n in names}

    def expected_evaluation(k, n, d):
        index = np.flatnonzero(signer == n)
        words = set(data["word_key"][index[pilot.enrolment(data["word_key"][index], k, d)]].tolist())
        return sum(w not in words for w in data["word_key"][index].tolist())
    sizes = all(int(((t["K"] == k) & (t["signer"] == n) & (t["draw"] == d) & (t["role"] == 1)).sum()) == k
                and int(((t["K"] == k) & (t["signer"] == n) & (t["draw"] == d) & (t["role"] == 0)).sum()) == expected_evaluation(k, n, d)
                for k in KS for n in names for d in range(DRAWS))
    done = {(k, n): sorted(set(t["draw"][(t["K"] == k) & (t["signer"] == n)].tolist())) for k in KS for n in names}
    clip_signer = dict(zip(data["clip_id"].tolist(), signer.tolist()))
    sample, before = [], len(ft.RECORD)
    for k in KS:
        again, lam = g1.run_draw(k, names[0], 0)
        saved = [tuple(r) for r in units[k, names[0]]["rows"] if r[3] == 0]
        sample.append(again == saved and lam == units[k, names[0]]["lams"][0])
    used_fixed_fit_in_loo = len(ft.RECORD) > before

    # ---- original (cached units of enrol_g1.py) against corrected, draw by draw
    gap = {"neg": [], "pos": []}
    for k in KS:
        for n in names:
            old_rows, old_lams = g1.load_unit(g1.unit_path(previous, k, n))
            for d in range(DRAWS):
                a = [r for r in old_rows if r[3] == d and r[4] == 0]
                b = [tuple(r) for r in units[k, n]["rows"] if r[3] == d and r[4] == 0]
                assert [r[0] for r in a] == [r[0] for r in b], "evaluation clips differ between original and corrected"
                o1, n1 = np.array([r[6] for r in a]), np.array([r[6] for r in b])
                o5, n5 = np.array([r[8] for r in a]), np.array([r[8] for r in b])
                b1, b5 = np.array([r[5] for r in a]), np.array([r[7] for r in a])
                item = dict(k=k, name=n, draw=d, t_old=units[k, n]["t_old"][d], lam_old=old_lams[d], lam_new=units[k, n]["lams"][d],
                            d_old=100 * (o1 - b1).mean(), d_new=100 * (n1 - b1).mean(),
                            d5_old=100 * (o5 - b5).mean(), d5_new=100 * (n5 - b5).mean(),
                            flips1=int((o1 != n1).sum()), flips5=int((o5 != n5).sum()), n=len(a))
                gap["neg" if item["t_old"] <= 0 else "pos"].append(item)
    all_fits = int(t["fits"].sum())
    non_positive = int((t["min_t"] <= 0).sum())
    checks = [
        ("K = 0 path equals the saved logits' top-1 and top-5, clip by clip, on all 1500 clips",
         bool(np.array_equal(p1, W["saved1"]) and np.array_equal(p5, W["saved5"]))),
        (f"K = 0 baseline pooled top-1 = {int(W['saved1'].sum())}/1500 (required 905/1500); per signer "
         + ", ".join(f"{n} {a}/{b}" for n, (a, b) in per_signer.items()), int(W["saved1"].sum()) == 905 and len(y) == 1500),
        ("enrolment and evaluation clips never overlap and no enrolled word is in an evaluation set (asserted in every one of "
         f"{len(KS) * len(names) * DRAWS} draws)", True),
        (f"T > 0 in every fit: {all_fits} fits (leave-one-out fits and final fits, asserted when each fit was made), "
         f"{non_positive} draws with a fit at T <= 0; smallest fitted T {float(t['min_t'].min()):.5f}", non_positive == 0),
        (f"every signer has exactly {DRAWS} draws for each K, with K enrolled clips and all clips whose word_key is not enrolled as evaluation",
         all(d == list(range(DRAWS)) for d in done.values()) and sizes),
        ("every row's signer is the signer of its clip in the features file",
         all(clip_signer[c] == s for c, s in zip(t["clip_id"].tolist(), t["signer"].tolist()))),
        ("a fresh run of draw 0 of the first signer for each K equals the saved rows and lambda, and runs through the positive-T fit", all(sample) and used_fixed_fit_in_loo),
        ("FC weights unchanged (asserted in every unit)", True)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    orig_cells, orig_counts, orig_decision = parse_original(ORIGINAL.read_text(encoding="utf-8"))
    text = ["G1 ENROLMENT EVALUATION RERUN WITH A POSITIVE TEMPERATURE, 5 TEST SIGNERS (1,500 clips)", "",
            "The only change to enrol_g1.py's method: T = exp(tau), tau a free scalar initialised to 0 (T starts at 1), instead of a free T.",
            f"Same K in {list(KS)}, {DRAWS} draws, seed 42 + draw, lambda grid {list(LAMBDAS)} by leave-one-out, word_key rule, evaluation sets,",
            f"bootstrap ({N_BOOT} resamples, seed {BOOT_SEED}, clips resampled) and G1 rule. Differences are enrolled minus baseline, percentage points.",
            "'original' = demo/results_enrol_g1.txt (free T); 'corrected' = this run (T = exp(tau)).", "",
            "diff of the copy against the original source lines:"] + ft.source_diff()
    results = {}
    for k in KS:
        ids, owners, diff = g1.per_clip(t, k)
        text += ["", f"K = {k}: {len(ids)} distinct evaluation clips",
                 f"{'signer':<8}{'top-1 original':<28}{'top-1 corrected':<28}{'top-5 original':<28}top-5 corrected"]
        for name in names + ["pooled"]:
            own = np.ones(len(ids), bool) if name == "pooled" else owners == name
            cells, stats = [], {}
            for n in (1, 5):
                cell, mean, low, high = g1.interval(diff[n][own])
                cells.append(cell)
                stats[n] = (mean, low, high)
            results[k, name] = stats
            o1, o5 = orig_cells[k, name]
            text.append(f"{name:<8}{o1:<28}{cells[0]:<28}{o5:<28}{cells[1]}")
        text += ["", f"K = {k}: ENROLLED WORDS, corrected (in-sample), baseline -> enrolled",
                 f"{'signer':<8}{'top-1':>20}{'top-5':>20}"]
        for name in names + ["pooled"]:
            rows_m = (t["K"] == k) & (t["role"] == 1) & (np.ones(len(t["K"]), bool) if name == "pooled" else t["signer"] == name)
            a = [f"{100 * t[f'{w}_top{n}'][rows_m].mean():.2f}%" for n in (1, 5) for w in ("baseline", "enrolled")]
            text.append(f"{name:<8}{a[0] + ' -> ' + a[1]:>20}{a[2] + ' -> ' + a[3]:>20}")
    text += ["", "CHOSEN LAMBDA (leave-one-out), counts over the 5 signers x 10 draws, grid " + ", ".join(f"{x:g}" for x in LAMBDAS)]
    for k, line in zip(KS, orig_counts):
        counts = collections.Counter(x for n in names for x in units[k, n]["lams"])
        text.append(f"original  {line}")
        text.append(f"corrected K = {k}: " + ", ".join(f"{x:g}: {counts[x]}" for x in LAMBDAS))
    text += ["", "TEMPERATURE",
             f"corrected run: {all_fits} fits, fits with T <= 0: {non_positive}; smallest fitted T {float(t['min_t'].min()):.5f}",
             "original final fits (re-fitted with the original code at the originally chosen lambda; the leave-one-out fits inside "
             "choose_lambda were not re-examined): " + str(len(gap['neg'])) + " of " + str(len(gap['neg']) + len(gap['pos'])) + " have T <= 0"]
    for g in gap["neg"]:
        text.append(f"  K={g['k']} {g['name']} draw {g['draw']}: original T {g['t_old']:.5f}, original lambda {g['lam_old']:g}, "
                    f"top-1 difference on this draw {g['d_old']:+.2f} -> {g['d_new']:+.2f} points, corrected lambda {g['lam_new']:g}")
    pos = gap["pos"]
    text += ["", "ORIGINAL AGAINST CORRECTED, draw by draw (150 draws), for the draws whose original final fit had T > 0 "
                 f"({len(pos)} draws)",
             f"  draws with a different chosen lambda: {sum(g['lam_old'] != g['lam_new'] for g in pos)}",
             f"  draws whose evaluation outcomes differ on at least one clip (top-1 or top-5): "
             f"{sum(g['flips1'] > 0 or g['flips5'] > 0 for g in pos)}",
             f"  clip-level outcomes that differ: top-1 {sum(g['flips1'] for g in pos)} of {sum(g['n'] for g in pos)}, "
             f"top-5 {sum(g['flips5'] for g in pos)} of {sum(g['n'] for g in pos)}",
             f"  maximum |top-1 difference corrected - original| on one draw: {max(abs(g['d_new'] - g['d_old']) for g in pos):.2f} points",
             f"  maximum |top-5 difference corrected - original| on one draw: {max(abs(g['d5_new'] - g['d5_old']) for g in pos):.2f} points",
             "  These runs are not identical: the fit is a different trajectory (see the counts above)."]
    mean, low, _ = results[10, "pooled"][1]
    good = [n for n in names if results[10, n][1][1] > 0]
    conditions = [(f"pooled K=10 top-1 difference >= +{g1.G1_POINTS:.1f} points", f"{100 * mean:+.4f}", 100 * mean >= g1.G1_POINTS),
                  ("pooled K=10 top-1 95% interval lower bound > 0", f"{100 * low:+.4f}", low > 0),
                  (f"at least {g1.G1_SIGNERS} of {SIGNERS} signers have a K=10 top-1 interval lower bound > 0",
                   f"{len(good)} of {SIGNERS}" + (f" ({', '.join(good)})" if good else ""), len(good) >= g1.G1_SIGNERS)]
    text += ["", "G1 DECISION, original (copied from results_enrol_g1.txt)"] + orig_decision
    text += ["", "G1 DECISION, corrected (rule fixed in advance)"]
    text += [f"  {'PASS' if ok else 'FAIL'}  {name}: {value}" for name, value, ok in conditions]
    text += [f"  G1 {'PASSES' if all(ok for *_, ok in conditions) else 'FAILS'}", ""]
    text += [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    if PERCLIP.exists() and PERCLIP.read_bytes() != blob:
        sys.exit(f"STOP: {PERCLIP} exists with different contents; not overwriting it")
    if not PERCLIP.exists():
        PERCLIP.write_bytes(blob)
    text += ["", "SHA256", f"  {sha(PERCLIP)}  data\\enrol_g1_fixed_t_perclip.npz", f"  {sha(g1.FEATURES)}  data\\features_test_signers.npz",
             f"  {sha(ORIGINAL)}  demo\\results_enrol_g1.txt"]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("enrol_g1_fixed_t.py", "enrol_fixed_t.py", "enrol_g1.py", "enrol_pilot.py")]
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", help="I/N: run only every N-th unit, starting at I, then stop")
    args = parser.parse_args()
    data = np.load(g1.FEATURES)
    names = sorted(set(data["signer"].tolist()), key=g1.number)
    counts = collections.Counter(data["signer"].tolist())
    if len(names) != SIGNERS or set(counts.values()) != {CLIPS}:
        sys.exit(f"STOP: expected {SIGNERS} signers with {CLIPS} clips each, found {dict(counts)}")
    assert (pilot.SEED, pilot.DRAWS) == (42, DRAWS), "the pilot's seed or draws changed"
    previous = old_stamp()
    missing = [(k, n) for k in KS for n in names if not g1.unit_path(previous, k, n).exists()]
    if missing:
        sys.exit(f"STOP: the original cached units of enrol_g1.py are missing: {missing[:3]}...")
    ft.install()
    print("\n".join(ft.source_diff()))
    stamp = new_stamp()
    todo = [(k, n) for k in sorted(KS, reverse=True) for n in names]
    if args.part:
        i, n = map(int, args.part.split("/"))
        todo = [u for j, u in enumerate(todo) if j % n == i]
    units = {u: do_unit(stamp, u[0], u[1], previous) for u in todo}
    if args.part:
        print(f"part {args.part}: {len(todo)} units finished")
        return
    text = aggregate(units, names, previous)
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
