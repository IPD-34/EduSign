"""Calibration refitted on the mirror-averaged (V2) logits. Numbers only: no pass/fail gate, nothing is confirmed here.
    python demo/mirror_calibrate.py
V2 = (original logits + mirrored logits) / 2, mirroring by mirror_tta.mirror (imported) before the unchanged preprocess.
The mirrored logits of the 1,000 val clips are computed here (CPU, float64, batches of 50 in the order of
data/features_val_calib.npz, saved every 100 clips in data/mirror_calib_progress/, so a stopped run resumes). The mirrored
logits of the test and sealed signers are the saved batches of mirror_tta.py and mirror_confirm.py. T, min_coverage and
conf_threshold come from calibrate_val.fit (imported) on the val V2 logits only; the conformal quantile and sets from
conformal_g2.py (imported). The old pipeline is the original logits with data/calibration_val.json. Writes
data/calibration_val_mirror.json and demo/results_mirror_calibrate.txt; calibration.json and calibration_val.json are only
read. Run it twice: the second run recomputes everything after the scoring from the saved logits and checks that the results
file has the same hash.
"""
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import calibrate_val as cv
import conformal_g2 as g2
import mirror_confirm as mc
import mirror_tta as mt
from dataset_local import DATA, preprocess
from reliability_eval import N_BINS, N_BOOT, SEED, boot_ci, ece, hits, softmax

PROGRESS = DATA / "mirror_calib_progress"
SEALED_UNITS = DATA / "mirror_confirm_progress"
OUT = DATA / "calibration_val_mirror.json"
OLD = DATA / "calibration_val.json"
REPORT = DEMO / "results_mirror_calibrate.txt"
ALPHAS = (0.05, 0.10, 0.20)
UNIT = 100                                   # clips saved at a time (two batches of 50)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(checks):
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}", flush=True)
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed")
    return [f"PASS  {name}" for name, _ in checks]


def forward(arrays):
    x = [preprocess(a) for a in arrays]
    assert all(tuple(t.shape) == (2, 128, 27) and t.dtype == torch.float64 for t in x)
    with torch.no_grad():
        return mt.W["model"](torch.stack(x)).numpy()


def rescore_check(saved, ids):
    mt.start()
    again = forward([np.load(cv.POSES / f"{c}.npy") for c in ids[:50]])
    diff = float(np.abs(again - saved[:50]).max())
    return check([(f"rescoring 50 val clips without mirror reproduces the saved val logits: maximum absolute difference {diff:.2g} (required < 1e-9)", diff < 1e-9)])


def mirrored_val(ids):
    """Mirrored logits of the val clips, computed here; returns (logits, mirroring-twice-is-exact)."""
    PROGRESS.mkdir(exist_ok=True)
    logits, exact = [], True
    for start in range(0, len(ids), UNIT):
        path = PROGRESS / f"{mt.stamp()}_val_{start:04d}.npz"
        if not path.exists():
            mt.start()
            out, ok = [], True
            for b in range(start, start + UNIT, mt.BATCH):
                arrays = [np.load(cv.POSES / f"{c}.npy") for c in ids[b:b + mt.BATCH]]
                mirrored = [mt.mirror(a) for a in arrays]
                ok &= all(np.array_equal(mt.mirror(m), a) for m, a in zip(mirrored, arrays))
                out.append(forward(mirrored))
            temporary = path.with_name(path.stem + ".tmp.npz")
            np.savez(temporary, mir=np.concatenate(out), exact=np.array(ok), clip_id=np.array(ids[start:start + UNIT]))
            temporary.replace(path)
            print(f"scored mirrored val {start + UNIT}/{len(ids)}", file=sys.stderr, flush=True)
        d = np.load(path)
        assert d["clip_id"].tolist() == ids[start:start + UNIT]
        logits.append(d["mir"])
        exact &= bool(d["exact"])
    return np.concatenate(logits), exact


def saved_units(folder, tag, n, key):
    return np.concatenate([np.load(folder / f"{mt.stamp()}_{tag}_{b:02d}.npz")[key] for b in range(n)])


def main():
    torch.set_num_threads(1)
    cal = np.load(mt.SETS["val"][0])
    test = np.load(mt.SETS["test"][0])
    ids = cal["clip_id"].tolist()
    lines = rescore_check(cal["logits"], ids)
    val_mir, exact = mirrored_val(ids)
    cached = saved_units(mt.PROGRESS, "val", 20, "mir")
    cache_diff = float(np.abs(val_mir - cached).max())

    y_val, y_test = cal["true_idx"], test["true_idx"]
    val_v2 = (cal["logits"] + val_mir) / 2
    test_v2 = (test["logits"] + saved_units(mt.PROGRESS, "test", 30, "mir")) / 2
    rows = mc.read_csv(mc.INDEX)
    sealed_orig = saved_units(SEALED_UNITS, "sealed", 36, "orig")
    sealed_v2 = (sealed_orig + saved_units(SEALED_UNITS, "sealed", 36, "mir")) / 2
    y_sealed = np.array([int(r["class_index"]) for r in rows])
    sealed_ids = [r["clip_id"] for r in rows]
    sealed_signer = np.array([r["signer"] for r in rows])

    # self-check against results_mirror_tta.txt: the 10 development signers (P13 excluded)
    keep_val = cal["signer"] != "P13"
    base = np.concatenate([hits(test["logits"], y_test)[0], hits(cal["logits"], y_val)[0][keep_val]])
    v2 = np.concatenate([hits(test_v2, y_test)[0], hits(val_v2, y_val)[0][keep_val]])
    printed = (DEMO / "results_mirror_tta.txt").read_text(encoding="utf-8").split("V2 mean of original and mirrored logits\ngroup", 1)[1]
    printed = next(l for l in printed.splitlines() if l.startswith("pooled"))
    base_text, gain_text = f"{100 * base.mean():.2f}%", f"{100 * (v2 - base).mean():+.2f}"
    s1, s2 = hits(sealed_orig, y_sealed)[0], hits(sealed_v2, y_sealed)[0]
    sealed_gain = f"{100 * (s2 - s1).sum() / len(s1):+.4f}"
    confirm = (DEMO / "results_mirror_confirm.txt").read_text(encoding="utf-8")
    lines += check([
        (f"V2 logits built here reproduce the pooled line of results_mirror_tta.txt (10 development signers, {len(base)} clips): baseline top-1 {base_text}, gain {gain_text}",
         len(base) == 2498 and base_text == "62.57%" and gain_text == "+3.88" and base_text in printed and gain_text in printed),
        (f"V2 logits of the sealed clips reproduce the pooled top-1 gain of results_mirror_confirm.txt: {sealed_gain}", f"pooled top-1 gain: {sealed_gain} points" in confirm),
        ("mirroring twice returns the original landmarks exactly (every val clip)", exact)])

    old = json.loads(OLD.read_text(encoding="utf-8"))
    coverage = np.array([cv.coverage_of(np.load(cv.POSES / f"{c}.npy")) for c in ids])
    again = cv.fit(cal["logits"], y_val, coverage)
    new = cv.fit(val_v2, y_val, coverage)
    T_old, T = old["temperature"], new["temperature"]

    groups = {
        "test (5 signers)": (test["logits"], test_v2, y_test, test["signer"], test["clip_id"].tolist()),
        "sealed (6 signers)": (sealed_orig, sealed_v2, y_sealed, sealed_signer, sealed_ids)}
    groups["pooled (11 signers)"] = tuple(
        np.concatenate([groups["test (5 signers)"][i], groups["sealed (6 signers)"][i]]) for i in range(4)) + (groups["test (5 signers)"][4] + sealed_ids,)
    signers = {k: sorted(set(g[3].tolist()), key=lambda s: int(s[1:])) for k, g in groups.items()}

    other = set(groups["pooled (11 signers)"][4])
    test300 = {Path(r["Video file"]).stem for r in cv.read_csv(DATA / "test_sample.csv")}
    lines += check([
        ("clip counts: val 1000, test 1500, sealed 1800, pooled 3300; test 5, sealed 6 and pooled 11 signers",
         len(y_val) == 1000 and [len(g[2]) for g in groups.values()] == [1500, 1800, 3300] and [len(signers[k]) for k in groups] == [5, 6, 11] and len(other) == 3300),
        ("no sealed or test clip (nor any of the 300 test clips) is used in fitting: T, thresholds and quantiles use the val clips only",
         not set(ids) & (other | test300) and not set(cal["signer"].tolist()) & set(groups["pooled (11 signers)"][3].tolist())),
        (f"T > 0: T = {T!r}", T > 0),
        ("calibrate_val.fit on the original val logits reproduces data\\calibration_val.json", all(abs(again[k] - old[k]) < 1e-6 for k in old)),
        (f"the ECE uses {N_BINS} bins", N_BINS == 15)])

    top_o, top_v = hits(cal["logits"], y_val), hits(val_v2, y_val)
    text = ["CALIBRATION ON THE MIRROR-AVERAGED (V2) LOGITS (numbers only; no pass/fail gate, nothing is confirmed here)", "",
            "V2 = (original logits + mirrored logits) / 2, mirror_tta.mirror on the raw landmarks, unchanged preprocess. Fit set: the 1,000 val clips (signers "
            + ", ".join(sorted(set(cal["signer"].tolist()), key=lambda s: int(s[1:]))) + ").",
            f"Largest absolute difference between the val mirrored logits computed here and mirror_tta.py's saved ones: {cache_diff:.2g}.", "",
            "TEMPERATURE AND VAL ACCURACY", f"T (calibrate_val.fit on val V2 logits): {T!r}", f"T old (calibration_val.json, original logits): {T_old!r}",
            f"{'val, 1000 clips':<20}{'top-1':>9}{'top-5':>9}",
            f"{'original':<20}{100 * top_o[0].mean():>8.2f}%{100 * top_o[1].mean():>8.2f}%",
            f"{'V2':<20}{100 * top_v[0].mean():>8.2f}%{100 * top_v[1].mean():>8.2f}%", "",
            f"ECE, {N_BINS} bins (none of these clips is used in fitting)",
            f"{'group':<22}{'clips':>6}{'original, T=1':>16}{'original, old T':>17}{'V2, T=1':>10}{'V2, new T':>11}"]
    for k, (lo, lv, y, _, _) in groups.items():
        hit_o, hit_v = hits(lo, y)[0], hits(lv, y)[0]
        values = [ece(softmax(l / t).max(1), h) for l, t, h in ((lo, 1.0, hit_o), (lo, T_old, hit_o), (lv, 1.0, hit_v), (lv, T, hit_v))]
        text.append(f"{k:<22}{len(y):>6}{values[0]:>16.4f}{values[1]:>17.4f}{values[2]:>10.4f}{values[3]:>11.4f}")

    pipes = {"original logits, T old": (cal["logits"], T_old, 0), "V2 logits, T new": (val_v2, T, 1)}
    q = {}
    for name, (logits, t, _) in pipes.items():
        p = softmax(logits / t)
        q[name] = {a: g2.quantile(1 - p[np.arange(len(y_val)), y_val], a) for a in ALPHAS}
    text += ["", "SPLIT CONFORMAL (score 1 - p[true]; q = the ceil((n+1)(1-alpha))-th smallest of the n = 1000 val scores; pure rule, empty sets allowed)",
             f"coverage intervals: 95% bootstrap, clips resampled ({N_BOOT} resamples, seed {SEED})", "",
             f"{'pipeline':<25}{'alpha':>6}{'k':>5}{'q':>11}"]
    for name in pipes:
        text += [f"{name:<25}{a:>6.2f}{q[name][a][1]:>5}{q[name][a][0]:>11.6f}" for a in ALPHAS]
    results = {}
    text += ["", f"{'group':<22}{'alpha':>6}  {'pipeline':<25}{'coverage [95% CI]':<28}{'mean size':>10}{'empty':>7}"]
    for k, (lo, lv, y, _, _) in groups.items():
        for a in ALPHAS:
            for name, (_, t, i) in pipes.items():
                covered, size, _ = g2.score1_sets(softmax((lo, lv)[i] / t), y, q[name][a][0])
                results[k, a, name] = covered, size
                m, low, high = boot_ci(covered.astype(float))
                text.append(f"{k:<22}{a:>6.2f}  {name:<25}{f'{100 * m:.2f}% [{100 * low:.2f}, {100 * high:.2f}]':<28}{size.mean():>10.2f}{int((size == 0).sum()):>7}")
    text += ["", "PER-SIGNER COVERAGE AT alpha = 0.10", f"{'signer':<8}{'set':<8}{'clips':>6}  {'original logits, T old':<28}{'mean size':>10}  {'V2 logits, T new':<28}{'mean size':>10}"]
    pooled = groups["pooled (11 signers)"]
    for s in signers["pooled (11 signers)"]:
        mask = pooled[3] == s
        cells = []
        for name in pipes:
            covered, size = results["pooled (11 signers)", 0.10, name]
            m, low, high = boot_ci(covered[mask].astype(float))
            cells.append(f"{f'{100 * m:.2f}% [{100 * low:.2f}, {100 * high:.2f}]':<28}{size[mask].mean():>10.2f}")
        text.append(f"{s:<8}{'test' if s in signers['test (5 signers)'] else 'sealed':<8}{int(mask.sum()):>6}  " + "  ".join(cells))

    text += ["", "THRESHOLDS (calibrate_val.fit's rules on the val clips)", f"{'':<16}{'old (calibration_val.json)':<28}new (calibration_val_mirror.json)"]
    text += [f"{key:<16}{old[key]!r:<28}{new[key]!r}" for key in new]

    covered, size = results["test (5 signers)", 0.10, "original logits, T old"]
    lines += check([(f"the original pipeline on the test signers at alpha 0.10 gives results_conformal_g2.txt's {100 * covered.mean():.2f}% and mean size {size.mean():.2f}",
                     f"{100 * covered.mean():.2f}" == "84.20" and f"{size.mean():.2f}" == "4.29")])

    json_blob = (json.dumps(new, indent=2) + "\n").encode("utf-8")
    if OUT.exists() and OUT.read_bytes() != json_blob:
        sys.exit("STOP: data\\calibration_val_mirror.json exists and differs; not overwriting it")
    OUT.write_bytes(json_blob)
    text += [""] + lines + ["", "SHA256 (the hash of this results file is printed on the console and recorded in RESULTS_LOG.md)",
                            f"  {sha(OUT)}  data\\calibration_val_mirror.json"]
    text += [f"  {sha(p)}  data\\{p.name}" for p in (mt.SETS["val"][0], mt.SETS["test"][0], mc.INDEX, OLD)]
    text += [f"  {sha(DEMO / n)}  demo\\{n}" for n in ("mirror_calibrate.py", "mirror_tta.py", "mirror_confirm.py", "calibrate_val.py",
                                                      "conformal_g2.py", "reliability_eval.py", "dataset_local.py", "live.py")]
    blob = ("\n".join(text) + "\n").encode("utf-8")
    if REPORT.exists():
        same = REPORT.read_bytes() == blob
        print("\n".join(text))
        check([("a rerun from the saved logits gives an identical results-file hash", same)])
    else:
        REPORT.write_bytes(blob)
        print("\n".join(text))
        print("first run: results written; run again for the repeat check")
    print(f"SHA256 {sha(REPORT)}  {REPORT}")


if __name__ == "__main__":
    main()
