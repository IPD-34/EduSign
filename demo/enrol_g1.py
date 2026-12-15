"""G1 enrolment evaluation on the 5 test signers (1,500 clips, 300 distinct glosses each).
A word is the pilot's word_key (lowercase letters of the gloss: STAMP1 and STAMP2 are one word), so a signer
has 287 to 296 distinct words and the evaluation set (all clips whose word is not enrolled) can be a few clips
smaller than 300 - K.
    python demo/enrol_g1.py [--part I/N]
The method is enrol_pilot.py's, imported and not retyped: f' = f*s + b on the 256-d feature with a learnable
temperature T (logits = FC(f')/T), Adam lr 0.01, 100 steps, penalty lam*(|s-1|^2 + |b|^2), lam chosen by
leave-one-out on the enrolment clips, evaluation only on the signer's other clips whose words are not
enrolled, paired with the K = 0 baseline on the same clips. Changes from the pilot: these 5 signers;
K in {5, 10, 20}; lambda grid {0.1, 1, 10, 100, 1000}. 10 draws per K, seed 42 + draw.
Intervals: 95% bootstrap over clips (2000 resamples, seed 42, reliability_eval.boot_ci) of the per-clip
difference, each clip averaged over the draws in which it was evaluated (as enrol_stats.py).
Reads data/features_test_signers.npz and the FC layer of the released checkpoint. Each (K, signer) unit is
saved in data/enrol_g1_progress/ (resumable). --part I/N runs only every N-th unit, starting at I, and
stops without aggregating (run the parts in separate processes, then run without --part).
Writes data/enrol_g1_perclip.npz (local only) and demo/results_enrol_g1.txt. Run twice: the second run
compares its results file with the first run's.
"""
import argparse
import collections
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_pilot as pilot
from enrol_features_test_signers import npz_bytes
from reliability_eval import N_BOOT, SEED as BOOT_SEED, boot_ci, hits

DATA = pilot.DATA
FEATURES = DATA / "features_test_signers.npz"
PERCLIP = DATA / "enrol_g1_perclip.npz"
PROGRESS = DATA / "enrol_g1_progress"
REPORT = DEMO / "results_enrol_g1.txt"
KS = (5, 10, 20)
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
DRAWS, SIGNERS, CLIPS = 10, 5, 300
FIELDS = ("clip_id", "signer", "K", "draw", "role", "baseline_top1", "enrolled_top1", "baseline_top5", "enrolled_top5")
G1_POINTS, G1_SIGNERS = 3.0, 3
W = {}                                           # worker state


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(signer):
    return int(signer[1:])


def reused_lines():
    """The pilot's own source lines that are reused, as they are in enrol_pilot.py."""
    constants = [line for line in Path(pilot.__file__).read_text(encoding="utf-8").splitlines()
                 if line.startswith(("SEED, DRAWS, KS, LAMBDAS", "LR, STEPS, MIN_EVAL"))]
    code = [inspect.getsource(f).rstrip() for f in (pilot.fit, pilot.apply, pilot.choose_lambda, pilot.enrolment)]
    return ["from enrol_pilot.py:"] + constants + code


def start():
    if W:
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = dict(np.load(FEATURES))
    fc = pilot.load_model()[0].decoder.classifier
    fc.eval()
    for p in fc.parameters():
        p.requires_grad_(False)
    pilot.LAMBDAS = LAMBDAS                       # the one change to the pilot's choose_lambda: a wider grid
    saved1, saved5 = hits(data["logits"], data["true_idx"])
    W.update(data=data, fc=fc, frozen=[p.clone() for p in fc.parameters()], saved1=saved1, saved5=saved5,
             feats=torch.from_numpy(data["feats"]))


def run_draw(k, name, draw):
    """Rows (evaluation clips role 0, enrolled clips role 1) and the chosen lambda for one draw."""
    data, fc, feats = W["data"], W["fc"], W["feats"]
    y, word = data["true_idx"], data["word_key"]
    index = np.flatnonzero(data["signer"] == name)
    enrolled = index[pilot.enrolment(word[index], k, draw)]
    words, enrolled_set = set(word[enrolled].tolist()), set(enrolled.tolist())
    evaluate = np.array([i for i in index if word[i] not in words and int(i) not in enrolled_set])
    assert len(enrolled) == k == len(words), "enrolment is not K clips of K distinct words"
    assert not enrolled_set & set(evaluate.tolist()), "an enrolled clip is in the evaluation set"
    assert not words & set(word[evaluate].tolist()), "an enrolled word is in the evaluation set"
    assert len(evaluate) == sum(word[i] not in words for i in index), \
        "evaluation set is not all of the signer's clips whose word is not enrolled"
    f_enrol, y_enrol = feats[enrolled], torch.from_numpy(y[enrolled])
    lam = pilot.choose_lambda(fc, f_enrol, y_enrol)
    s, b, T = pilot.fit(fc, f_enrol, y_enrol, lam)
    e1, e5 = hits(pilot.apply(fc, feats[evaluate], s, b, T), y[evaluate])
    n1, n5 = hits(pilot.apply(fc, f_enrol, s, b, T), y[enrolled])
    rows = [(str(data["clip_id"][i]), name, k, draw, 0, int(W["saved1"][i]), int(e1[j]), int(W["saved5"][i]), int(e5[j]))
            for j, i in enumerate(evaluate)]
    rows += [(str(data["clip_id"][i]), name, k, draw, 1, int(W["saved1"][i]), int(n1[j]), int(W["saved5"][i]), int(n5[j]))
             for j, i in enumerate(enrolled)]
    return rows, float(lam)


def unit_path(stamp, k, name):
    return PROGRESS / f"{stamp}_K{k}_{name}.json"


def load_unit(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    return [tuple(r) for r in saved["rows"]], saved["lams"]


def do_unit(stamp, k, name):
    path = unit_path(stamp, k, name)
    if path.exists():
        return load_unit(path)
    start()
    rows, lams, begun = [], [], time.time()
    for draw in range(DRAWS):
        r, lam = run_draw(k, name, draw)
        rows += r
        lams.append(lam)
        print(f"K={k} {name} draw {draw + 1}/{DRAWS} lambda {lam:g} ({time.time() - begun:.0f}s)", file=sys.stderr, flush=True)
    assert all(torch.equal(a, b) for a, b in zip(W["frozen"], W["fc"].parameters())), "FC weights changed"
    PROGRESS.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"rows": rows, "lams": lams}), encoding="utf-8")
    temporary.replace(path)
    return rows, lams


def interval(values):
    mean, low, high = boot_ci(values)
    return f"{100 * mean:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]", mean, low, high


def per_clip(t, k):
    """Distinct evaluation clips, their signers, and each clip's mean top-1 and top-5 difference over its draws."""
    m = (t["K"] == k) & (t["role"] == 0)
    ids, first = np.unique(t["clip_id"][m], return_index=True)
    inverse = np.unique(t["clip_id"][m], return_inverse=True)[1]
    counts = np.bincount(inverse)
    out = {}
    for n in (1, 5):
        diff = (t[f"enrolled_top{n}"][m] - t[f"baseline_top{n}"][m]).astype(float)
        out[n] = np.bincount(inverse, weights=diff) / counts
    return ids, t["signer"][m][first], out


def aggregate(units, lams, names, stamp):
    start()
    data = W["data"]
    rows = [row for k in KS for name in names for row in units[(k, name)]]
    blob = npz_bytes({**{f: np.array(c) for f, c in zip(FIELDS, zip(*rows))},
                      "lam_K": np.array([k for k in KS for _ in names for _ in range(DRAWS)]),
                      "lam_signer": np.array([n for _ in KS for n in names for _ in range(DRAWS)]),
                      "lam_draw": np.array([d for _ in KS for _ in names for d in range(DRAWS)]),
                      "lam_value": np.array([x for k in KS for n in names for x in lams[(k, n)]])})
    t = dict(np.load(__import__("io").BytesIO(blob)))

    # ---- self-checks
    y, signer = data["true_idx"], data["signer"]
    identity = pilot.apply(W["fc"], W["feats"], torch.ones(256), torch.zeros(256), torch.ones(()))
    p1, p5 = hits(identity, y)
    per_signer = {n: (int(W["saved1"][signer == n].sum()), int((signer == n).sum())) for n in names}
    done = {(k, n): sorted(set(t["draw"][(t["K"] == k) & (t["signer"] == n)].tolist())) for k in KS for n in names}
    def expected_evaluation(k, n, d):
        index = np.flatnonzero(signer == n)
        words = set(data["word_key"][index[pilot.enrolment(data["word_key"][index], k, d)]].tolist())
        return sum(w not in words for w in data["word_key"][index].tolist())
    sizes = all(int(((t["K"] == k) & (t["signer"] == n) & (t["draw"] == d) & (t["role"] == 1)).sum()) == k
                and int(((t["K"] == k) & (t["signer"] == n) & (t["draw"] == d) & (t["role"] == 0)).sum()) == expected_evaluation(k, n, d)
                for k in KS for n in names for d in range(DRAWS))
    clip_signer = dict(zip(data["clip_id"].tolist(), signer.tolist()))
    sample = []
    for k in KS:
        again, lam = run_draw(k, names[0], 0)
        saved = [r for r in units[(k, names[0])] if r[3] == 0]
        sample.append(again == saved and lam == lams[(k, names[0])][0])
    checks = [
        ("K = 0 path equals the saved logits' top-1 and top-5, clip by clip, on all 1500 clips",
         bool(np.array_equal(p1, W["saved1"]) and np.array_equal(p5, W["saved5"]))),
        (f"K = 0 baseline pooled top-1 = {int(W['saved1'].sum())}/1500 (required 905/1500); per signer "
         + ", ".join(f"{n} {a}/{b}" for n, (a, b) in per_signer.items()),
         int(W["saved1"].sum()) == 905 and len(y) == 1500),
        ("enrolment and evaluation clips never overlap and no enrolled word is in an evaluation set (asserted in every one of "
         f"{len(KS) * len(names) * DRAWS} draws)", True),
        (f"every signer has exactly {DRAWS} draws for each K, with K enrolled clips and, as evaluation, all of the signer's "
         "clips whose word_key is not enrolled",
         all(d == list(range(DRAWS)) for d in done.values()) and sizes),
        ("every row's signer is the signer of its clip in the features file",
         all(clip_signer[c] == s for c, s in zip(t["clip_id"].tolist(), t["signer"].tolist()))),
        ("a fresh fit of draw 0 of the first signer for each K equals the saved rows and lambda", all(sample)),
        ("FC weights unchanged (asserted in every unit)", True)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        sys.exit("STOP: self-check failed, nothing written")

    # ---- tables
    text = ["G1 ENROLMENT EVALUATION, 5 TEST SIGNERS (1,500 clips, 300 distinct glosses each)", "",
            f"K in {list(KS)}, {DRAWS} draws, seed 42 + draw; lambda grid {list(LAMBDAS)} by leave-one-out on the enrolment clips.",
            "Differences are enrolled minus baseline in percentage points, with 95% paired bootstrap intervals over clips",
            f"({N_BOOT} resamples, seed {BOOT_SEED}; clips, not signers, are resampled). Each clip's difference is averaged over the draws",
            "in which it was evaluated. Rates are over clip-draw outcomes. A word is the pilot's word_key (lowercase letters of the gloss, so",
            "STAMP1 and STAMP2 are one word). Evaluation = all other clips of the signer whose word is not enrolled.", ""]
    text += reused_lines() + ["", "changed from the pilot: signers (5 test signers), KS = (5, 10, 20), LAMBDAS = " + repr(LAMBDAS)]
    results = {}
    for k in KS:
        m = (t["K"] == k) & (t["role"] == 0)
        ids, owners, diff = per_clip(t, k)
        per_draw = [int(((t["K"] == k) & (t["role"] == 0) & (t["signer"] == n) & (t["draw"] == d)).sum())
                    for n in names for d in range(DRAWS)]
        text += ["", f"K = {k}: {len(ids)} distinct evaluation clips, {int(m.sum())} clip-draw outcomes "
                     f"({min(per_draw)} to {max(per_draw)} evaluation clips per draw)",
                 f"{'signer':<8}{'base top-1':>11}{'enr top-1':>11}  {'top-1 difference [95% CI]':<28}"
                 f"{'base top-5':>11}{'enr top-5':>11}  top-5 difference [95% CI]"]
        for name in names + ["pooled"]:
            rows_m = m if name == "pooled" else m & (t["signer"] == name)
            own = np.ones(len(ids), bool) if name == "pooled" else owners == name
            cells, stats = [], {}
            for n in (1, 5):
                text_n, mean, low, high = interval(diff[n][own])
                stats[n] = (mean, low, high)
                cells.append((f"{100 * t[f'baseline_top{n}'][rows_m].mean():.2f}%", f"{100 * t[f'enrolled_top{n}'][rows_m].mean():.2f}%", text_n))
            results[(k, name)] = stats
            text.append(f"{name:<8}{cells[0][0]:>11}{cells[0][1]:>11}  {cells[0][2]:<28}{cells[1][0]:>11}{cells[1][1]:>11}  {cells[1][2]}")
        text += ["", f"K = {k}: ENROLLED WORDS (the clips used for the fit, so in-sample), baseline -> enrolled, {DRAWS * k} clip-draw outcomes per signer",
                 f"{'signer':<8}{'top-1':>20}{'top-5':>20}"]
        for name in names + ["pooled"]:
            rows_m = (t["K"] == k) & (t["role"] == 1) & (np.ones(len(t["K"]), bool) if name == "pooled" else t["signer"] == name)
            a = [f"{100 * t[f'{w}_top{n}'][rows_m].mean():.2f}%" for n in (1, 5) for w in ("baseline", "enrolled")]
            text.append(f"{name:<8}{a[0] + ' -> ' + a[1]:>20}{a[2] + ' -> ' + a[3]:>20}")
    text += ["", "CHOSEN LAMBDA (leave-one-out), counts over the 5 signers x 10 draws"]
    for k in KS:
        counts = collections.Counter(x for n in names for x in lams[(k, n)])
        text.append(f"K = {k}: " + ", ".join(f"{lam:g}: {counts[lam]}" for lam in LAMBDAS))

    mean, low, _ = results[(10, "pooled")][1]
    good = [n for n in names if results[(10, n)][1][1] > 0]
    conditions = [(f"pooled K=10 top-1 difference >= +{G1_POINTS:.1f} points", f"{100 * mean:+.4f}", 100 * mean >= G1_POINTS),
                  ("pooled K=10 top-1 95% interval lower bound > 0", f"{100 * low:+.4f}", low > 0),
                  (f"at least {G1_SIGNERS} of {SIGNERS} signers have a K=10 top-1 interval lower bound > 0",
                   f"{len(good)} of {SIGNERS}" + (f" ({', '.join(good)})" if good else ""), len(good) >= G1_SIGNERS)]
    text += ["", "G1 DECISION (rule fixed in advance)"]
    text += [f"  {'PASS' if ok else 'FAIL'}  {name}: {value}" for name, value, ok in conditions]
    text += [f"  G1 {'PASSES' if all(ok for *_, ok in conditions) else 'FAILS'}", ""]
    text += [f"{'PASS' if ok else 'FAIL'}  {name}" for name, ok in checks]
    if PERCLIP.exists() and PERCLIP.read_bytes() != blob:
        sys.exit(f"STOP: {PERCLIP} exists with different contents; not overwriting it")
    if not PERCLIP.exists():
        PERCLIP.write_bytes(blob)
    text += ["", "SHA256", f"  {sha(PERCLIP)}  data\\enrol_g1_perclip.npz", f"  {sha(FEATURES)}  data\\features_test_signers.npz",
             f"  {sha(Path(__file__))}  demo\\enrol_g1.py"]
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", help="I/N: run only every N-th unit, starting at I, then stop")
    args = parser.parse_args()
    data = np.load(FEATURES)
    names = sorted(set(data["signer"].tolist()), key=number)
    counts = collections.Counter(data["signer"].tolist())
    if len(names) != SIGNERS or set(counts.values()) != {CLIPS}:
        sys.exit(f"STOP: expected {SIGNERS} signers with {CLIPS} clips each, found {dict(counts)}")
    keys = {name: len(set(data["word_key"][data["signer"] == name].tolist())) for name in names}
    print("distinct words (word_key) per signer:", keys)
    if min(keys.values()) < max(KS):
        sys.exit(f"STOP: a signer has fewer than {max(KS)} distinct words")
    assert (pilot.SEED, pilot.DRAWS) == (42, DRAWS), "the pilot's seed or draws changed"
    print("\n".join(reused_lines()))
    print(f"changed: signers = {names}, KS = {KS}, LAMBDAS = {LAMBDAS}", flush=True)
    stamp = hashlib.sha256(FEATURES.read_bytes() + Path(pilot.__file__).read_bytes()
                           + repr((KS, LAMBDAS, DRAWS, CLIPS)).encode()).hexdigest()[:12]
    todo = [(k, name) for k in sorted(KS, reverse=True) for name in names]
    if args.part:
        i, n = map(int, args.part.split("/"))
        todo = [u for j, u in enumerate(todo) if j % n == i]
    done = {}
    for k, name in todo:
        done[(k, name)] = do_unit(stamp, k, name)
    if args.part:
        print(f"part {args.part}: {len(todo)} units finished")
        return
    units = {u: r for u, (r, _) in done.items()}
    lams = {u: l for u, (_, l) in done.items()}
    text = aggregate(units, lams, names, stamp)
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
