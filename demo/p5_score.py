"""Score Manasi's preprocessed clips and pick up to 5 per word -> data/p5_candidates.csv.
    python demo/p5_score.py [--vocab PATH] [--repeat-check]
Input: every *.npz in data/p5_in/ with keys x float32 (N,2,128,27), clip_id, gloss, split ("val"/"train"),
signer. x is already preprocessed: it is only cast to float64, never renormalised or padded.
Calibrated p = softmax(logits / T)[class of the clip's own gloss], T from demo/calibration.json,
class index = position in vocab.json.
Each chunk is scored once. With --repeat-check it is scored twice (two independent passes) and the two
CSVs must have the same hash. Each pass is saved per chunk in data/p5_progress/ (p and predicted class
only, no landmarks), so a stopped run resumes.
Input files are only read.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np

DATA = DEMO.parent / "data"
IN = DATA / "p5_in"
PROGRESS = DATA / "p5_progress"
OUT = DATA / "p5_candidates.csv"
CALIBRATION = DEMO / "calibration.json"
VOCAB = Path.home() / "Downloads" / "vocab.json"
VOCAB_SHA256 = "e51cd6905f751676d843a4b7b040194c24675df7301aaa0d2c832157839d09db"
KEYS = ("x", "clip_id", "gloss", "split", "signer")
SPLITS = ("val", "train")          # preference order
PER_WORD, BATCH = 5, 32
RULE = f"""SELECTION RULE (per word, up to {PER_WORD} clips):
  1. val clips by p descending, then train clips by p descending (ties: clip_id), taking only signers
     not yet picked for this word.
  2. If still under {PER_WORD}, fill in the same order, now allowing repeat signers.
  A word with fewer than {PER_WORD} clips keeps what exists. rank = order of picking."""


def stop(message):
    sys.exit(f"STOP: {message}")


def load_vocab(path):
    if not path.is_file():
        stop(f"vocab.json not found at {path} (give --vocab PATH)")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != VOCAB_SHA256:
        stop(f"vocab.json SHA256 is {digest}, expected {VOCAB_SHA256}")
    print(f"vocab.json SHA256 OK: {path}")
    return json.loads(raw.decode("utf-8"))


def load_temperature():
    values = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    names = [name for name in values if "temperature" in name.lower()]
    if names != ["temperature"] or not isinstance(values["temperature"], (int, float)) or not values["temperature"] > 0:
        stop(f"expected exactly one positive global 'temperature' in {CALIBRATION.name}, found {names}")
    print(f"temperature T = {values['temperature']!r} (field 'temperature' of {CALIBRATION.name})")
    return float(values["temperature"])


def read_chunk(path):
    """The five arrays of one chunk, after checking keys, shapes and dtypes."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if sorted(z.files) != sorted(KEYS):
                stop(f"{path.name}: keys are {sorted(z.files)}, expected {sorted(KEYS)}")
            chunk = {key: z[key] for key in KEYS}
    except ValueError as error:
        stop(f"{path.name}: cannot be read without pickle ({error})")
    x = chunk["x"]
    if x.dtype != np.float32 or x.ndim != 4 or x.shape[1:] != (2, 128, 27):
        stop(f"{path.name}: x is {x.dtype} {x.shape}, expected float32 (N, 2, 128, 27)")
    for key in KEYS[1:]:
        if chunk[key].shape != (len(x),):
            stop(f"{path.name}: {key} has shape {chunk[key].shape}, expected ({len(x)},)")
    for key in ("clip_id", "gloss", "split"):
        if chunk[key].dtype.kind != "U":
            stop(f"{path.name}: {key} has dtype {chunk[key].dtype}, expected strings")
    if chunk["signer"].dtype.kind not in "iuU":
        stop(f"{path.name}: signer has dtype {chunk['signer'].dtype}, expected integers or strings")
    if not np.isfinite(x).all():
        stop(f"{path.name}: x contains NaN or infinity")
    return chunk


def check_inputs(paths, vocab):
    """Checks every chunk before any scoring. Returns {chunk path: clip table without x}."""
    with np.load(paths[0], allow_pickle=False) as z:
        print(f"first chunk {paths[0].name}:")
        for key in z.files:
            try:
                array = z[key]
                print(f"  {key}: shape {array.shape}, dtype {array.dtype}")
            except ValueError:
                print(f"  {key}: object array (needs pickle)")
    index = {word: i for i, word in enumerate(vocab)}
    tables, unknown, seen = {}, set(), set()
    for path in paths:
        chunk = read_chunk(path)
        table = {key: chunk[key].tolist() for key in KEYS[1:]}
        unknown |= {g for g in table["gloss"] if g not in index}
        bad = sorted(set(table["split"]) - set(SPLITS))
        if bad:
            stop(f"{path.name}: split values {bad}, expected only {list(SPLITS)}")
        for clip in table["clip_id"]:
            if clip in seen:
                stop(f"clip_id appears more than once in the input: {clip} (again in {path.name})")
            seen.add(clip)
        tables[path] = table
    if unknown:
        stop(f"{len(unknown)} glosses not in vocab.json: {sorted(unknown)}")
    print(f"input OK: {len(paths)} chunks, {len(seen)} clips; every gloss is in vocab.json")
    return tables


def score(paths, tables, vocab, temperature, pass_number):
    """{chunk path: (p of the clip's own word, predicted class)}, saved per chunk."""
    import torch
    from model_local import WEIGHTS, build_model
    index = {word: i for i, word in enumerate(vocab)}
    settings = f"{VOCAB_SHA256} {temperature!r} {BATCH} ".encode() + hashlib.sha256(WEIGHTS.read_bytes()).digest()
    model, results = None, {}
    for number, path in enumerate(paths, 1):
        stamp = hashlib.sha256(settings + path.read_bytes()).hexdigest()[:16]
        saved = PROGRESS / f"{path.stem}_{stamp}_pass{pass_number}.npz"
        if saved.exists():
            with np.load(saved) as z:
                results[path] = (z["p"], z["pred"])
            status, timing = "loaded", ""
        else:
            if model is None:
                torch.use_deterministic_algorithms(True)
                model = build_model()          # float64, CPU, eval, released weights
            started = time.perf_counter()      # reading, scoring and saving this chunk
            x = torch.from_numpy(read_chunk(path)["x"])
            target = torch.tensor([index[g] for g in tables[path]["gloss"]], dtype=torch.long)
            p, pred = [], []
            with torch.no_grad():
                for start in range(0, len(x), BATCH):
                    logits = model(x[start:start + BATCH].double())
                    probs = torch.softmax(logits / temperature, dim=1)
                    p += probs.gather(1, target[start:start + BATCH, None])[:, 0].tolist()
                    pred += logits.argmax(1).tolist()
            results[path] = (np.array(p, np.float64), np.array(pred, np.int64))
            PROGRESS.mkdir(exist_ok=True)
            temporary = saved.with_name(saved.stem + ".tmp.npz")
            np.savez(temporary, p=results[path][0], pred=results[path][1])
            temporary.replace(saved)
            seconds = time.perf_counter() - started
            status, timing = "scored", f" in {seconds:.1f}s, {len(p) / seconds:.1f} clips/s"
        if len(results[path][0]) != len(tables[path]["clip_id"]):
            stop(f"{saved.name} does not match {path.name}; delete it and run again")
        print(f"pass {pass_number}: chunk {number}/{len(paths)} {status} ({len(results[path][0])} clips){timing}", flush=True)
    return results


def clip_list(paths, tables, results, vocab):
    index = {word: i for i, word in enumerate(vocab)}
    clips = []
    for path in paths:
        table, (p, pred) = tables[path], results[path]
        for i, clip in enumerate(table["clip_id"]):
            gloss = table["gloss"][i]
            clips.append({"gloss": gloss, "clip_id": clip, "p": float(p[i]), "split": table["split"][i],
                          "signer": table["signer"][i], "correct": int(pred[i]) == index[gloss]})
    return clips


def select(clips):
    words = collections.defaultdict(list)
    for clip in clips:
        words[clip["gloss"]].append(clip)
    rows = []
    for gloss in sorted(words):
        ordered = sorted(words[gloss], key=lambda c: (SPLITS.index(c["split"]), -c["p"], c["clip_id"]))
        picked, signers = [], set()
        for clip in ordered:
            if len(picked) < PER_WORD and clip["signer"] not in signers:
                picked.append(clip)
                signers.add(clip["signer"])
        chosen = {c["clip_id"] for c in picked}
        picked += [c for c in ordered if c["clip_id"] not in chosen][:PER_WORD - len(picked)]
        rows += [{"gloss": gloss, "rank": rank, "clip_id": c["clip_id"], "p": c["p"], "split": c["split"],
                  "signer": c["signer"]} for rank, c in enumerate(picked, 1)]
    return rows


def to_csv(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=["gloss", "rank", "clip_id", "p", "split", "signer"], lineterminator="\n")
    writer.writeheader()
    writer.writerows({**r, "p": f"{r['p']:.10g}"} for r in rows)
    return text.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=Path, default=VOCAB, help="path to vocab.json")
    parser.add_argument("--repeat-check", action="store_true",
                        help="score every chunk twice and check that both give the same CSV hash")
    args = parser.parse_args()
    vocab = load_vocab(args.vocab)
    temperature = load_temperature()
    IN.mkdir(parents=True, exist_ok=True)
    paths = sorted(IN.glob("*.npz"))
    if not paths:
        stop(f"no *.npz chunks in {IN}; nothing scored, nothing written")
    tables = check_inputs(paths, vocab)
    from model_local import load_gloss_list
    if load_gloss_list() != vocab:
        stop("data/gloss_list.txt (the model's class order) differs from vocab.json")
    print(RULE)

    first = score(paths, tables, vocab, temperature, 1)
    second = score(paths, tables, vocab, temperature, 2) if args.repeat_check else None
    clips = clip_list(paths, tables, first, vocab)
    rows = select(clips)
    blob = to_csv(rows)

    per_word = collections.Counter(r["gloss"] for r in rows)
    keys = [(r["gloss"], r["rank"]) for r in rows]
    known = {c["clip_id"] for c in clips}
    checks = [("no duplicate (gloss, rank)", len(keys) == len(set(keys))),
              ("every p in [0, 1]", all(0.0 <= c["p"] <= 1.0 for c in clips)),
              ("every picked clip_id exists in the input", all(r["clip_id"] in known for r in rows)),
              (f"no word has more than {PER_WORD} rows", max(per_word.values(), default=0) <= PER_WORD)]
    if args.repeat_check:
        blob_again = to_csv(select(clip_list(paths, tables, second, vocab)))
        checks.append(("two scoring passes give the same CSV hash",
                       hashlib.sha256(blob).digest() == hashlib.sha256(blob_again).digest()))
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        stop("self-check failed, CSV not written")

    temporary = OUT.with_name(OUT.name + ".tmp")
    temporary.write_bytes(blob)
    temporary.replace(OUT)

    short = sorted(word for word, n in per_word.items() if n < PER_WORD)
    print(f"\nwords covered: {len(per_word)} of {len(vocab)}")
    print(f"words with fewer than {PER_WORD} clips: {len(short)}" + (f" ({', '.join(short)})" if short else ""))
    for split in SPLITS:
        picked = [r["p"] for r in rows if r["split"] == split]
        scored = [c for c in clips if c["split"] == split]
        print(f"{split}: picks {len(picked)}" + (f", mean p of picks {np.mean(picked):.4f}" if picked else ""))
        if scored:
            right = sum(c["correct"] for c in scored)
            print(f"  all scored clips: {len(scored)}, mean p {np.mean([c['p'] for c in scored]):.4f}, "
                  f"top-1 {right}/{len(scored)} = {100 * right / len(scored):.2f}%")
        else:
            print("  no clips scored")
    print(f"\nwrote {OUT} ({len(rows)} rows)")
    print("SHA256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
