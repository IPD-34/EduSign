"""The paper tables as markdown, made from our own result files. Aggregate numbers only. Reads text files; nothing is computed or estimated.

    python demo/make_tables.py                                   # data/eval_checkpoint -> data/paper_tables/tables.md
    python demo/make_tables.py --eval-dir data/eval_checkpoint --out data/paper_tables/tables.md --calibration-report data/x_report.txt

Tables: T1 top-1/top-5 with 95% intervals (default and mirror V2), one row per checkpoint; T2 paired differences, clip-level and signer-level;
T3 top-1 per signer (S1..SN in the order of the results file, no signer id); T4 calibration; T5 ONNX parity and browser-vs-Python accuracy.
Every number is copied from a source file as text; the only arithmetic is formatting a count as a percentage (905/1500 -> 60.33%) and
"Unsure rate = 100 - kept" in T4. A table whose source is missing says "not available yet" and the script goes on. After each table a provenance line
names the source files with the first 8 hex characters of their SHA256. The last line says which tables are complete.

Sources and the writers that produce them:
  <eval-dir>/reproduce_released_float64.txt, released_float32.txt, baseline_vs_mirror.txt   eval_checkpoint.py (results tables, PAIRED DIFFERENCES,
        SIGNER-LEVEL BOOTSTRAP); baseline_vs_mirror.txt has the baseline as checkpoint A and the mirror-trained one as B (run_training_pipeline.py stage 4)
  --calibration-report (default: every *_report.txt of <eval-dir> that starts like one)   calibrate_checkpoint.py report_lines
  --parity (default demo/results_onnx_parity.txt, the v1 table) and <eval-dir>/stgcn_v2_*_parity.txt   onnx_parity.py / export_onnx_candidate.py
  --browser (repeatable; default: every web/test/results_browser_accuracy_pooled*.txt that exists, the tracked v1 file first, then the tagged v2 files)
        accuracy_browser_vs_python_pooled.mjs; T5 has one block per file, labelled by its tag, each with its own source line
The only file written is --out, which must be under data\\ (git-ignored): it is written to a temporary name and renamed.
"""
import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NOT_YET = "not available yet"
CELL = r"(\d+)/(\d+) (\d+\.\d\d)%"
SIGNED = r"([+-]\d+\.\d\d)"
EVAL_FILES = (("reproduce_released_float64.txt", "A", "released weights"), ("released_float32.txt", "A", "released weights"),
              ("baseline_vs_mirror.txt", "A", "baseline (ours)"), ("baseline_vs_mirror.txt", "B", "mirror-trained (ours)"))
PAIRED_FILE = "baseline_vs_mirror.txt"
COMPARISONS = ("B default minus A default", "B mirror V2 minus A mirror V2", "B default minus A mirror V2")
COMPARISON_NAMES = {"B default minus A default": "default: mirror-trained - baseline",
                    "B mirror V2 minus A mirror V2": "mirror V2: mirror-trained - baseline",
                    "B default minus A mirror V2": "mirror-trained default - baseline with test-time mirror V2"}


class Unreadable(Exception):
    """A source file exists but is not in the format the writer produces; the message is a plain phrase (no data)."""


def sha8(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def read_text(path):
    return Path(path).read_text(encoding="utf-8")


def percent(count, total):
    return f"{100 * count / total:.2f}%"


# ---- parsers (one per writer)

def parse_eval(text):
    """A results file of eval_checkpoint.py: {'clips', 'signers', 'dtype', 'checkpoints': {tag: {...}}, 'paired': {...}, 'signer_level': {...}}."""
    head = re.search(r"^set: (\w+) signers, (\d+) clips, (\d+) signers; dtype (\w+); device (\w+); batches of (\d+)$", text, re.M)
    if not head or not text.startswith("CHECKPOINT EVALUATION"):
        raise Unreadable("not a results file of eval_checkpoint.py")
    main, _, tail = text.partition("\nSIGNER-LEVEL BOOTSTRAP")
    result = {"clips": int(head.group(2)), "signers": int(head.group(3)), "dtype": head.group(4), "checkpoints": {}, "paired": {}, "signer_level": None}
    for m in re.finditer(r"^checkpoint ([AB]): (.+?), SHA256 ([0-9a-f]{64}); format: (.*)$", main, re.M):
        result["checkpoints"][m.group(1)] = {"released": "the released weights" in m.group(4), "rows": [], "pooled": None, "intervals": {}}
    blocks = list(re.finditer(r"^checkpoint ([AB])$", main, re.M))
    for i, m in enumerate(blocks):
        tag = m.group(1)
        if tag not in result["checkpoints"]:
            raise Unreadable(f"a table for checkpoint {tag} without its checkpoint line")
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(main)
        for cut in ("\nPAIRED DIFFERENCES", "\nper-clip logits"):
            at = main.find(cut, m.end())
            if m.end() <= at < end:
                end = at
        block = main[m.end():end]
        entry = result["checkpoints"][tag]
        for row in re.finditer(r"^(signer \d+|pooled)\s+(\d+)\s+" + r"\s*".join([CELL] * 4) + r"$", block, re.M):
            g = row.groups()
            cells = [{"hits": int(g[2 + 3 * k]), "n": int(g[3 + 3 * k]), "pct": g[4 + 3 * k]} for k in range(4)]
            record = {"label": g[0], "clips": int(g[1]), "default1": cells[0], "default5": cells[1], "mirror1": cells[2], "mirror5": cells[3]}
            if g[0] == "pooled":
                entry["pooled"] = record
            else:
                entry["rows"].append(record)
        for m2 in re.finditer(r"^pooled (default|mirror V2) (top-1|top-5): (\d+\.\d\d)% \[(\d+\.\d\d)%, (\d+\.\d\d)%\] \(95% bootstrap over clips, "
                              r"2000 resamples, seed 42\)$", block, re.M):
            entry["intervals"][(m2.group(1), m2.group(2))] = (m2.group(3), m2.group(4), m2.group(5))
        if entry["pooled"] is None or len(entry["intervals"]) != 4 or len(entry["rows"]) != result["signers"]:
            raise Unreadable(f"the table of checkpoint {tag} is incomplete")
    if not result["checkpoints"] or len(blocks) != len(result["checkpoints"]):
        raise Unreadable("no checkpoint table")
    if "PAIRED DIFFERENCES" in main:
        section = main[main.index("PAIRED DIFFERENCES"):]
        section = section[:section.index("per-clip logits")] if "per-clip logits" in section else section
        label = None
        for line in section.splitlines()[1:]:
            if line and not line.startswith(" "):
                label = line.split(" (")[0]
                continue
            m3 = re.match(r"^  (top-[15]): " + SIGNED + r" points \[" + SIGNED + ", " + SIGNED + r"\]; discordant clips: only B right (\d+), only A right (\d+), "
                          r"same (\d+)$", line)
            if m3 and label:
                result["paired"][(label, m3.group(1))] = {"diff": m3.group(2), "low": m3.group(3), "high": m3.group(4),
                                                          "b_only": int(m3.group(5)), "a_only": int(m3.group(6)), "same": int(m3.group(7))}
        if len(result["paired"]) != 6:
            raise Unreadable("the PAIRED DIFFERENCES section is incomplete")
    if tail:
        result["signer_level"] = parse_signer_level("SIGNER-LEVEL BOOTSTRAP" + tail)
    return result


def parse_signer_level(text):
    """The section added by eval_checkpoint.py: {'single': {(tag, mode, top): (mean, low, high, signers)}, 'paired': {(label, top): {...}}}."""
    out = {"single": {}, "paired": {}, "warning": "wide and rough" in text}
    for m in re.finditer(r"^checkpoint ([AB]) pooled (default|mirror V2) (top-[15]): (\d+\.\d\d)% \[(\d+\.\d\d)%, (\d+\.\d\d)%\] "
                         r"\(95% bootstrap over (\d+) signers\)$", text, re.M):
        out["single"][(m.group(1), m.group(2), m.group(3))] = (m.group(4), m.group(5), m.group(6), int(m.group(7)))
    if "SIGNER-LEVEL PAIRED DIFFERENCES" in text:
        label = top = None
        for line in text[text.index("SIGNER-LEVEL PAIRED DIFFERENCES"):].splitlines()[1:]:
            if line and not line.startswith(" "):
                label = line.split(" (")[0]
                continue
            m = re.match(r"^  (top-[15]): " + SIGNED + r" points \[" + SIGNED + ", " + SIGNED + r"\] \(95% bootstrap over (\d+) signers\); "
                         r"B better in (\d+) of (\d+) signers \(equal in (\d+)\)$", line)
            if m and label:
                top = (label, m.group(1))
                out["paired"][top] = {"diff": m.group(2), "low": m.group(3), "high": m.group(4), "signers": int(m.group(5)), "better": int(m.group(6)),
                                      "of": int(m.group(7)), "equal": int(m.group(8)), "per_signer": []}
                continue
            m = re.match(r"^    signer (\d+): A (\d+\.\d\d)%, B (\d+\.\d\d)%, difference " + SIGNED + " points$", line)
            if m and top:
                out["paired"][top]["per_signer"].append(m.groups())
        if len(out["paired"]) != 6 or not all(v["of"] == v["signers"] == len(v["per_signer"]) for v in out["paired"].values()):
            raise Unreadable("the SIGNER-LEVEL PAIRED DIFFERENCES section is incomplete")
    if len(out["single"]) % 4 or not out["single"]:
        raise Unreadable("the SIGNER-LEVEL BOOTSTRAP section is incomplete")
    return out


def parse_calibration(text):
    """A report of calibrate_checkpoint.py: {'checkpoint': name or None, 'modes': {label: {...}}}; only the blocks of report_lines are required."""
    modes = {}
    parts = re.split(r"^--- (default mode|mirror V2) ---$", text, flags=re.M)
    for label, body in zip(parts[1::2], parts[2::2]):
        number = r"(?:np\.float64\()?([-+0-9.eE]+)\)?"
        found = {}
        for key, pattern in (("clips", r"^clips (\d+); val top-1 (\d+)/\d+ = (\d+\.\d\d)%, top-5 (\d+)/\d+ = (\d+\.\d\d)%$"),
                             ("temperature", r"^temperature +" + number + "$"), ("min_coverage", r"^min_coverage +" + number + "$"),
                             ("conf_threshold", r"^conf_threshold +" + number + "$"),
                             ("ece", r"^ECE \((\d+) bins\) before scaling \(T=1\): (\d+\.\d{4}); after scaling \(fitted T\): (\d+\.\d{4})$"),
                             ("kept", r"^threshold rule: (\d+\.\d)% of the clips have calibrated confidence >= conf_threshold \(the rule aims at (\d+)%\); "
                                      r"top-1 among them (\d+\.\d\d|nan)%$"),
                             ("low_coverage", r"^clips with hand coverage below min_coverage: (\d+\.\d)%$")):
            m = re.search(pattern, body, re.M)
            if not m:
                raise Unreadable(f"the block '{label}' of a calibration report lacks its '{key}' line")
            found[key] = m.groups()
        modes[label] = found
    if not modes:
        raise Unreadable("no calibration block")
    name = re.search(r"^checkpoint: (.+?), SHA256 [0-9a-f]{64};", text, re.M)
    return {"checkpoint": name.group(1) if name else None, "modes": modes}


def parse_parity_v1(text):
    """The G4 table of demo/results_onnx_parity.txt: [(set, max|d|, top-1 agreement, top-5 agreement, G4)], and the overall G4 verdict."""
    start = text.find("\nset ")
    stop = text.find("Where the difference comes from")
    if start < 0 or stop < 0:
        raise Unreadable("the G4 parity table was not found")
    rows = []
    for line in text[start:stop].splitlines():
        m = re.match(r"^(\(\w\) .+?)\s{2,}(\S+)\s+(\S+)\s+(\d+/\d+)\s+(\d+/\d+)\s+(\S+)\s+(PASS|FAIL)$", line)
        if m:
            rows.append((m.group(1), m.group(2), m.group(4), m.group(5), m.group(7)))
    verdict = re.search(r"^G4 \(logit tolerance ([\d.]+)\): (PASS|FAIL)$", text, re.M)
    if not rows or not verdict:
        raise Unreadable("no parity rows or no G4 line")
    return rows, verdict.groups()


def parse_parity_candidate(text):
    """A parity file of export_onnx_candidate.py."""
    m = re.search(r"^max abs logit difference (\S+) \(tolerance (\S+)\); top-1 agreement (\d+/\d+)$", text, re.M)
    verdict = re.search(r"^(PASS|FAIL)$", text, re.M)
    if not (text.startswith("ONNX CANDIDATE PARITY") and m and verdict):
        raise Unreadable("not a parity file of export_onnx_candidate.py")
    return m.group(1), m.group(2), m.group(3), verdict.group(1)


def parse_browser(text):
    """results_browser_accuracy_pooled.txt: {'clips', mode: {...}}."""
    if not text.startswith("TOP-1 ACCURACY ON BROWSER LANDMARKS"):
        raise Unreadable("not a browser accuracy result file")
    out = {}
    for mode, body in zip(*[iter(re.split(r"^--- (default|mirror) ---$", text, flags=re.M)[1:])] * 2):
        found = {}
        for key, pattern in (("python", r"^top-1 accuracy, Python landmarks: +(\d+\.\d\d)% \((\d+)/(\d+)\)$"),
                             ("browser", r"^top-1 accuracy, browser landmarks: (\d+\.\d\d)% \((\d+)/(\d+)\)$"),
                             ("difference", r"^difference: (-?\d+\.\d\d) points, 95% CI \[(-?\d+\.\d\d), (-?\d+\.\d\d)\]$"),
                             ("agreement", r"^top-1 agreement: (\d+\.\d\d)% \((\d+)/(\d+)\)$"),
                             ("unsure", r"^Unsure flag agreement: (\d+\.\d\d)% \((\d+)/(\d+)\)$")):
            m = re.search(pattern, body, re.M)
            if not m:
                raise Unreadable(f"the '{mode}' block of the browser file lacks '{key}'")
            found[key] = m.groups()
        verdict = re.search(r"^G4 (PASS|FAIL)", body, re.M)
        found["g4"] = verdict.group(1) if verdict else None
        out[mode] = found
    if set(out) != {"default", "mirror"}:
        raise Unreadable("the browser file lacks the default or the mirror block")
    return out


# ---- tables

def md_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def provenance(paths):
    names = [f"{Path(p).name} ({sha8(p)})" for p in paths]
    return ["", "Source: " + (", ".join(names) if names else "none found") + "."]


class Loader:
    """Reads each source once; remembers what was read (for the provenance lines) and what could not be."""

    def __init__(self):
        self.cache = {}

    def get(self, path, parser):
        key = (str(path), parser.__name__)
        if key not in self.cache:
            path = Path(path)
            if not path.is_file():
                self.cache[key] = ("missing", None)
            else:
                try:
                    self.cache[key] = ("ok", parser(read_text(path)))
                except Unreadable as error:
                    self.cache[key] = ("unreadable", str(error))
                except (OSError, UnicodeDecodeError, ValueError):
                    self.cache[key] = ("unreadable", "the file could not be read")
        return self.cache[key]


def eval_rows(loader, eval_dir):
    """[(label, tag, file path, parsed file, entry)] for every checkpoint found, and [(file name, reason)] for unusable files."""
    rows, problems = [], []
    for name, tag, base in EVAL_FILES:
        path = Path(eval_dir) / name
        state, parsed = loader.get(path, parse_eval)
        if state == "missing":
            continue
        if state == "unreadable":
            if not any(p[0] == name for p in problems):
                problems.append((name, parsed))
            continue
        entry = parsed["checkpoints"].get(tag)
        if entry is None:
            problems.append((name, f"no checkpoint {tag}"))
        elif base.startswith("released") != entry["released"]:
            problems.append((name, f"checkpoint {tag} is " + ("" if entry["released"] else "not ") + "the released weights, not what the file name says"))
        else:
            rows.append((f"{base} ({parsed['dtype']})", tag, path, parsed, entry))
    return rows, problems


def note_problems(problems):
    return [f"{name}: could not be used ({reason})." for name, reason in problems]


def table_t1(loader, eval_dir):
    rows, problems = eval_rows(loader, eval_dir)
    lines = ["## T1. Top-1 and top-5 accuracy on the test signers, 95% bootstrap interval over clips (2000 resamples, seed 42)", ""]
    if not rows:
        lines += [NOT_YET + ".", *note_problems(problems)]
        return lines, "missing", []
    body = []
    for label, tag, path, parsed, entry in rows:
        cells = [f"{entry['intervals'][(m, t)][0]}% [{entry['intervals'][(m, t)][1]}%, {entry['intervals'][(m, t)][2]}%]"
                 for m in ("default", "mirror V2") for t in ("top-1", "top-5")]
        pooled = entry["pooled"]
        for key, cell in zip(("default1", "default5", "mirror1", "mirror5"), cells):          # the interval line and the count line must agree
            if cell.split("%")[0] != pooled[key]["pct"] or percent(pooled[key]["hits"], pooled[key]["n"]) != pooled[key]["pct"] + "%":
                raise Unreadable("a count and its percentage disagree in a results file")
        body.append([label, str(pooled["clips"]), *cells])
    lines += md_table(["checkpoint", "clips", "default top-1", "default top-5", "mirror V2 top-1", "mirror V2 top-5"], body)
    labels = {r[0].rsplit(" (", 1)[0] for r in rows}            # the label without the dtype
    complete = {"released weights", "baseline (ours)", "mirror-trained (ours)"} <= labels
    lines += note_problems(problems)
    return lines, "complete" if complete and not problems else "partial", sorted({r[2] for r in rows}, key=str)


def table_t2(loader, eval_dir):
    path = Path(eval_dir) / PAIRED_FILE
    lines = ["## T2. Paired differences, mirror-trained (B) minus baseline (A), same clips", ""]
    state, parsed = loader.get(path, parse_eval)
    if state != "ok" or not parsed["paired"]:
        reason = "" if state == "missing" else f" ({parsed if state == 'unreadable' else 'the file has no PAIRED DIFFERENCES section'})"
        return lines + [NOT_YET + reason + "."], "missing", []
    level = parsed["signer_level"]
    rows = []
    for label in COMPARISONS:
        for top in ("top-1", "top-5"):
            clip = parsed["paired"][(label, top)]
            sig = level["paired"].get((label, top)) if level else None
            rows.append([COMPARISON_NAMES[label], top, f"{clip['diff']} [{clip['low']}, {clip['high']}]",
                         f"only B right {clip['b_only']}, only A right {clip['a_only']}, same {clip['same']}",
                         f"{sig['diff']} [{sig['low']}, {sig['high']}] ({sig['signers']} signers)" if sig else NOT_YET,
                         f"{sig['better']} of {sig['of']} signers" if sig else NOT_YET])
    lines += ["Differences in percentage points. Clip-level: 95% bootstrap over clips (2000 resamples, seed 42). Signer-level: 95% bootstrap over signers "
              "(the same signer resample for A and B), reported next to, never instead of, the clip-level interval: with few signers it is wide and rough.", ""]
    lines += md_table(["comparison", "metric", "difference, clip-level [95% interval]", "discordant clips", "difference, signer-level [95% interval]",
                       "B better in"], rows)
    return lines, "complete" if level else "partial", [path]


def table_t3(loader, eval_dir):
    rows, problems = eval_rows(loader, eval_dir)
    lines = ["## T3. Top-1 accuracy per signer (S1..SN: order of the results file only; correct clips / clips)", ""]
    if not rows:
        return lines + [NOT_YET + ".", *note_problems(problems)], "missing", []
    n = max(len(r[4]["rows"]) for r in rows)
    header = ["signer"] + [f"{r[0]}, {mode}" for r in rows for mode in ("default", "mirror V2")]
    body = []
    for i in range(n):
        line = [f"S{i + 1}"]
        for _, _, _, _, entry in rows:
            row = entry["rows"][i] if i < len(entry["rows"]) else None
            for key in ("default1", "mirror1"):
                line.append(f"{row[key]['pct']}% ({row[key]['hits']}/{row[key]['n']})" if row else "-")
        body.append(line)
    pooled = ["pooled"]
    for _, _, _, _, entry in rows:
        for key in ("default1", "mirror1"):
            pooled.append(f"{entry['pooled'][key]['pct']}% ({entry['pooled'][key]['hits']}/{entry['pooled'][key]['n']})")
    body.append(pooled)
    lines += md_table(header, body) + note_problems(problems)
    labels = {r[0].rsplit(" (", 1)[0] for r in rows}            # the label without the dtype
    return lines, "complete" if {"released weights", "baseline (ours)", "mirror-trained (ours)"} <= labels and not problems else "partial", \
        sorted({r[2] for r in rows}, key=str)


def find_calibration_reports(eval_dir, given):
    if given:
        return [Path(p) for p in given]
    found = []
    for path in sorted(Path(eval_dir).glob("*_report.txt")) if Path(eval_dir).is_dir() else []:
        try:
            if read_text(path).startswith("CALIBRATION FIT ON THE VALIDATION CLIPS"):
                found.append(path)
        except (OSError, UnicodeDecodeError):
            pass
    return found


def table_t4(loader, eval_dir, given):
    lines = ["## T4. Calibration fitted on the validation clips (temperature scaling, confidence threshold)", ""]
    paths = find_calibration_reports(eval_dir, given)
    body, used, problems = [], [], []
    for path in paths:
        state, parsed = loader.get(path, parse_calibration)
        if state != "ok":
            problems.append((Path(path).name, "the file is missing" if state == "missing" else parsed))
            continue
        used.append(path)
        for label, v in parsed["modes"].items():
            kept = v["kept"][0]
            body.append([Path(path).stem.removesuffix("_report") + (f" ({parsed['checkpoint']})" if parsed["checkpoint"] else ""), label, v["clips"][0], v["clips"][1], v["temperature"][0],
                         f"{v['ece'][1]} -> {v['ece'][2]}", v["conf_threshold"][0], v["min_coverage"][0], f"{kept}%", f"{100 - float(kept):.1f}%",
                         f"{v['low_coverage'][0]}%"])
    if not body:
        return lines + [NOT_YET + ".", *note_problems(problems)], "missing", []
    lines += md_table(["checkpoint", "mode", "validation clips", "val top-1 correct", "temperature T", "ECE before -> after scaling",
                       "confidence threshold", "hand-coverage threshold", "kept (confidence >= threshold)", "Unsure rate by confidence (100 - kept)",
                       "clips below the coverage threshold"], body)
    lines += ["", "ECE: 15 bins. The Unsure rate listed is the share of validation clips below the confidence threshold; clips below the hand-coverage "
                  "threshold are listed separately.", *note_problems(problems)]
    return lines, "complete" if not problems else "partial", used


BROWSER_GLOB = "results_browser_accuracy_pooled*.txt"
BROWSER_PREFIX = "results_browser_accuracy_pooled"


def browser_files(given):
    """The browser result files of T5: the ones given (a path or a list), else every web/test/results_browser_accuracy_pooled*.txt that exists,
    the tracked default file first and the tagged ones after it in name order."""
    if given is None:
        folder = ROOT / "web" / "test"
        return sorted(folder.glob(BROWSER_GLOB), key=lambda p: (p.name != BROWSER_PREFIX + ".txt", p.name)) if folder.is_dir() else []
    return [Path(p) for p in (given if isinstance(given, (list, tuple)) else [given])]


def browser_label(path):
    """'v1 (tracked default file)' for results_browser_accuracy_pooled.txt, else the tag after the prefix (for example stgcn_v2_mirror_custom_calibration)."""
    stem = Path(path).stem
    tag = stem[len(BROWSER_PREFIX):].lstrip("_") if stem.startswith(BROWSER_PREFIX) else stem
    return f"tag: {tag}" if tag else "v1 (tracked default file)"


def table_t5(loader, eval_dir, parity, browser):
    lines = ["## T5. ONNX parity with PyTorch, and browser landmarks against Python landmarks", ""]
    used, parts = [], 0
    parity_rows, notes = [], []
    state, parsed = loader.get(parity, parse_parity_v1)
    if state == "ok":
        used.append(Path(parity))
        for name, worst, top1, top5, g4 in parsed[0]:           # the rows of the G4 table; parsed[1] is the overall verdict
            parity_rows.append(["recognizer v1 (released weights)", name, worst, f"top-1 {top1}, top-5 {top5}", g4])
    elif state == "unreadable":
        notes.append(f"{Path(parity).name}: could not be used ({parsed}).")
    for path in sorted(Path(eval_dir).glob("stgcn_v2_*_parity.txt")) if Path(eval_dir).is_dir() else []:
        state, parsed = loader.get(path, parse_parity_candidate)
        if state == "ok":
            used.append(path)
            parity_rows.append([path.name.removesuffix("_parity.txt"), "test-signer clips, default", parsed[0], f"top-1 {parsed[2]}", parsed[3]])
        else:
            notes.append(f"{path.name}: could not be used ({parsed}).")
    lines.append("**ONNX parity** (maximum absolute logit difference; top-1 agreement with PyTorch, correct/clips)")
    lines.append("")
    if parity_rows:
        parts += 1
        lines += md_table(["model", "set", "max abs logit difference", "top-1 / top-5 agreement", "tolerance check"],
                          parity_rows)
    else:
        lines.append(NOT_YET + ".")
    lines += ["", "**Browser landmarks against Python landmarks** (top-1 accuracy on the same clips; difference = browser minus Python, in points, with the "
                  "95% bootstrap interval over clips; one block per result file)"]
    browser_ok = 0
    paths = browser_files(browser)
    if not paths:
        lines += ["", NOT_YET + "."]
    for path in paths:
        state, parsed = loader.get(path, parse_browser)
        lines += ["", f"*{browser_label(path)}*", ""]
        if state == "ok":
            browser_ok += 1
            used.append(Path(path))
            body = [[mode, v["python"][2], f"{v['python'][0]}% ({v['python'][1]}/{v['python'][2]})", f"{v['browser'][0]}% ({v['browser'][1]}/{v['browser'][2]})",
                     f"{v['difference'][0]} [{v['difference'][1]}, {v['difference'][2]}]", f"{v['agreement'][0]}%", f"{v['unsure'][0]}%"]
                    for mode, v in parsed.items()]
            lines += md_table(["mode", "clips", "Python landmarks top-1", "browser landmarks top-1", "difference [95% interval]", "top-1 agreement",
                               "Unsure-flag agreement"], body)
            lines.append(f"Source: {Path(path).name} ({sha8(path)}).")
        else:
            lines.append(NOT_YET + (f" ({parsed})" if state == "unreadable" else "") + ".")
            if state == "unreadable":
                notes.append(f"{Path(path).name}: could not be used ({parsed}).")
    parts += 1 if browser_ok else 0
    lines += notes
    return lines, "complete" if parts == 2 and not notes and browser_ok == len(paths) else ("partial" if parts else "missing"), used


# ---- the program

def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-dir", type=Path, default=DATA / "eval_checkpoint")
    parser.add_argument("--out", type=Path, default=DATA / "paper_tables" / "tables.md", help="must be under data\\ (git-ignored)")
    parser.add_argument("--calibration-report", type=Path, action="append", help="a <prefix>_report.txt of calibrate_checkpoint.py (repeatable); "
                        "default: those found in --eval-dir")
    parser.add_argument("--parity", type=Path, default=ROOT / "demo" / "results_onnx_parity.txt")
    parser.add_argument("--browser", type=Path, action="append", help="a results_browser_accuracy_pooled*.txt (repeatable); default: all that exist in web\\test")
    return parser.parse_args(argv)


def build(args):
    """(markdown text, {table: status})."""
    loader = Loader()
    builders = [("T1", lambda: table_t1(loader, args.eval_dir)), ("T2", lambda: table_t2(loader, args.eval_dir)),
                ("T3", lambda: table_t3(loader, args.eval_dir)),
                ("T4", lambda: table_t4(loader, args.eval_dir, args.calibration_report)),
                ("T5", lambda: table_t5(loader, args.eval_dir, args.parity, args.browser))]
    out = ["# Result tables (aggregate numbers only: no clip, gloss, participant or signer id)", "",
           "Made by demo/make_tables.py from our result files; every number is copied from a source file."]
    status = {}
    for name, builder in builders:
        try:
            lines, state, sources = builder()
        except Unreadable as error:
            lines, state, sources = [f"## {name}", "", f"{NOT_YET} ({error})."], "missing", []
        status[name] = state
        out += ["", *lines, *provenance(sources)]
    complete = [k for k, v in status.items() if v == "complete"]
    partial = [k for k, v in status.items() if v == "partial"]
    missing = [k for k, v in status.items() if v == "missing"]
    out += ["", f"Tables complete: {', '.join(complete) or 'none'}; incomplete: {', '.join(partial) or 'none'}; not available yet: {', '.join(missing) or 'none'}."]
    return "\n".join(out) + "\n", status


def main(argv=None):
    args = parse(argv)
    out = args.out.resolve()
    if not out.is_relative_to(DATA.resolve()):
        sys.exit("STOP: --out must be under data\\ (git-ignored)")
    text, status = build(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, out)
    print(text.splitlines()[-1])
    print(f"wrote {out.name}, SHA256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    return status


if __name__ == "__main__":
    main()
