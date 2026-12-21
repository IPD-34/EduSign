"""One resumable command for AFTER training has finished. It only calls existing scripts as subprocesses; none of their logic is rewritten.

    .venv_train\\Scripts\\python.exe demo\\finish_v2.py --dry-run          # the plan, what would be skipped, what would stop; runs nothing
    .venv_train\\Scripts\\python.exe demo\\finish_v2.py                    # steps 1-4
    .venv_train\\Scripts\\python.exe demo\\finish_v2.py --steps 3,4 --skip-browser
    .venv_train\\Scripts\\python.exe demo\\finish_v2.py --check-v1         # also reproduce demo\\calibration.json from the released weights (CPU, about 25 min)

Step 0 (always, first) preflight: for both variants (baseline, mirror; seed --seed) best.pt of the training folder, weights\\stgcn_v2_<variant>.onnx and its parity
file (data\\eval_checkpoint\\stgcn_v2_<variant>_parity.txt, which must say PASS) exist; data\\val_calib exists; for the browser step node, the harness test file and
data\\web_check\\browser_extra with .json files exist (without them the harness skips itself and writes nothing); every output below is either absent or finished and
valid; one that exists but is not valid is never overwritten (delete it by hand after looking). All problems are listed together.
Step 1 calibration     calibrate_checkpoint.py --ckpt <best.pt> --dtype float32 --device <cpu> --out-prefix demo\\calibration_v2_<variant>
                       -> calibration_v2_<variant>.json, _mirror.json, _report.txt (validation clips only; the three existing calibration files are never written)
                       --check-v1 adds: calibrate_checkpoint.py --ckpt weights\\ASL_citizen_stgcn_weights.pt --dtype float64 --check-against demo\\calibration.json
Step 2 browser         in web\\: node --test test/accuracy_browser_vs_python_pooled.mjs  with EDUSIGN_ONNX, EDUSIGN_CALIBRATION and EDUSIGN_CALIBRATION_MIRROR set for that child
                       only, one variant after the other -> web\\test\\results_browser_accuracy_pooled_stgcn_v2_<variant>_custom_calibration.txt (the tracked default result file is
                       checked to be unchanged). No Chrome and no server are used by that harness: it reads landmark files extracted earlier. --skip-browser omits it.
Step 3 tables          make_tables.py (with the two new calibration reports and --browser for the tracked v1 result file and each v2 result file); its "Tables complete ..." line is printed. tables.md is regenerated (make_tables replaces it).
Step 4 summary         data\\eval_checkpoint\\finish_summary.txt: aggregate numbers only, and the path and first 8 hex characters of the SHA256 of every output.
Resume: a step skips each variant whose outputs exist and are valid; a failing command stops everything (exit 1, its last 20 lines in the log); Ctrl+C stops the child and
exits 130; run the same command again to continue. Log: weights\\train\\finish_log.txt. No checkpoint is chosen on the test set (best.pt was picked on validation by the
training); the sealed signers are never touched.
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import make_tables as mt                       # only its parsers are reused (no torch); the tables themselves are made by running make_tables.py

ROOT = DEMO.parent
VARIANTS = ("baseline", "mirror")
STEP_NAMES = {1: "calibration", 2: "browser accuracy", 3: "tables", 4: "summary"}
PROTECTED = {"calibration.json", "calibration_mirror.json", "calibration_old_test300.json"}      # calibrate_checkpoint.PROTECTED
ENV_VARS = ("EDUSIGN_ONNX", "EDUSIGN_CALIBRATION", "EDUSIGN_CALIBRATION_MIRROR")
HARNESS = "test/accuracy_browser_vs_python_pooled.mjs"
SUMMARY_END = "END OF SUMMARY"


class Stop(Exception):
    """A clear reason to stop everything (exit 1)."""


def sha8(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def hms(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m{seconds % 60:02d}s"


class Finish:
    def __init__(self, args, root=ROOT):
        self.args = args
        self.root = Path(root)
        self.demo, self.web, self.data = self.root / "demo", self.root / "web", self.root / "data"
        self.out_dir = Path(args.out_dir) if args.out_dir else self.root / "weights" / "train"
        self.eval_dir = Path(args.eval_dir) if args.eval_dir else self.data / "eval_checkpoint"
        self.onnx_dir = Path(args.onnx_dir) if args.onnx_dir else self.root / "weights"
        self.log_path = self.out_dir / "finish_log.txt"
        self.state_path = self.out_dir / "finish_state.json"
        self.summary_path = self.eval_dir / "finish_summary.txt"
        self.tables_path = self.data / "paper_tables" / "tables.md"
        self.tracked_browser = self.web / "test" / "results_browser_accuracy_pooled.txt"
        self.step = 0

    # ---- names of everything this script reads and writes
    def best(self, variant):
        return self.out_dir / f"{variant}_seed{self.args.seed}" / "best.pt"

    def onnx(self, variant):
        return self.onnx_dir / f"stgcn_v2_{variant}.onnx"

    def parity(self, variant):
        return self.eval_dir / f"stgcn_v2_{variant}_parity.txt"

    def prefix(self, variant):
        return self.demo / f"calibration_v2_{variant}"

    def cal_files(self, variant):
        p = self.prefix(variant)
        return [p.parent / f"{p.name}.json", p.parent / f"{p.name}_mirror.json", p.parent / f"{p.name}_report.txt"]

    def browser_result(self, variant):
        return self.web / "test" / f"results_browser_accuracy_pooled_{self.onnx(variant).stem}_custom_calibration.txt"

    # ---- logging and state
    def log(self, message):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [step {self.step}] {message}"
        print(line, flush=True)
        if not self.args.dry_run:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def state(self):
        return json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}

    def update_state(self, key, value, add=False):
        state = self.state()
        state[key] = round(state.get(key, 0) + value, 1) if add else value
        temporary = self.state_path.with_name(self.state_path.name + ".tmp")
        temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(temporary, self.state_path)

    # ---- validity of outputs (the parsers of make_tables.py)
    def calibration_valid(self, variant):
        files = self.cal_files(variant)
        try:
            for path in files[:2]:
                values = json.loads(path.read_text(encoding="utf-8"))
                if set(values) != {"temperature", "min_coverage", "conf_threshold"} or not all(isinstance(v, (int, float)) for v in values.values()):
                    return False
            return set(mt.parse_calibration(files[2].read_text(encoding="utf-8"))["modes"]) == {"default mode", "mirror V2"}
        except (OSError, ValueError, mt.Unreadable):
            return False

    def browser_valid(self, variant):
        try:
            return set(mt.parse_browser(self.browser_result(variant).read_text(encoding="utf-8"))) == {"default", "mirror"}
        except (OSError, ValueError, mt.Unreadable):
            return False

    def parity_pass(self, variant):
        try:
            return mt.parse_parity_candidate(self.parity(variant).read_text(encoding="utf-8"))[3] == "PASS"
        except (OSError, ValueError, mt.Unreadable):
            return False

    def tables_valid(self):
        """tables.md was made from the current reports: its last line is make_tables' and its provenance names both reports with their present SHA256 prefixes."""
        try:
            text = self.tables_path.read_text(encoding="utf-8")
            reports = [self.cal_files(v)[2] for v in VARIANTS] + self.browser_files()
            return text.rstrip().splitlines()[-1].startswith("Tables complete:") and all(f"{r.name} ({sha8(r)})" in text for r in reports)
        except (OSError, UnicodeDecodeError, IndexError):
            return False

    def summary_valid(self):
        try:
            return self.summary_path.read_text(encoding="utf-8").rstrip().endswith(SUMMARY_END)
        except (OSError, UnicodeDecodeError):
            return False

    def outputs_state(self, paths, valid):
        """'done' (all exist and valid), 'absent' (none exist) or 'conflict' (anything else: never overwritten)."""
        exist = [p.exists() for p in paths]
        if not any(exist):
            return "absent"
        return "done" if all(exist) and valid() else "conflict"

    def variant_status(self, step, variant):
        if step == 1:
            return self.outputs_state(self.cal_files(variant), lambda: self.calibration_valid(variant))
        return self.outputs_state([self.browser_result(variant)], lambda: self.browser_valid(variant))

    # ---- preflight
    def preflight(self, steps):
        problems = []
        for variant in VARIANTS:
            if 1 in steps and not self.best(variant).is_file():
                problems.append(f"{variant}: best.pt not found ({self.best(variant)})")
            if 2 in steps:
                if not self.onnx(variant).is_file():
                    problems.append(f"{variant}: {self.onnx(variant).name} not found")
                if not self.parity(variant).is_file():
                    problems.append(f"{variant}: parity file {self.parity(variant).name} not found")
                elif not self.parity_pass(variant):
                    problems.append(f"{variant}: parity file {self.parity(variant).name} does not say PASS")
        if 1 in steps and not (self.data / "val_calib").is_dir():
            problems.append("data\\val_calib does not exist")
        if 2 in steps:
            if not self.node():
                problems.append("node is not installed or not on PATH (needed for the browser step; or use --skip-browser)")
            if not (self.web / HARNESS).is_file():
                problems.append(f"the harness web\\{HARNESS.replace('/', chr(92))} does not exist")
            extra = self.data / "web_check" / "browser_extra"
            if not (extra.is_dir() and any(extra.glob("*.json"))):
                problems.append("data\\web_check\\browser_extra is missing or empty: the harness would skip itself and write nothing")
        for step in (1, 2):
            if step in steps:
                for variant in VARIANTS:
                    names = self.cal_files(variant) if step == 1 else [self.browser_result(variant)]
                    clash = [n.name for n in names if n.name in PROTECTED]
                    if clash:
                        problems.append(f"{variant}: output {clash[0]} is a protected calibration name")
                    if self.variant_status(step, variant) == "conflict":
                        problems.append(f"{variant}: step {step} outputs exist but are incomplete or invalid ("
                                        + ", ".join(n.name for n in names if n.exists()) + "); not overwriting, look at them and delete by hand")
        if self.args.check_v1 and 1 in steps and not (self.root / "weights" / "ASL_citizen_stgcn_weights.pt").is_file():
            problems.append("--check-v1 needs weights\\ASL_citizen_stgcn_weights.pt")
        if self.args.check_v1 and not (self.demo / "calibration.json").is_file():
            problems.append("--check-v1 needs demo\\calibration.json")
        return problems

    def node(self):
        return shutil.which("node")

    # ---- commands (what is run: tests replace these with fakes)
    def py(self, script, *args):
        return [sys.executable, "-I", "-B", str(self.demo / script), *[str(a) for a in args]]

    def command_calibrate(self, variant):
        return self.py("calibrate_checkpoint.py", "--ckpt", self.best(variant), "--dtype", "float32", "--device", self.args.device,
                       "--out-prefix", self.prefix(variant))

    def command_check_v1(self):
        return self.py("calibrate_checkpoint.py", "--ckpt", self.root / "weights" / "ASL_citizen_stgcn_weights.pt", "--dtype", "float64", "--device", "cpu",
                       "--check-against", self.demo / "calibration.json")

    def command_browser(self, variant):
        return [self.node() or "node", "--test", HARNESS]

    def env_browser(self, variant):
        files = self.cal_files(variant)
        return {"EDUSIGN_ONNX": str(self.onnx(variant)), "EDUSIGN_CALIBRATION": str(files[0]), "EDUSIGN_CALIBRATION_MIRROR": str(files[1])}

    def browser_files(self):
        """The browser result files make_tables gets: the tracked v1 file and the v2 result files, those that exist."""
        return [p for p in [self.tracked_browser] + [self.browser_result(v) for v in VARIANTS] if p.is_file()]

    def command_tables(self):
        return self.py("make_tables.py", "--eval-dir", self.eval_dir, "--out", self.tables_path,
                       *[a for v in VARIANTS for a in ("--calibration-report", self.cal_files(v)[2])],
                       *[a for p in self.browser_files() for a in ("--browser", p)])

    # ---- running a child
    def child_env(self, extra=None):
        env = {k: v for k, v in os.environ.items() if k not in ENV_VARS}             # nothing inherited leaks into a child
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env.update(extra or {})
        return env

    def run_command(self, command, env=None, cwd=None):
        shown = " ".join(str(c) for c in command)
        self.log("running: " + shown + (" with " + ", ".join(env) if env else ""))
        tail = collections.deque(maxlen=20)
        process = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", cwd=cwd or self.root, env=self.child_env(env))
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                tail.append(line.rstrip())
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
            self.log("stopped by Ctrl+C; run the same command again to continue")
            raise SystemExit(130)
        finally:
            getattr(process.stdout, "close", lambda: None)()
        if code != 0:
            self.log(f"FAILED (exit code {code}): {shown}")
            self.log("last 20 lines of its output:")
            for line in tail:
                self.log("| " + line)
            raise Stop(f"a command failed (exit code {code}); see {self.log_path}")
        return list(tail)

    # ---- the steps
    def step_calibration(self):
        if self.args.check_v1:
            if self.state().get("check_v1") == "MATCH":
                self.log("v1 calibration reproduction skipped: it matched in an earlier run")
            else:
                self.run_command(self.command_check_v1())
                self.update_state("check_v1", "MATCH")
        for variant in VARIANTS:
            status = self.variant_status(1, variant)
            if status == "done":
                self.log(f"{variant}: calibration skipped: its three files exist and are valid")
                continue
            if status == "conflict":
                raise Stop(f"{variant}: calibration outputs exist but are not valid; not overwriting")
            self.run_command(self.command_calibrate(variant))
            if not self.calibration_valid(variant):
                raise Stop(f"{variant}: calibrate_checkpoint.py finished but its three files are not valid")

    def step_browser(self):
        before = sha8(self.tracked_browser) if self.tracked_browser.is_file() else None
        for variant in VARIANTS:
            status = self.variant_status(2, variant)
            if status == "done":
                self.log(f"{variant}: browser accuracy skipped: {self.browser_result(variant).name} exists and is valid")
                continue
            if status == "conflict":
                raise Stop(f"{variant}: {self.browser_result(variant).name} exists but is not valid; not overwriting")
            if not self.calibration_valid(variant):
                raise Stop(f"{variant}: its calibration files are missing or invalid (run step 1)")
            try:
                self.run_command(self.command_browser(variant), env=self.env_browser(variant), cwd=self.web)
            except Stop as error:
                raise Stop(f"{variant}: the browser harness could not run ({error})")
            if not self.browser_valid(variant):
                raise Stop(f"{variant}: the harness finished but wrote no valid {self.browser_result(variant).name} (it skips itself when "
                           f"data\\web_check\\browser_extra or web\\models is missing)")
            after = sha8(self.tracked_browser) if self.tracked_browser.is_file() else None
            if after != before:
                raise Stop(f"the tracked {self.tracked_browser.name} changed during the run; it must not")

    def step_tables(self):
        if self.tables_valid():
            self.log("tables skipped: tables.md was made from the current calibration reports")
        else:
            tail = self.run_command(self.command_tables())
            if not self.tables_valid():
                raise Stop("make_tables.py finished but tables.md is not as expected")
            self.log("make_tables: " + next((l for l in reversed(tail) if l.startswith("Tables complete:")), "no final line"))
            return
        self.log("make_tables: " + self.tables_path.read_text(encoding="utf-8").rstrip().splitlines()[-1])

    def step_summary(self):
        if self.summary_valid():
            self.log("summary skipped: finish_summary.txt exists and is complete")
            return
        text, complete = self.summary_text()
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.summary_path.with_name(self.summary_path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, self.summary_path)               # replaces only an incomplete or absent summary (summary_valid() skipped a finished one)
        self.log(f"wrote {self.summary_path.name}, complete: {'yes' if complete else 'no'}")

    def summary_text(self):
        lines = ["FINISH V2 SUMMARY (aggregate numbers only: no clip, gloss, participant or signer id)", "",
                 f"seed {self.args.seed}; calibration fitted on validation clips only (float32, {self.args.device}); best.pt of each variant was chosen by the training on "
                 f"held-out validation, nothing was selected on the test set"]
        missing, outputs = [], []

        def fail(what):
            missing.append(what)

        lines += ["", "CALIBRATION (validation clips)"]
        for variant in VARIANTS:
            report = self.cal_files(variant)[2]
            if not self.calibration_valid(variant):
                fail(f"{variant} calibration")
                lines.append(f"{variant}: not available yet")
                continue
            outputs += self.cal_files(variant)
            parsed = mt.parse_calibration(report.read_text(encoding="utf-8"))
            for label, v in parsed["modes"].items():
                lines.append(f"{variant}, {label}: {v['clips'][0]} clips, val top-1 {v['clips'][1]}, temperature {v['temperature'][0]}, ECE {v['ece'][1]} -> {v['ece'][2]}, "
                             f"confidence threshold {v['conf_threshold'][0]}, hand-coverage threshold {v['min_coverage'][0]}, kept {v['kept'][0]}%, "
                             f"clips below the coverage threshold {v['low_coverage'][0]}%")
        lines += ["", "ONNX PARITY (from the parity files of export_onnx_candidate.py)"]
        for variant in VARIANTS:
            try:
                worst, tolerance, agreement, verdict = mt.parse_parity_candidate(self.parity(variant).read_text(encoding="utf-8"))
                lines.append(f"{variant}: max abs logit difference {worst} (tolerance {tolerance}), top-1 agreement {agreement}, {verdict}")
                outputs += [self.parity(variant), self.onnx(variant)]
            except (OSError, mt.Unreadable):
                fail(f"{variant} parity")
                lines.append(f"{variant}: not available yet")
        lines += ["", "BROWSER LANDMARKS AGAINST PYTHON LANDMARKS (pooled, with each model's own calibration; difference = browser minus Python, in points)"]
        for variant in VARIANTS:
            if self.args.skip_browser and not self.browser_result(variant).exists():
                lines.append(f"{variant}: not run (--skip-browser)")
                fail(f"{variant} browser accuracy")
                continue
            try:
                parsed = mt.parse_browser(self.browser_result(variant).read_text(encoding="utf-8"))
            except (OSError, mt.Unreadable):
                fail(f"{variant} browser accuracy")
                lines.append(f"{variant}: not available yet")
                continue
            outputs.append(self.browser_result(variant))
            for mode, v in parsed.items():
                lines.append(f"{variant}, {mode}: Python {v['python'][0]}% ({v['python'][1]}/{v['python'][2]}), browser {v['browser'][0]}% ({v['browser'][1]}/{v['browser'][2]}), "
                             f"difference {v['difference'][0]} [{v['difference'][1]}, {v['difference'][2]}], top-1 agreement {v['agreement'][0]}%, G4 {v['g4']}")
        lines += ["", "TABLES"]
        try:
            lines.append(self.tables_path.read_text(encoding="utf-8").rstrip().splitlines()[-1])
            outputs.append(self.tables_path)
        except (OSError, IndexError):
            fail("tables")
            lines.append("not available yet")
        lines += ["", "V1 CALIBRATION REPRODUCTION (released weights vs demo\\calibration.json)",
                  {"MATCH": "MATCH to the stored precision", None: "not run (--check-v1 not given or not finished)"}.get(self.state().get("check_v1"), "see the log")]
        lines += ["", "OUTPUT FILES (path relative to the project, first 8 hex characters of the SHA256)"]
        for path in outputs:
            try:
                lines.append(f"{Path(path).resolve().relative_to(self.root.resolve())}  {sha8(path)}")
            except ValueError:
                lines.append(f"{Path(path).name}  {sha8(path)}")
        state = self.state()
        lines += ["", "WALL TIME PER STEP (all runs added up)"]
        lines += [f"step {s} {name}: {hms(state[f'step{s}']) if f'step{s}' in state else 'not run by this command'}" for s, name in STEP_NAMES.items() if s < 4]
        lines += ["", "complete: " + ("yes" if not missing else "no (" + ", ".join(missing) + " missing)"), SUMMARY_END]
        return "\n".join(lines) + "\n", not missing

    # ---- plan and run
    def plan(self, steps):
        lines = [f"steps {','.join(str(s) for s in steps)}; seed {self.args.seed}; calibration device {self.args.device}; browser step "
                 f"{'omitted (--skip-browser)' if 2 not in steps else 'on'}"]
        for step in steps:
            if step == 1:
                if self.args.check_v1:
                    lines.append("  step 1: check v1 (" + ("skip: matched earlier" if self.state().get("check_v1") == "MATCH" else "run") + "): "
                                 + " ".join(map(str, self.command_check_v1())))
                for v in VARIANTS:
                    lines.append(f"  step 1 {v}: {self.variant_status(1, v)} -> " + ("skip" if self.variant_status(1, v) == "done" else "run: "
                                 + " ".join(map(str, self.command_calibrate(v)))))
            elif step == 2:
                for v in VARIANTS:
                    status = self.variant_status(2, v)
                    lines.append(f"  step 2 {v}: {status} -> " + ("skip" if status == "done" else f"run in web\\: {' '.join(map(str, self.command_browser(v)))}")
                                 + f"  env {', '.join(f'{k}={Path(x).name}' for k, x in self.env_browser(v).items())}  -> {self.browser_result(v).name}")
            elif step == 3:
                lines.append("  step 3: " + ("skip (tables.md is current)" if self.tables_valid() else "run: " + " ".join(map(str, self.command_tables()))))
            elif step == 4:
                lines.append("  step 4: " + ("skip (summary complete)" if self.summary_valid() else f"write {self.summary_path}"))
        return lines

    def run(self, steps):
        problems = self.preflight(steps)
        self.step = 0
        for line in self.plan(steps):
            self.log(line)
        if self.args.dry_run:
            if problems:
                self.log("PREFLIGHT WOULD STOP:")
                for p in problems:
                    self.log("  - " + p)
            else:
                self.log("preflight: all checks pass")
            print("dry run: nothing was run or written")
            return
        if problems:
            self.log("preflight FAILED:")
            for p in problems:
                self.log("  - " + p)
            raise Stop("preflight failed: " + "; ".join(problems))
        self.log("preflight: all checks pass")
        for step in steps:
            self.step = step
            began = time.time()
            self.log(f"{STEP_NAMES[step]}: start")
            {1: self.step_calibration, 2: self.step_browser, 3: self.step_tables, 4: self.step_summary}[step]()
            self.update_state(f"step{step}", time.time() - began, add=True)
            self.log(f"{STEP_NAMES[step]}: done in {hms(time.time() - began)}")
        self.step = 0
        self.log("finished")


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the preflight result; run and write nothing")
    parser.add_argument("--steps", default="1,2,3,4", help="a subset of 1,2,3,4 (0, the preflight, always runs)")
    parser.add_argument("--skip-browser", action="store_true", help="omit step 2 (no node needed)")
    parser.add_argument("--check-v1", action="store_true", help="also reproduce demo\\calibration.json from the released weights (CPU, about 25 minutes; default off)")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the training folders baseline_seed<seed> and mirror_seed<seed>")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="calibration scoring (calibrate_checkpoint.py default: cpu)")
    parser.add_argument("--out-dir", type=Path, help="training folders and the log (default weights\\train)")
    parser.add_argument("--eval-dir", type=Path, help="default data\\eval_checkpoint: parity files and finish_summary.txt")
    parser.add_argument("--onnx-dir", type=Path, help="default weights")
    args = parser.parse_args(argv)
    try:
        steps = sorted({int(s) for s in args.steps.split(",") if s.strip()})
    except ValueError:
        parser.error("--steps must be numbers such as 3,4")
    if not steps or any(s not in STEP_NAMES for s in steps):
        parser.error("--steps: choose from 1,2,3,4")
    if args.skip_browser:
        steps = [s for s in steps if s != 2]
    return args, steps


def main(argv=None, root=ROOT):
    args, steps = parse(argv)
    finish = Finish(args, root)
    if not finish.eval_dir.resolve().is_relative_to((finish.data).resolve()):
        sys.exit("STOP: --eval-dir must be under data\\ (git-ignored)")
    try:
        finish.run(steps)
    except Stop as error:
        sys.exit(f"STOP: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
