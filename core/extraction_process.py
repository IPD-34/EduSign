"""P1 extraction CLI in its own venv. Never import extraction libraries here."""
import json
import csv
import os
from pathlib import Path
import subprocess

SITE_QUERY = "import json,site; print(json.dumps(site.getsitepackages()))"


def subprocess_environment(interpreter, runner=subprocess.run, environ=None):
    result = runner([str(interpreter), "-c", SITE_QUERY], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError("env_pose interpreter could not report its site-packages")
    sites = [Path(p) for p in json.loads(result.stdout)]
    # Preserve the venv root rather than resolving its Python symlink to system Python.
    root = Path(interpreter).absolute().parent.parent
    sites = [p for p in sites if p.absolute().is_relative_to(root)]
    if not sites:
        raise ValueError("UNKNOWN: no site-packages belonging to configured env_pose interpreter")
    libs = sorted({str(p) for site in sites for p in site.glob("nvidia/*/lib") if p.is_dir()})
    if not libs:
        raise ValueError("env_pose nvidia/*/lib folders missing; refusing possible CPU fallback")
    env = dict(os.environ if environ is None else environ)
    previous = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + ([previous] if previous else []))
    return env


def extract(interpreter, repo, manifest, clips, output, det_model, pose_model,
            timing_path, seconds_left, *, runner=subprocess.run, exists=None):
    """P1 checks active detector/pose CUDA providers BEFORE its first clip.

    Check its numeric/ID-only JSON attestation again here. Tests use fake child
    processes and a mocked file validator, never real poses or model loading.
    """
    if seconds_left <= 0:
        raise ValueError("no extraction time budget remaining")
    env = subprocess_environment(interpreter, runner)
    timing_path = Path(timing_path)
    if timing_path.exists():
        timing_path.unlink()
    command = [str(interpreter), str(Path(repo) / "data" / "extract_rtmw.py"),
               "--manifest", str(manifest), "--clips", str(clips), "--out", str(output),
               "--device", "cuda", "--det-model", str(det_model), "--pose-model", str(pose_model),
               "--timing-json", str(timing_path), "--time-budget-seconds", str(seconds_left)]
    result = runner(command, env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        if "not running on CUDA" in result.stderr:
            raise RuntimeError("CUDA guard: CPU-only/fallback pose or detector session; no clips admitted")
        raise RuntimeError(f"RTMW subprocess failed (exit {result.returncode}); CUDA or extraction failed; no output admitted")
    if not timing_path.is_file():
        raise RuntimeError("RTMW subprocess omitted completion/CUDA attestation")
    report = json.loads(timing_path.read_text())
    for name in ("detector", "pose"):
        providers = report.get("providers", {}).get(name, [])
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"{name}: CPU-only/fallback provider; output refused")
    completed = [row["clip_id"] for row in report["clips"]]
    with open(manifest, newline="", encoding="utf-8") as fh:
        expected = {row["clip_id"] for row in csv.DictReader(fh)}
    if len(set(completed)) != len(completed):
        raise ValueError("duplicate extraction completion IDs")
    if set(completed) - expected or (not report.get("stopped") and set(completed) != expected):
        raise RuntimeError("partial extraction output: completion IDs do not match manifest")
    check = exists or (lambda p: p.is_file() and p.stat().st_size > 0)
    if any(not check(Path(output) / (cid + ".pkl")) for cid in completed):
        raise RuntimeError("partial extraction output: final pose file missing")
    return report
