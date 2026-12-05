# %% Kaggle entry point: one YAML; --dry-run is CPU/memory mocks only.
"""Never installs packages. Real execution is explicitly for Kaggle only."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yaml
from packaging.requirements import Requirement
from core.session import Session, SessionStop, atomic_json, safe_layout, saved_path, within


def installed_versions():
    result = {}
    for name in ("torch", "transformers", "peft", "numpy", "sacrebleu"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = "UNKNOWN (not installed)"
    return result


def environment_differences(path, version=metadata.version):
    differences = []
    path = Path(path)
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            differences.extend(environment_differences(path.parent / line[3:].strip(), version))
        elif line and not line.startswith("--"):
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                actual = version(req.name)
            except metadata.PackageNotFoundError:
                actual = "UNKNOWN (not installed)"
            matches = not actual.startswith("UNKNOWN") and req.specifier.contains(actual, prereleases=True)
            if not matches:
                differences.append({"package": req.name, "expected": str(req.specifier), "installed": actual})
    return differences


def load_config(path, expand=True):
    cfg = yaml.safe_load(Path(path).read_text())
    def walk(value):
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str) and expand:
            result = os.path.expandvars(value)
            if "${" in result:
                raise ValueError("unresolved config environment variable")
            return result
        return value
    return walk(cfg)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_checkpoint(root):
    # Atomic writers publish only final .pt names; .pt.part never matches.
    candidates = list(Path(root).glob("*.pt"))
    return max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else None


class Cache:
    """clip_id final files plus hash receipts; .part/.tmp alone never count."""
    def __init__(self, root, fingerprint):
        self.root, self.fingerprint = Path(root).resolve(), fingerprint

    def path(self, kind, cid):
        if kind not in ("video", "pose") or not re.fullmatch(r"[0-9A-Za-z&._-]+", cid):
            raise ValueError("invalid cache kind/clip ID")
        path = self.root / kind / (cid + (".mp4" if kind == "video" else ".pkl"))
        if not within(path, self.root):
            raise ValueError("cache path escapes session root")
        return path

    def receipt(self, kind, cid):
        return self.path(kind, cid).with_suffix(".done.json")

    def complete(self, kind, cid):
        path, receipt = self.path(kind, cid), self.receipt(kind, cid)
        if not path.is_file() or not receipt.is_file():
            return False
        try:
            value = json.loads(receipt.read_text())
            return (value["fingerprint"] == self.fingerprint and value["sha256"] == file_hash(path)
                    and path.stat().st_size > 0)
        except (OSError, ValueError, KeyError):
            return False

    def finish(self, kind, cid):
        path = self.path(kind, cid)
        atomic_json(self.receipt(kind, cid), {"fingerprint": self.fingerprint, "sha256": file_hash(path)})


class RealBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache_root, self.output = safe_layout(cfg["working_root"], cfg["cache_root"],
                                                   cfg["output_root"], cfg["kaggle_input_root"])
        for path in self.output.rglob("*"):
            if path.is_file():
                if path.name.endswith(".part"):
                    saved_path(path.with_name(path.name[:-5]), self.output)
                    if not within(path, self.output):
                        raise ValueError("partial output path escapes saving root")
                    path.unlink()  # known adapter/JSON staging file, never reused
                else:
                    saved_path(path, self.output)
        self.inputs = {k: str((Path(cfg["kaggle_input_root"]) / v).resolve())
                       for k, v in cfg["kaggle_inputs"].items()}
        if any(not within(p, cfg["kaggle_input_root"]) for p in self.inputs.values()):
            raise ValueError("Kaggle input path escapes configured input root")
        for key in ("checkpoint", "det_model", "pose_model", "references"):
            if not Path(self.inputs[key]).is_file():
                raise FileNotFoundError(f"UNKNOWN/missing configured input: {key}")
        if not Path(self.inputs["unisign_dir"]).is_dir():
            raise FileNotFoundError("UNKNOWN/missing configured Uni-Sign checkout")
        fingerprint = hashlib.sha256((file_hash(self.inputs["det_model"]) + file_hash(self.inputs["pose_model"])
                                      + str(cfg["extraction_device"])).encode()).hexdigest()
        self.cache = Cache(self.cache_root, fingerprint)
        self.fetcher = self.extractor = self.zip = self.wb = None
        import torch
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("real Kaggle run requires CUDA")
        self.gpu_count = torch.cuda.device_count()
        self.gpu_name = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()

    def prepare(self):
        run = dict(self.cfg["run"])
        profile_key = hashlib.sha256(self.cfg["profile"].encode()).hexdigest()
        checkpoint_dir = self.cache_root / "checkpoints" / profile_key
        for key in ("train_manifest", "train_guard_manifest", "validation_manifest", "eval_manifest", "manifest"):
            if key in run:
                run[key] = str((REPO / run[key]).resolve())
        run.update(unisign_dir=self.inputs["unisign_dir"], checkpoint=self.inputs["checkpoint"],
                   references=self.inputs["references"], pose_dir=str(self.cache_root / "pose"),
                   out_dir=str(self.output), checkpoint_dir=str(checkpoint_dir))
        if "init_adapter" in self.inputs:
            run["init_adapter"] = self.inputs["init_adapter"]
        if "adapter" in self.inputs:
            run["adapter_path"] = self.inputs["adapter"]
        if self.cfg["mode"] == "train":
            from train.train_lora import validate_config, manifest_sets
            validate_config(run)
            train, val = manifest_sets(run)
            rows = train + val
            latest = latest_checkpoint(checkpoint_dir)
            if latest is not None:
                run["resume"] = str(latest)
        else:
            from eval.reporting import read_manifest
            if run.get("adapter_path") and not Path(run["adapter_path"]).is_file():
                raise FileNotFoundError("UNKNOWN/missing configured evaluation adapter")
            run["train_manifest"] = str((REPO / run["train_manifest"]).resolve())
            rows = read_manifest(run["manifest"], run.get("limit"), run["train_manifest"])
        self.run_cfg = run
        from eval.run_eval import read_references
        references = read_references(run["references"])
        if {r["clip_id"] for r in rows} - set(references):
            raise ValueError("reference source does not cover selected manifests; STOP before fetching")
        signature = {k:v for k,v in run.items() if k not in ("resume", "out_dir", "checkpoint_dir")}
        signature["selected_rows"] = rows
        self.profile_signature = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        return sorted({r["clip_id"] for r in rows})

    def complete(self, kind, cid):
        return self.cache.complete(kind, cid)

    def fetch(self, cid):
        if self.fetcher is None:
            sys.path.insert(0, str(REPO / "data"))
            import fetch_clips
            self.fetcher = fetch_clips
            self.zip = fetch_clips.RemoteZip(self.cfg.get("clips_url") or fetch_clips.DEFAULT_URL,
                                             timeout=60, support_suffix_range=False)
        path = self.cache.path("video", cid)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fetcher.write_atomic(path, self.zip.read(f"{self.fetcher.PREFIX}{cid}.mp4"))
        self.cache.finish("video", cid)

    def extract(self, cid):
        if self.extractor is None:
            sys.path.insert(0, str(REPO / "data"))
            import extract_rtmw
            self.extractor = extract_rtmw
            self.wb = extract_rtmw.build_extractor(self.cfg["extraction_device"],
                                                   self.inputs["det_model"], self.inputs["pose_model"])
        pose = self.extractor.extract_clip(self.wb, self.cache.path("video", cid), max_frames=256)
        self.extractor.assert_on_cuda(self.wb)
        path = self.cache.path("pose", cid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with tmp.open("wb") as fh:
            pickle.dump(pose, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        self.cache.finish("pose", cid)

    def run(self, session):
        if self.cfg["mode"] == "train":
            from train.train_lora import main
            return main(self.run_cfg, session=session)
        from eval.run_eval import main
        return main(self.run_cfg, session=session, json_only=True)

    def peak(self):
        return self.torch.cuda.max_memory_allocated() / (1024 * 1024)

    def emit(self, report):
        for path in self.output.rglob("*"):
            if path.is_file():
                saved_path(path, self.output)
        path = saved_path(self.output / "timing.json", self.output)
        previous = json.loads(path.read_text())["runs"] if path.exists() else []
        runs = previous + [report]
        atomic_json(path, {"schema_version": 1, "runs": runs,
                           "total_gpu_hours": sum(r["gpu_hours"] for r in runs)})

    def close(self):
        if self.zip is not None:
            self.zip.close()


class MockBackend:
    """Full dry flow; completion is memory only, never media/pose/weight files."""
    gpu_count = 0
    gpu_name = "UNKNOWN (dry-run has no GPU)"
    def __init__(self, cfg):
        self.cfg, self.done = cfg, set()
    def prepare(self):
        return ["fixture_0", "fixture_1"]
    def complete(self, kind, cid):
        return (kind, cid) in self.done
    def fetch(self, cid):
        self.done.add(("video", cid))
    def extract(self, cid):
        self.done.add(("pose", cid))
    def run(self, session):
        started = session.clock()
        session.check()
        session.event("epoch" if self.cfg["mode"] == "train" else "evaluation", started,
                      complete=True, mocked=True)
        return {"mocked": True, "artifact_files_written": False}
    def peak(self):
        return None
    def emit(self, report):
        self.report = report
    def close(self):
        pass


def execute(cfg, *, dry_run=False, backend=None, clock=time.monotonic):
    versions = installed_versions()
    print("installed versions:", json.dumps(versions, sort_keys=True))
    differences = environment_differences(REPO / "requirements-kaggle.txt")
    print("environment differences:", json.dumps(differences, sort_keys=True))
    if differences and not dry_run:
        raise RuntimeError("environment differs from requirements-kaggle.txt; STOP (no installs performed)")
    if cfg["mode"] not in ("train", "eval"):
        raise ValueError("mode must be train or eval")
    session = Session(cfg["limit_seconds"], cfg["reserve_seconds"], clock)
    backend = backend or (MockBackend(cfg) if dry_run else RealBackend(cfg))
    report = {"schema_version": 1, "dry_run": dry_run, "versions": versions,
              "environment_differences": differences, "events": session.events,
              "mode": cfg["mode"], "profile": cfg["profile"], "plan": cfg.get("budget_plan", []),
              "run_id": str(time.time_ns()), "gpu_name": backend.gpu_name,
              "peak_gpu_mem_mb": None, "gpu_hours": None,
              "gpu_memory_scope": "torch allocator only; ONNX Runtime allocation is UNKNOWN"}
    try:
        ids = backend.prepare()
        report["n_clips"] = len(ids)
        for cid in ids:
            session.check()
            if backend.complete("pose", cid):
                session.event("cache_hit", session.clock(), clip_id=cid)
                continue
            if not backend.complete("video", cid):
                started = session.clock()
                backend.fetch(cid)
                session.event("fetch", started, clip_id=cid, complete=True)
            session.check()
            started = session.clock()
            backend.extract(cid)
            session.event("extraction", started, clip_id=cid, complete=True)
            peak = backend.peak()
            if peak is not None:
                report["peak_gpu_mem_mb"] = max(report["peak_gpu_mem_mb"] or peak, peak)
        session.check()
        result = backend.run(session)
        if not dry_run and isinstance(result, dict) and result.get("total_resources", {}).get("peak_gpu_mem_mb") is not None:
            report["peak_gpu_mem_mb"] = max(report["peak_gpu_mem_mb"] or 0, result["total_resources"]["peak_gpu_mem_mb"])
        report["status"] = "dry_run_complete" if dry_run else "complete"
    except SessionStop:
        report["status"] = "stopped_at_reserve"
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        elapsed = clock() - session.started
        report["elapsed_seconds"] = elapsed
        report["gpu_count"] = backend.gpu_count
        report["profile_signature"] = getattr(backend, "profile_signature",
                                               "mock_only" if dry_run else "UNKNOWN (preparation incomplete)")
        if not dry_run:
            report["gpu_hours"] = elapsed * backend.gpu_count / 3600
            peak = backend.peak()
            report["peak_gpu_mem_mb"] = max(report["peak_gpu_mem_mb"] or peak, peak)
        backend.emit(report)
        backend.close()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--finalize", action="store_true", help="remove only the validated temporary session cache before saving outputs")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, expand=not args.dry_run)
    if args.finalize:
        if args.dry_run:
            raise ValueError("--finalize and --dry-run are mutually exclusive")
        cache, _ = safe_layout(cfg["working_root"], cfg["cache_root"], cfg["output_root"], cfg["kaggle_input_root"])
        if cache.exists():
            shutil.rmtree(cache)
        print("validated temporary cache removed; saved adapter/JSON output retained")
        return None
    result = execute(cfg, dry_run=args.dry_run)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
