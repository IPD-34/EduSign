# %% Kaggle entry point: one YAML; --dry-run is CPU/memory mocks only.
"""Never installs packages. Real execution is explicitly for Kaggle only."""
import argparse
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import re
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yaml
from packaging.requirements import Requirement
from core.session import Session, SessionStop, atomic_json, safe_layout, saved_path, within
from core.extraction_process import extract as extract_subprocess, subprocess_environment


def extraction_gpu_count(cfg):
    count = cfg.get("extraction_gpus", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("extraction_gpus must be an integer >= 1")
    return count


def reference_temp_dir(cfg, cache):
    temp = Path(cfg["reference_temp_dir"]).resolve()
    if temp == cache or not within(temp, cache):
        raise ValueError("reference temporary folder must be strictly inside session cache")
    return temp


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
    cfg = walk(cfg)
    extraction_gpu_count(cfg)
    return cfg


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

    def finish(self, kind, cid, *, extra=None):
        path = self.path(kind, cid)
        receipt = {"fingerprint": self.fingerprint, "sha256": file_hash(path)}
        if extra is not None:
            if set(extra) & set(receipt):
                raise ValueError("receipt metadata cannot replace integrity fields")
            receipt.update(extra)
        atomic_json(self.receipt(kind, cid), receipt)


class RealBackend:
    def __init__(self, cfg):
        extraction_gpu_count(cfg)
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
        if "references" in self.inputs:
            raise ValueError("reference paths in Kaggle inputs are forbidden; use session temporary references")
        self.reference_temp = reference_temp_dir(cfg, self.cache_root)
        for key in ("checkpoint", "det_model", "pose_model"):
            if not Path(self.inputs[key]).is_file():
                raise FileNotFoundError(f"UNKNOWN/missing configured input: {key}")
        if not Path(self.inputs["unisign_dir"]).is_dir():
            raise FileNotFoundError("UNKNOWN/missing configured Uni-Sign checkout")
        fingerprint = hashlib.sha256((file_hash(self.inputs["det_model"]) + file_hash(self.inputs["pose_model"])
                                      + "cuda").encode()).hexdigest()
        self.cache = Cache(self.cache_root, fingerprint)
        self.child_env = None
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
                   pose_dir=str(self.cache_root / "pose"),
                   out_dir=str(self.output), checkpoint_dir=str(checkpoint_dir))
        if self.cfg.get("predictions_dir") is not None:
            from eval.run_eval import validate_predictions_dir
            run.update(predictions_dir=self.cfg["predictions_dir"], working_root=self.cfg["working_root"],
                       output_root=str(self.output), kaggle_input_root=self.cfg["kaggle_input_root"],
                       kaggle_inputs=self.inputs)
            validate_predictions_dir(run)
        if "init_adapter" in self.inputs:
            run["init_adapter"] = self.inputs["init_adapter"]
        if "adapter" in self.inputs:
            run["adapter_path"] = self.inputs["adapter"]
        if self.cfg["mode"] == "train":
            from train.train_lora import validate_config, validate_preparation_config, manifest_sets
            validate_preparation_config(run)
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
        ids = sorted({r["clip_id"] for r in rows})
        run["references"] = self.ensure_references(ids)
        if self.cfg["mode"] == "train":
            validate_config(run)
        from eval.run_eval import read_references
        references = read_references(run["references"])
        if {r["clip_id"] for r in rows} - set(references):
            raise ValueError("reference source does not cover selected manifests; STOP before fetching")
        signature = {k:v for k,v in run.items() if k not in ("resume", "out_dir", "checkpoint_dir")}
        signature["selected_rows"] = rows
        self.profile_signature = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        return ids

    def manifest(self, ids, name):
        path = self.cache_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["clip_id"])
            writer.writerows((cid,) for cid in ids)
        return path

    def environment(self):
        if self.child_env is None:
            self.child_env = subprocess_environment(self.cfg["extractor_python"])
        return self.child_env

    def child(self, command, stage):
        result = subprocess.run(command, env=self.environment(), capture_output=True, text=True, check=False)
        if result.returncode:
            # Do not echo reference subprocess output/errors which may contain text.
            raise RuntimeError(f"{stage} subprocess failed (exit {result.returncode}); child output suppressed")

    def ensure_references(self, ids):
        target = Path(self.cfg.get("references_path") or self.reference_temp / "references.csv").resolve()
        if not within(target, self.reference_temp) or target == self.reference_temp:
            raise ValueError("reference path must remain in configured session temporary folder, outside saved output/inputs")
        from eval.run_eval import read_references
        if target.is_file():
            if set(ids) <= set(read_references(target)):
                return str(target)
            if self.cfg.get("references_path"):
                raise ValueError("authorized existing references do not cover selected clips")
        manifest = self.manifest(ids, "reference_ids.csv")
        command = [self.cfg["extractor_python"], str(REPO / "data" / "fetch_references.py"),
                   "--manifest", str(manifest), "--out", str(target), "--allow-session-temp",
                   "--session-temp-dir", str(self.reference_temp), "--saved-output-dir", str(self.output),
                   "--input-root", self.cfg["kaggle_input_root"]]
        if self.cfg.get("clips_url"):
            command += ["--url", self.cfg["clips_url"]]
        self.child(command, "reference fetch")
        if not target.is_file() or not set(ids) <= set(read_references(target)):
            raise RuntimeError("reference fetch incomplete; no clips fetched")
        return str(target)

    def complete(self, kind, cid):
        return self.cache.complete(kind, cid)

    def import_prebuilt_poses(self, ids):
        directory = self.cfg.get("prebuilt_pose_dir")
        if not directory:
            return
        directory = Path(directory)
        checksum = (directory / "ids.sha256").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
            raise ValueError("invalid prebuilt ids.sha256")
        hashes = {}
        for line in (directory / "files.sha256").read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([0-9a-fA-F]{64})  ([0-9A-Za-z&._-]+)\.pkl", line)
            if not match or match.group(2) in hashes:
                raise ValueError("invalid prebuilt files.sha256")
            hashes[match.group(2)] = match.group(1).lower()
        for cid in ids:
            source = directory / (cid + ".pkl")
            target = self.cache.path("pose", cid)
            if cid not in hashes or not source.is_file():
                self.cache.receipt("pose", cid).unlink(missing_ok=True)
                print(f"prebuilt pose missing for {cid}; extraction required", flush=True)
                continue
            if file_hash(source) != hashes[cid] or not source.stat().st_size:
                self.cache.receipt("pose", cid).unlink(missing_ok=True)
                print(f"prebuilt pose hash mismatch for {cid}; extraction required", flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = target.with_name(target.name + ".part")
            shutil.copyfile(source, staging)
            if file_hash(staging) != hashes[cid]:
                staging.unlink()
                self.cache.receipt("pose", cid).unlink(missing_ok=True)
                print(f"prebuilt pose hash mismatch for {cid}; extraction required", flush=True)
                continue
            staging.replace(target)
            self.cache.finish("pose", cid, extra={"source": "prebuilt", "ids_sha256": checksum})

    def fetch(self, cid):
        self.fetch_many([cid])

    def fetch_many(self, ids):
        manifest = self.manifest(ids, "fetch_ids.csv")
        command = [self.cfg["extractor_python"], str(REPO / "data" / "fetch_clips.py"),
                   "--manifest", str(manifest), "--n", "0", "--out", str(self.cache_root / "video")]
        if self.cfg.get("clips_url"):
            command += ["--url", self.cfg["clips_url"]]
        # Unreceipted final names must not trigger P1's exists-only skip.
        for cid in ids:
            path = self.cache.path("video", cid)
            if path.exists() and not self.cache.complete("video", cid):
                path.unlink()
        self.child(command, "clip fetch")
        for cid in ids:
            path = self.cache.path("video", cid)
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError("clip fetch incomplete")
            self.cache.finish("video", cid)

    def _extract_shards(self, ids, manifest, session, count):
        """Run all children before waiting; reuse the existing validator afterwards."""
        children, timings, budgets = [], [], []
        env = self.environment()
        try:
            for i in range(count):
                timing = self.cache_root / f"extraction_timing_{i}.json"
                if timing.exists():
                    timing.unlink()
                timings.append(timing)
                remaining = session.deadline - session.clock()
                if remaining <= 0:
                    raise ValueError("no extraction time budget remaining")
                budgets.append(remaining)
                command = [str(self.cfg["extractor_python"]), str(REPO / "data" / "extract_rtmw.py"),
                           "--manifest", str(manifest), "--clips", str(self.cache_root / "video"),
                           "--out", str(self.cache_root / "pose"), "--device", "cuda",
                           "--det-model", self.inputs["det_model"], "--pose-model", self.inputs["pose_model"],
                           "--timing-json", str(timing), "--time-budget-seconds", str(remaining),
                           "--shard", f"{i}/{count}"]
                child_env = dict(env, CUDA_VISIBLE_DEVICES=str(i))
                children.append(subprocess.Popen(command, env=child_env,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            pending = set(range(count))
            while pending:
                for i in list(pending):
                    status = children[i].poll()
                    if status is None:
                        continue
                    if status:
                        raise RuntimeError(f"RTMW shard {i}/{count} failed (exit {status}); CUDA/extraction output suppressed")
                    pending.remove(i)
                if pending:
                    time.sleep(0.05)
            results = []
            for i, timing in enumerate(timings):
                assigned = sorted(ids)[i::count]
                # P1 returns before model setup/timing when its shard is empty.
                if not assigned and not timing.is_file():
                    results.append({"clips": [], "stopped": False})
                    continue
                if not timing.is_file():
                    raise RuntimeError(f"RTMW shard {i}/{count} omitted completion/CUDA attestation")
                payload = json.loads(timing.read_text())
                expected = self.manifest(assigned, f"extract_shard_{i}_ids.csv")
                def completed_child(command, **kwargs):
                    if command[1:2] == ["-c"]:
                        return subprocess.run(command, **kwargs)
                    # No second extraction: replay the completed child's metadata
                    # through core.extraction_process.extract's unchanged guards.
                    atomic_json(command[command.index("--timing-json") + 1], payload)
                    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
                results.append(extract_subprocess(
                    self.cfg["extractor_python"], REPO, expected,
                    self.cache_root / "video", self.cache_root / "pose",
                    self.inputs["det_model"], self.inputs["pose_model"],
                    self.cache_root / f"extraction_verified_{i}.json", budgets[i],
                    runner=completed_child))
            return results
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()

    def extract_many(self, ids, session):
        count = extraction_gpu_count(self.cfg)
        started = session.clock()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        lock = self.cache_root / "extraction.lock"
        try:
            with lock.open("x"):
                pass
        except FileExistsError:
            raise RuntimeError("extraction lock exists; refusing concurrent extraction in this cache") from None
        complete = False
        try:
            manifest = self.manifest(ids, "extract_ids.csv")
            for cid in ids:
                path = self.cache.path("pose", cid)
                if path.exists() and not self.cache.complete("pose", cid):
                    path.unlink()
            if count == 1:
                results = [extract_subprocess(self.cfg["extractor_python"], REPO, manifest,
                            self.cache_root / "video", self.cache_root / "pose",
                            self.inputs["det_model"], self.inputs["pose_model"],
                            self.cache_root / "extraction_timing.json", session.deadline - session.clock())]
            else:
                results = self._extract_shards(ids, manifest, session, count)
            for result in results:
                for row in result["clips"]:
                    self.cache.finish("pose", row["clip_id"])
                    if count == 1:
                        session.events.append({"kind": "extraction", "clip_id": row["clip_id"],
                                               "seconds": row["seconds"], "complete": True})
            if any(result.get("stopped") for result in results):
                raise SessionStop("extraction stopped at session reserve")
            if any(not self.cache.complete("pose", cid) for cid in ids):
                raise RuntimeError("extraction cache incomplete after subprocess success")
            complete = True
        finally:
            try:
                processes = [{"process": i, "n_clips": sum(
                    self.cache.complete("pose", cid) for cid in sorted(ids)[i::count])} for i in range(count)]
                session.events.append({"kind": "extraction_batch", "seconds": session.clock() - started,
                                       "extraction_gpus": count, "complete": complete, "processes": processes})
            finally:
                lock.unlink()

    def run(self, session):
        if self.cfg["mode"] == "train":
            from train.train_lora import main
            provenance = {"train_manifest_sha256": file_hash(self.run_cfg["train_manifest"])}
            if self.run_cfg.get("validation_manifest"):
                provenance["val_manifest_sha256"] = file_hash(self.run_cfg["validation_manifest"])
            path = REPO / "build_commit.json"
            provenance["build_commit"] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else "UNKNOWN"
            try:
                return main(self.run_cfg, session=session)
            finally:
                metrics = self.output / "metrics.json"
                if metrics.is_file():
                    record = json.loads(metrics.read_text(encoding="utf-8"))
                    record.update(provenance)
                    atomic_json(metrics, record)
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
        pass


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
    if sys.version_info[:2] != (3, 11):
        differences.append({"package": "python", "expected": "3.11", "installed": sys.version.split()[0]})
    print("environment differences:", json.dumps(differences, sort_keys=True))
    if differences and not dry_run:
        raise RuntimeError("environment differs from requirements-kaggle.txt; STOP (no installs performed)")
    if not dry_run:
        from core.training_imports import training_process
        with training_process():
            return _run_flow(cfg, versions, differences, dry_run, backend, clock)
    return _run_flow(cfg, versions, differences, dry_run, backend, clock)


def _run_flow(cfg, versions, differences, dry_run, backend, clock):
    if cfg["mode"] not in ("train", "eval"):
        raise ValueError("mode must be train or eval")
    # Dry-run uses a tiny mock policy, never an inferred Kaggle session limit.
    limit, reserve = (60, 10) if dry_run else (float(cfg["limit_seconds"]), float(cfg["reserve_seconds"]))
    session = Session(limit, reserve, clock)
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
        if cfg.get("prebuilt_pose_dir") and not dry_run:
            backend.import_prebuilt_poses(ids)
        if hasattr(backend, "extract_many"):
            pending = [cid for cid in ids if not backend.complete("pose", cid)]
            videos = [cid for cid in pending if not backend.complete("video", cid)]
            for cid in set(ids) - set(pending):
                session.event("cache_hit", session.clock(), clip_id=cid)
            if videos:
                session.check()
                started = session.clock()
                backend.fetch_many(videos)
                session.event("fetch", started, n_clips=len(videos), complete=True)
            if pending:
                session.check()
                backend.extract_many(pending, session)
        for cid in ([] if hasattr(backend, "extract_many") else ids):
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
        if cfg.get("reference_temp_dir"):
            reference_temp_dir(cfg, cache)  # finalize must cover all reference text
        predictions = None
        if cfg.get("predictions_dir") is not None:
            from eval.run_eval import validate_predictions_dir
            predictions = validate_predictions_dir(cfg)
        if cache.exists():
            shutil.rmtree(cache)
        if predictions is not None and predictions.exists():
            shutil.rmtree(predictions)
        print("validated temporary cache removed; saved adapter/JSON output retained")
        return None
    result = execute(cfg, dry_run=args.dry_run)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
