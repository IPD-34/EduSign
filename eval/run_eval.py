r"""Kaggle evaluation: all/one control, one dtype and seed, over a held-out manifest.

Usage:  python eval/run_eval.py CONFIG.yaml      (run with the Uni-Sign python env)
        python eval/run_eval.py score --help    (existing predictions, no model)

Config (YAML, every field required, no defaults):
    unisign_dir  path to the Uni-Sign checkout (the model is built with it as cwd)
    checkpoint   path to the .pth checkpoint (loaded with strict=True)
    pose_dir     folder of <clip_id>.pkl pose files ({'keypoints', 'scores'})
    manifest     CSV with a clip_id column (ids may end in .mp4; the stem is used)
    references   CSV with columns (clip_id, reference) or ('video filename',
                 'sentence text'), as eval_translation.py read_refs
    control      all | real | zeroed | shuffled
    dtype        bf16 | fp32
    seed         int (shuffle control and the model-build seed)
    max_frames   int in 1..256, applied with eval/subsample.py
    out_dir      folder for summary.json and summary.md (no predictions saved)

Optional: limit (sorted first N held-out IDs), label, small_group_n (default 10).
Path strings can use ${ENVIRONMENT_VARIABLES}. See docs/phase1_commands.md.

Per clip, in manifest order: load pose -> control (eval/controls.py) ->
subsample_pose (eval/subsample.py) -> translate.

Generation is fixed in code: num_beams=4, max_new_tokens=100, as in
Uni-Sign/run_batch_unisign.py line 59 (translate, lines 52-60). The prompt language
is English because the Uni_Sign args use --dataset OpenASL (models.py lines 104-107
choose 'Chinese' for any dataset name containing CSL). The model path (construction,
strict checkpoint load, model.eval(), cast) mirrors run_batch_unisign.py lines 72-85,
with the cast taken from the config instead of the hard-coded bfloat16, and the
inputs cast to the same dtype (the original translate() hard-codes bfloat16 on
line 58, which would not match an fp32 model).
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval import bootstrap, controls, metrics, reporting, subsample  # noqa: E402

REQUIRED = ["unisign_dir", "checkpoint", "pose_dir", "manifest", "references",
            "control", "dtype", "seed", "max_frames", "out_dir"]
CONTROLS = ("real", "zeroed", "shuffled")
DTYPES = ("bf16", "fp32")
NUM_BEAMS = 4          # run_batch_unisign.py:59
MAX_NEW_TOKENS = 100   # run_batch_unisign.py:59
N_RESAMPLES = 1000


# ---------------------------------------------------------------- config
def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")
    missing = [k for k in REQUIRED if k not in cfg or cfg[k] is None]
    if missing:
        raise ValueError(f"config is missing required fields: {missing}")
    if cfg["control"] not in (*CONTROLS, "all"):
        raise ValueError(f"control must be one of {CONTROLS}, got {cfg['control']!r}")
    if cfg["dtype"] not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {cfg['dtype']!r}")
    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ValueError("seed must be an int")
    subsample.validate_max_frames(cfg["max_frames"])
    for key, value in (('num_beams', 4), ('max_new_tokens', 100), ('batch_size', 1)):
        if cfg.get(key, value) != value:
            raise ValueError(f'{key} is fixed at {value}')
    return cfg


def load_config(path, overrides=None):
    import yaml  # PyYAML, listed in requirements.txt

    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg.update(overrides)
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            if isinstance(value, str):
                cfg[key] = os.path.expandvars(value)
                if "${" in cfg[key]:
                    raise ValueError(f"unresolved environment variable in {key}")
    return validate_config(cfg)


# ---------------------------------------------------------------- data
def clip_stem(clip_id):
    return os.path.splitext(os.path.basename(clip_id.strip()))[0]


def read_manifest(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        if "clip_id" not in (rd.fieldnames or []):
            raise ValueError(f"{path}: needs a clip_id column")
        return [clip_stem(r["clip_id"]) for r in rd]


def read_references(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        kid = "clip_id" if "clip_id" in cols else "video filename"
        kref = "reference" if "reference" in cols else "sentence text"
        if kid not in cols or kref not in cols:
            raise ValueError(f"{path}: need clip_id,reference or 'video filename','sentence text'")
        rows = list(rd)
        keyed = reporting.unique_rows(rows, kid)
        if any(r[kref] is None for r in rows):
            raise ValueError("missing reference value")
        return {key: r[kref].strip() for key, r in keyed.items()}


def make_pose_loader(pose_dir):
    import pickle

    def load(clip_id):
        with open(os.path.join(pose_dir, clip_id + ".pkl"), "rb") as fh:
            return pickle.load(fh)

    return load


# ---------------------------------------------------------------- core loop
def run_clips(clip_ids, load_pose, control, max_frames, seed, translate_fn, session=None, progress=None):
    """Return the hypotheses for clip_ids, in order.

    translate_fn(pose_dict) -> str. torch-free, so it can be tested with a fake.
    """
    if control not in CONTROLS:
        raise ValueError(f"unknown control {control!r}")
    subsample.validate_max_frames(max_frames)
    mapping = controls.shuffle_mapping(sorted(clip_ids), seed) if control == "shuffled" else None
    hyps = []
    for cid in clip_ids:
        if session is not None:
            session.check()
        cached = progress.get(control, cid) if progress is not None else None
        if cached is not None:
            hyps.append(cached['hypothesis'])
            continue
        if control == "real":
            pose = load_pose(cid)
        elif control == "zeroed":
            pose = controls.zeroed_pose(load_pose(cid))
        else:
            pose = load_pose(mapping[cid])
        observed = len(pose['scores'])
        source_frames = int(pose['n_frames']) if pose.get('n_frames') is not None else None
        pose = subsample.subsample_pose(pose, max_frames)
        hypothesis = translate_fn(pose)
        if progress is not None:
            progress.put(control, cid, hypothesis, source_frames, observed)
        hyps.append(hypothesis)
    return hyps


# ---------------------------------------------------------------- outputs
def git_info():
    from core.provenance import git_hash
    return {"git_hash": git_hash(REPO), "git_dirty": None}


def compute_metrics(hyps, refs, cfg, device, versions):
    out = {"n_clips": len(hyps), "control": cfg["control"], "dtype": cfg["dtype"],
           "seed": cfg["seed"], "max_frames": cfg["max_frames"],
           "num_beams": NUM_BEAMS, "max_new_tokens": MAX_NEW_TOKENS,
           "n_resamples": N_RESAMPLES}
    for name, fn in (("bleu", metrics.corpus_bleu), ("chrf", metrics.chrf), ("rouge_l", metrics.rouge_l)):
        out[name] = bootstrap.bootstrap_ci(hyps, refs, fn, N_RESAMPLES, seed=cfg["seed"])
    out.update(git_info())
    out["config"] = dict(cfg)
    out["metric_settings"] = dict(metrics.SETTINGS)
    out["device"] = device
    out.update(versions)
    return out


def _tag(cfg):
    return f"{cfg['control']}_{cfg['dtype']}_seed{cfg['seed']}"


def write_predictions(out_dir, clip_ids, hyps, cfg):
    from eval.local_progress import outside_repo
    outside_repo(out_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred = out / f"pred_{_tag(cfg)}.csv"
    with open(pred, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "condition", "hypothesis"])
        w.writeheader()
        for cid, h in zip(clip_ids, hyps):
            w.writerow({"id": cid, "condition": cfg["control"], "hypothesis": h})
    return pred


def validate_predictions_dir(cfg):
    """Optional session-only export; never saved output or an input mount."""
    if cfg.get("predictions_dir") is None:
        return None
    from core.session import within
    path, work = Path(cfg["predictions_dir"]).resolve(), Path(cfg["working_root"]).resolve()
    if cfg.get('local_run'):
        from eval.local_progress import outside_repo
        return outside_repo(path)
    if path == work or not within(path, work):
        raise ValueError("predictions_dir must be strictly under working_root")
    roots = [cfg.get("output_root", cfg.get("out_dir")), cfg["kaggle_input_root"],
             *cfg.get("kaggle_inputs", {}).values()]
    if any(root is None or within(path, root) or within(root, path) for root in roots):
        raise ValueError("predictions_dir must be outside saved output and every Kaggle input")
    return path


def write_session_predictions(ids, hyps, cfg, control):
    directory = validate_predictions_dir(cfg)
    if directory is None:
        return None
    label = cfg.get("label", "zero-shot")
    if not label or Path(label).name != label or '/' in label or '\\' in label:
        raise ValueError("prediction label must be a single filename component")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}_{control}.csv"
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['id', 'condition', 'hypothesis'])
        writer.writeheader()
        writer.writerows({'id': cid, 'condition': control, 'hypothesis': text} for cid, text in zip(ids, hyps))
    return path


def write_metrics(out_dir, cfg, result):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mj = out / f"metrics_{_tag(cfg)}.json"
    with open(mj, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return mj


def write_outputs(out_dir, clip_ids, hyps, cfg, result):
    return write_predictions(out_dir, clip_ids, hyps, cfg), write_metrics(out_dir, cfg, result)


# ---------------------------------------------------------------- model (torch)
def build_translate(cfg):
    """Build the Uni-Sign model and return (translate_fn, device, versions)."""
    subsample.validate_max_frames(cfg["max_frames"])
    import argparse
    import importlib.metadata as md

    unisign_dir = os.path.abspath(cfg["unisign_dir"])
    checkpoint = os.path.abspath(cfg["checkpoint"])
    os.chdir(unisign_dir)  # config.py uses ./pretrained_weight/mt5-base
    sys.path.insert(0, unisign_dir)
    import torch
    from torch.utils.data import DataLoader
    import run_batch_unisign as rb  # also installs the deepspeed/decord stubs

    dtype = torch.bfloat16 if cfg["dtype"] == "bf16" else torch.float32
    parser = argparse.ArgumentParser(parents=[rb.utils.get_args_parser()])
    args = parser.parse_args(["--finetune", checkpoint, "--dataset", "OpenASL",
                              "--seed", str(cfg["seed"]), "--max_length", str(cfg["max_frames"])])
    # Upstream's training parser only accepts fp16/bf16; this inference adapter
    # controls precision itself and never invokes upstream training initialization.
    args.dtype = cfg["dtype"]
    rb.utils.set_seed(args.seed)
    ds = rb.S2T_Dataset_online(args=args)
    ds.rgb_data = None
    model = rb.Uni_Sign(args=args).cuda()
    model.train()
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    sd = torch.load(args.finetune, map_location="cpu")["model"]
    ret = model.load_state_dict(sd, strict=True)
    if ret.missing_keys or ret.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: {ret.missing_keys} {ret.unexpected_keys}")
    model.eval()
    model.to(dtype)
    if cfg.get("adapter_path"):
        from core.adapters import load_adapter_state
        load_adapter_state(model, torch.load(cfg["adapter_path"], map_location="cpu", weights_only=False))
        model.requires_grad_(False)
        model.eval()

    @torch.no_grad()
    def translate(pose):
        # Guard direct callers too; the external loader never sees a long pose.
        ds.pose_data = subsample.subsample_pose(pose, cfg["max_frames"])
        dl = DataLoader(ds, batch_size=1, collate_fn=ds.collate_fn)
        for src_input, tgt_input in dl:
            for k in src_input.keys():
                if isinstance(src_input[k], torch.Tensor):
                    src_input[k] = src_input[k].to(dtype).cuda()
            out = model.generate(model(src_input, tgt_input),
                                 max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS)
            return model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)[0]

    import transformers
    versions = {"torch_version": torch.__version__, "transformers_version": transformers.__version__,
                "sacrebleu_version": md.version("sacrebleu")}
    return translate, str(next(model.parameters()).device), versions


# ---------------------------------------------------------------- resources
def cuda_available():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def start_tracking(track_gpu):
    """Start the wall clock and, if track_gpu, reset the CUDA peak-memory counter."""
    if track_gpu:
        import torch

        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def resource_fields(t_start, track_gpu):
    """wall_time_s since t_start and peak_gpu_mem_mb (torch.cuda.max_memory_allocated).

    peak_gpu_mem_mb is None when track_gpu is False (no CUDA, or a fake translate
    function was used).
    """
    peak = None
    if track_gpu:
        import torch

        peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return {"wall_time_s": time.perf_counter() - t_start, "peak_gpu_mem_mb": peak}


# ---------------------------------------------------------------- run
def evaluate_run(clip_ids, refs, cfg, load_pose, translate_fn, device, versions,
                 track_gpu=False, t_start=None):
    """Loop, write predictions, compute metrics, add resource fields, write metrics.

    Predictions are written before the metrics so a metrics failure cannot lose a
    finished run. Returns (result, pred_path, metrics_path). t_start comes from
    start_tracking(); if None, the clock and the GPU peak counter start here.
    """
    if t_start is None:
        t_start = start_tracking(track_gpu)
    hyps = run_clips(clip_ids, load_pose, cfg["control"], cfg["max_frames"], cfg["seed"], translate_fn)
    pred = write_predictions(cfg["out_dir"], clip_ids, hyps, cfg)
    result = compute_metrics(hyps, refs, cfg, device, versions)
    result.update(resource_fields(t_start, track_gpu))
    mj = write_metrics(cfg["out_dir"], cfg, result)
    return result, pred, mj


# ---------------------------------------------------------------- main
def main(config_path, session=None, json_only=False):
    cfg = validate_config(dict(config_path)) if isinstance(config_path, dict) else load_config(config_path)
    validate_predictions_dir(cfg)
    if cfg.get('resume') and not cfg.get('progress_path'):
        raise ValueError('--resume requires a configured external progress_path')
    # resolve inputs before the model build changes the working directory
    if not cfg.get("train_manifest"):
        raise ValueError("train_manifest is required for the clip/article leakage guard")
    for k in ("unisign_dir", "checkpoint", "pose_dir", "manifest", "references", "out_dir", "train_manifest"):
        cfg[k] = os.path.abspath(cfg[k])
    if cfg.get("adapter_path"):
        cfg["adapter_path"] = os.path.abspath(cfg["adapter_path"])
    for key in ('exclude_clips', 'manifest_hashes', 'manifest_metadata', 'progress_path', 'predictions_dir', 'one_shot_lock', 'decision_log'):
        if cfg.get(key):
            cfg[key] = os.path.abspath(cfg[key])
    from eval.frozen import verify_eval
    verify_eval(cfg)  # before pose/model loading, including strict and edge runs
    if cfg.get('local_run'):
        from eval.local_progress import outside_repo
        outside_repo(cfg['pose_dir'])
        outside_repo(cfg['references'])
    inventory = None
    if cfg.get('manifest_metadata') or cfg.get('group') == 'strict':
        from eval.week6_preflight import preflight
        inventory = preflight(cfg)  # before model construction AND one-shot lock
    if cfg.get('dry_run'):
        from eval.week6_preflight import dry_run
        result = dry_run(cfg, inventory)
        print(json.dumps(result))
        return result
    track_gpu = cuda_available()
    t_start = start_tracking(track_gpu)  # clock and peak counter start before the model build
    read_options = {'group': cfg['group']} if cfg.get('group') else {}
    if cfg.get('manifest_metadata'):
        read_options['metadata_path'] = cfg['manifest_metadata']
    rows = reporting.read_manifest(cfg["manifest"], cfg.get("limit"), cfg["train_manifest"], **read_options)
    if cfg.get('group') in ('strict', 'edge'):
        expected_size = 561 if cfg['group'] == 'strict' else 195
        if len(rows) != expected_size or cfg['seed'] != 42:
            raise ValueError('frozen group clip count or seed differs from the strict/edge protocol')
    if any(row.get('split') == 'strict' or row.get('group') in ('strict', 'edge') for row in rows):
        verify_eval(dict(cfg, group=cfg.get('group') or 'strict'))
    clip_ids = [row["clip_id"] for row in rows]
    refs_all = inventory['references'] if inventory else read_references(cfg["references"])
    missing = [c for c in clip_ids if c not in refs_all]
    if missing:
        raise ValueError(f"{len(missing)} manifest clips have no reference, e.g. {missing[:3]}")
    strict_run = cfg.get('group') == 'strict' or any(row['split'] == 'strict' for row in rows)
    if strict_run:
        import hashlib
        from eval.frozen import file_hash
        from eval.local_progress import claim_lock
        if not cfg.get('one_shot_lock'):
            raise ValueError('strict evaluation requires an external one_shot_lock')
        signature = {k: v for k, v in cfg.items() if k not in ('resume', 'force', 'force_reason', 'dry_run')}
        signature['input_hashes'] = {k: file_hash(cfg[k]) for k in ('manifest', 'references', 'checkpoint')}
        config_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        adapter_hash = inventory['artifacts']['adapter_sha256'] if inventory else file_hash(cfg['adapter_path']) if cfg.get('adapter_path') else None
        checks = ({key: inventory[key] for key in ('hash_entries', 'pose_count', 'reference_count')}
                  if inventory else None)
        if checks is not None:
            checks.update(base_checkpoint_exists=True, adapter_applied=bool(cfg.get('adapter_path')))
        lock_options = {'adapter_size': inventory['artifacts']['adapter_size'], 'preflight': checks} if inventory else {}
        claim_lock(cfg['one_shot_lock'], config_hash, adapter_hash, resume=cfg.get('resume', False),
                   force=cfg.get('force', False), reason=cfg.get('force_reason'), decision_log=cfg.get('decision_log'), **lock_options)
    load_pose = make_pose_loader(cfg["pose_dir"])
    if session is not None:
        session.check()
    translate, device, versions = build_translate(cfg)
    setup_peak = resource_fields(t_start, track_gpu)["peak_gpu_mem_mb"]
    if session is None:
        result = evaluate_manifest(rows, refs_all, cfg, load_pose, translate, device, versions, track_gpu)
    else:
        result = evaluate_manifest(rows, refs_all, cfg, load_pose, translate, device, versions, track_gpu, session)
    result["total_resources"] = resource_fields(t_start, track_gpu)
    if track_gpu:
        result["total_resources"]["peak_gpu_mem_mb"] = max(
            [setup_peak] + [s["resources"]["peak_gpu_mem_mb"] for s in result["systems"].values()])
    output = Path(cfg["out_dir"]) / "summary.json"
    if json_only:
        from core.session import atomic_json
        atomic_json(output, result)
    else:
        reporting.write_report(result, output)
    print("metrics and breakdowns:", output)
    if not json_only:
        print("markdown:", output.with_suffix(".md"))
    if strict_run:
        from eval.local_progress import finish_lock
        finish_lock(cfg['one_shot_lock'])
    return result


def evaluate_manifest(rows, refs, cfg, load_pose, translate_fn, device, versions, track_gpu=False, session=None):
    """One manifest, all controls, paired CIs, breakdowns, optional session exports.

    The model is built once outside this function. Per-control resources cover
    translation only; total_resources in main additionally covers build/reporting.
    Injectable pose/translation functions let CPU tests use arrays and mocks only.
    """
    validate_predictions_dir(cfg)
    ids = [r["clip_id"] for r in rows]
    selected = CONTROLS if cfg["control"] == "all" else (cfg["control"],)
    systems, resources = {}, {}
    progress = None
    if cfg.get('progress_path'):
        import hashlib
        from eval.frozen import file_hash
        from eval.local_progress import Progress
        identity_cfg = {k: v for k, v in cfg.items() if k not in ('resume', 'progress_path', 'force', 'force_reason', 'dry_run')}
        inputs = {key: file_hash(cfg[key]) for key in ('manifest', 'references', 'checkpoint', 'adapter_path') if cfg.get(key)}
        inputs['poses'] = {cid: file_hash(Path(cfg['pose_dir']) / (cid + '.pkl')) for cid in ids}
        identity = hashlib.sha256(json.dumps({'config': identity_cfg, 'inputs': inputs}, sort_keys=True).encode()).hexdigest()
        progress = Progress(cfg['progress_path'], identity, cfg.get('resume', False), cfg.get('force', False))
    for control in selected:
        t0 = start_tracking(track_gpu)
        options = {'progress': progress} if progress is not None else {}
        hyps = run_clips(ids, load_pose, control, cfg["max_frames"], cfg["seed"], translate_fn, session, **options)
        resources[control] = resource_fields(t0, track_gpu)
        systems[control] = dict(zip(ids, hyps))
    if session is not None:
        session.check()
    from eval.views import summarize
    result = summarize(rows, refs, systems, cfg["seed"], exclude_clips=cfg.get('exclude_clips'),
                                 label=cfg.get("label", "zero-shot"),
                                 small_group_n=cfg.get("small_group_n", 10),
                                 provenance={"config": dict(cfg), "device": device, **versions, **git_info(),
                                             "num_beams": NUM_BEAMS, "max_new_tokens": MAX_NEW_TOKENS})
    for control in selected:
        result["systems"][control]["resources"] = resources[control]
        write_session_predictions(ids, [systems[control][cid] for cid in ids], cfg, control)
    return result


def cli(argv=None):
    """CONFIG.yaml runs on Kaggle only; 'score' reads existing predictions only."""
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] != "score":
        parser = argparse.ArgumentParser(description='Evaluate one YAML with optional local path overrides')
        parser.add_argument('config', nargs='?')
        parser.add_argument('--config', dest='config_flag')
        for name in ('manifest', 'pose_dir', 'references', 'exclude_clips'):
            aliases = list(dict.fromkeys(('--' + name, '--' + name.replace('_', '-'))))
            parser.add_argument(*aliases, dest=name)
        parser.add_argument('--group', choices=['strict', 'edge'])
        parser.add_argument('--resume', action='store_true', default=None)
        parser.add_argument('--dry-run', dest='dry_run', action='store_true', default=None)
        parser.add_argument('--force', action='store_true', default=None)
        parser.add_argument('--reason', dest='force_reason')
        args = parser.parse_args(argv)
        path = args.config_flag or args.config
        if not path:
            parser.error('a config is required for the base/checkpoint and fixed run settings')
        overrides = {k: v for k, v in vars(args).items() if k not in ('config', 'config_flag') and v is not None}
        return main(load_config(path, overrides))
    parser = argparse.ArgumentParser(description="Score one/two existing prediction sets; no inference")
    parser.add_argument("command", choices=["score"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument('--exclude_clips', '--exclude-clips')
    parser.add_argument('--group', choices=['strict', 'edge'])
    parser.add_argument('--manifest-hashes')
    parser.add_argument("--predictions-a", required=True)
    parser.add_argument("--predictions-b")
    parser.add_argument("--condition-a")
    parser.add_argument("--condition-b")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    from eval.frozen import verify_eval
    verify_eval(vars(args))
    read_options = {'group': args.group} if args.group else {}
    rows = reporting.read_manifest(args.manifest, args.limit, args.train_manifest, **read_options)
    if any(row.get('split') == 'strict' or row.get('group') in ('strict', 'edge') for row in rows):
        verify_eval(dict(vars(args), group=args.group or 'strict'))
    systems = {"A": reporting.read_predictions(args.predictions_a, args.condition_a)}
    if args.predictions_b:
        systems["B"] = reporting.read_predictions(args.predictions_b, args.condition_b)
    from eval.views import summarize
    result = summarize(rows, read_references(args.references), systems, args.seed, exclude_clips=args.exclude_clips,
                                 label=args.label, provenance={"manifest": args.manifest,
                                                               "prediction_a": args.predictions_a,
                                                               "prediction_b": args.predictions_b, **git_info()})
    reporting.write_report(result, args.out)
    return result


if __name__ == "__main__":
    cli()
