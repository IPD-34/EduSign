"""Read-only frozen inventory checks. No model/checkpoint loads or lock writes."""
from pathlib import Path
import numpy as np

from eval import reporting, subsample
from eval.frozen import verify_eval, file_hash
from eval.local_progress import outside_repo


def pose_ids(directory):
    return {path.stem for path in outside_repo(directory).glob('*.pkl') if path.is_file()}


def verify_model_artifacts(cfg):
    """Existence and byte provenance only: never deserialize model weights."""
    checkpoint = outside_repo(cfg['checkpoint'])
    if not checkpoint.is_file():
        raise FileNotFoundError('configured base checkpoint is missing')
    adapter = outside_repo(cfg.get('audit_adapter_path') or cfg['adapter_path'])
    if cfg.get('adapter_path') and outside_repo(cfg['adapter_path']) != adapter:
        raise ValueError('evaluation adapter differs from audited 1k adapter')
    expected_size, expected_hash = cfg.get('adapter_expected_size'), cfg.get('adapter_expected_sha256')
    if not isinstance(expected_size, int) or not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError('configure expected 1k adapter size and SHA256')
    if not adapter.is_file() or adapter.stat().st_size != expected_size:
        raise ValueError('1k adapter file missing or size mismatch')
    digest = file_hash(adapter)
    if digest != expected_hash.lower():
        raise ValueError('1k adapter SHA256 mismatch')
    return {'base_checkpoint_exists': True, 'adapter_size': adapter.stat().st_size, 'adapter_sha256': digest}


def preflight(cfg):
    hashes = verify_eval(cfg)  # ALL checksums before counts, references, or locks
    if not hashes:
        raise ValueError('week6 preflight requires SHA256SUMS')
    if not cfg.get('manifest_metadata'):
        raise ValueError('week6 preflight requires frozen manifest_metadata')
    selected = {}
    for group, n in (('strict', 561), ('edge', 195)):
        selected[group] = reporting.read_manifest(cfg['manifest'], train_manifest=cfg['train_manifest'],
                                                  group=group, metadata_path=cfg['manifest_metadata'])
        if len(selected[group]) != n:
            raise ValueError(f'week6 {group} count must be {n}')
    if {r['signer_id'] for r in selected['strict']} != {'P1', 'P27', 'P31'}:
        raise ValueError('week6 strict signers must be P1/P27/P31')
    rows = selected['strict'] + selected['edge']
    ids = {row['clip_id'] for row in rows}
    if len(ids) != 756:
        raise ValueError('week6 inventory must contain exactly 756 unique clips')
    poses = pose_ids(cfg['pose_dir'])
    if len(poses) != 756 or poses != ids:
        raise ValueError('pose inventory must contain exactly 756 .pkl files matching week6 IDs')
    from eval.run_eval import read_references
    refs = read_references(outside_repo(cfg['references']))
    if len(refs) != 756 or set(refs) != ids:
        raise ValueError('reference inventory must contain exactly 756 unique rows matching week6 IDs')
    if any(not value for value in refs.values()):
        raise ValueError('reference inventory contains empty references')
    artifacts = verify_model_artifacts(cfg)
    return {'hash_entries': len(hashes), 'pose_count': len(poses), 'reference_count': len(refs),
            'rows': selected, 'references': refs, 'artifacts': artifacts}


def dry_run(cfg, inventory=None, load_pose=None):
    """Validate exactly 3 local pose inputs in memory; no inference or file writes."""
    inventory = inventory or preflight(cfg)
    from eval.run_eval import make_pose_loader
    load_pose = load_pose or make_pose_loader(outside_repo(cfg['pose_dir']))
    group = cfg.get('group', 'strict')
    chosen = sorted(inventory['rows'][group], key=lambda r: r['clip_id'])[:3]
    for row in chosen:
        pose = load_pose(row['clip_id'])
        capped = subsample.subsample_pose(pose, 256)
        points, scores = np.asarray(capped['keypoints']), np.asarray(capped['scores'])
        if not len(scores) or points.shape != (len(scores), 1, 133, 2) or scores.shape != (len(scores), 1, 133):
            raise ValueError('expected nonempty RTMW 133-point pose arrays')
        if not np.isfinite(points).all() or not np.isfinite(scores).all():
            raise ValueError('pose has non-finite values')
        # RTMW scores are not calibrated probabilities (verified values >1).
        # Require finite scores, not an invented [0,1] range; never alter poses.
    return {'dry_run': True, 'hash_entries': inventory['hash_entries'], 'pose_count': inventory['pose_count'],
            'reference_count': inventory['reference_count'], 'clips_checked': len(chosen),
            'model_run': False, 'one_shot_lock_written': False, 'files_written': False,
            'artifacts': inventory['artifacts']}
