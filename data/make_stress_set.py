"""Build a degraded-video stress set from clips of an eval manifest, plus manifests/stress_eval.csv. Contains no text.

For n clips picked from --manifest (clip_ids sorted, then random.Random(seed).sample), one degraded mp4 is written per
degradation to --out as <clip_id>__<degradation>.mp4 (source clips are read from --clips/<clip_id>.mp4). Existing
outputs are skipped. Nothing is random except the clip choice. All thresholds below are untuned heuristics.

    fps15    keep frames so the output is about 15 fps (frame k of the output is source frame round(k * fps / 15));
             a source at or below 15 fps is copied unchanged
    res360   resize to height 360, same aspect ratio (INTER_AREA when shrinking, INTER_LINEAR otherwise)
    dark     multiply brightness by 0.4
    blur     Gaussian blur, 9x9 kernel
    crop     keep the centred 75% crop of width and height, and keep that smaller size (no resize back)

stress_eval.csv columns: clip_id, source_clip_id, degradation, article_id, signer_id, split, where clip_id is
<source>__<degradation> (so data/extract_rtmw.py can use the file unchanged) and the last three come from the source
manifest. Rows are sorted by source clip_id, then in the degradation order above. Prints counts only.

    python data/make_stress_set.py --clips <folder of <clip_id>.mp4> --out <folder>
    python data/make_stress_set.py --manifest-only [--manifest-out <csv>]      # manifest only; no video is read or written
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# --- degradation parameters: untuned heuristic -------------------------------------------------------------------
TARGET_FPS = 15          # untuned heuristic
RES_HEIGHT = 360         # untuned heuristic
DARK_FACTOR = 0.4        # untuned heuristic
BLUR_KERNEL = 9          # untuned heuristic
CROP_FRACTION = 0.75     # untuned heuristic
DEGRADATIONS = ("fps15", "res360", "dark", "blur", "crop")
FIELDS = ["clip_id", "source_clip_id", "degradation", "article_id", "signer_id", "split"]
SEED = 42


def _read_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        sys.exit(f"{path} has no decodable frames")
    return frames, float(fps)


def apply_degradation(frames, fps, name):
    """Return (frames, fps) after the named degradation."""
    if name == "fps15":
        if fps <= TARGET_FPS:
            return list(frames), fps
        step = fps / TARGET_FPS
        idx, k = [], 0
        while round(k * step) < len(frames):
            idx.append(int(round(k * step)))
            k += 1
        return [frames[i] for i in idx], float(TARGET_FPS)
    if name == "res360":
        out = []
        for fr in frames:
            h, w = fr.shape[:2]
            new_w = max(1, int(round(w * RES_HEIGHT / h)))
            interp = cv2.INTER_AREA if h > RES_HEIGHT else cv2.INTER_LINEAR
            out.append(cv2.resize(fr, (new_w, RES_HEIGHT), interpolation=interp))
        return out, fps
    if name == "dark":
        return [np.clip(fr.astype(np.float32) * DARK_FACTOR, 0, 255).astype(np.uint8) for fr in frames], fps
    if name == "blur":
        return [cv2.GaussianBlur(fr, (BLUR_KERNEL, BLUR_KERNEL), 0) for fr in frames], fps
    if name == "crop":
        h, w = frames[0].shape[:2]
        ch, cw = max(1, int(h * CROP_FRACTION)), max(1, int(w * CROP_FRACTION))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        return [fr[y0:y0 + ch, x0:x0 + cw].copy() for fr in frames], fps
    raise ValueError(f"unknown degradation {name!r}")


def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        sys.exit(f"cannot write {tmp}")
    for fr in frames:
        vw.write(fr)
    vw.release()
    tmp.replace(path)


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {"clip_id", "article_id", "signer_id", "split"}
    if not rows or not need <= set(rows[0]):
        sys.exit(f"{path}: empty or missing columns {sorted(need)}")
    return rows


def pick_rows(rows, n, seed=SEED):
    rows = sorted(rows, key=lambda r: r["clip_id"])
    return sorted(random.Random(seed).sample(rows, min(n, len(rows))), key=lambda r: r["clip_id"])


def stress_rows(picked):
    return [(f"{r['clip_id']}__{d}", r["clip_id"], d, r["article_id"], r["signer_id"], r["split"])
            for r in picked for d in DEGRADATIONS]


def build(picked, clips_dir, out_dir):
    """Write missing degraded clips; returns (written, skipped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for r in picked:
        src = clips_dir / f"{r['clip_id']}.mp4"
        todo = [d for d in DEGRADATIONS if not (out_dir / f"{r['clip_id']}__{d}.mp4").exists()]
        skipped += len(DEGRADATIONS) - len(todo)
        if not todo:
            continue
        if not src.exists():
            sys.exit(f"source clip {r['clip_id']}.mp4 not found in {clips_dir}")
        frames, fps = _read_frames(src)
        for d in todo:
            fr, f = apply_degradation(frames, fps, d)
            write_video(out_dir / f"{r['clip_id']}__{d}.mp4", fr, f)
            written += 1
    return written, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests" / "eval300.csv")
    ap.add_argument("--clips", type=Path, help="folder of <clip_id>.mp4 (required unless --manifest-only)")
    ap.add_argument("--out", type=Path, help="folder for the degraded mp4 files, keep it outside git (required unless --manifest-only)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--manifest-out", type=Path, default=ROOT / "manifests" / "stress_eval.csv")
    ap.add_argument("--manifest-only", action="store_true",
                    help="write only the stress manifest (--manifest-out): no video is read or written, so --clips and --out are not needed")
    args = ap.parse_args(argv)
    if not args.manifest_only and (args.clips is None or args.out is None):
        ap.error("--clips and --out are required unless --manifest-only is given")

    picked = pick_rows(read_manifest(args.manifest), args.n, args.seed)
    written, skipped = (0, 0) if args.manifest_only else build(picked, args.clips, args.out)
    rows = stress_rows(picked)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.manifest_out.with_name(args.manifest_out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(args.manifest_out)
    print(f"source clips={len(picked)} degradations={len(DEGRADATIONS)} manifest rows={len(rows)}")
    print("manifest only: no video was read or written" if args.manifest_only
          else f"videos written={written} skipped (already existed)={skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
