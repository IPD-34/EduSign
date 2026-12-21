"""Export a TRAINED ST-GCN checkpoint (best.pt / last.pt of train_stgcn.py) to ONNX and check it against PyTorch. A candidate, not recogniser v1.

    python demo/export_onnx_candidate.py --ckpt weights\\train\\baseline_seed0\\best.pt --out weights\\stgcn_v2_baseline.onnx

The graph, input and output names, dynamic batch, opset request and checks are those of export_onnx.py (imported: REQUESTED_OPSET, shape_of, sha);
the torch.onnx.export arguments are the same. Differences: the weights come from --ckpt (format checked by eval_checkpoint.load_model: a plain state
dict of this network) and the output goes to --out. It NEVER touches weights/stgcn_v1.onnx, demo/RECOGNISER_V1.md or demo/results_onnx_parity.txt,
and it REFUSES to overwrite an existing --out or parity file.
Parity: float32 PyTorch logits of the same checkpoint vs ONNX Runtime logits, on --parity-clips test-signer clips spread evenly over the test index
(one pass, no mirror, dataset_local.preprocess cast to float32): maximum absolute logit difference and top-1 agreement (counts only; no clip, gloss
or participant name). PASS needs a maximum difference <= 1e-3 (the tolerance of onnx_parity.py) and agreement on every clip. The parity text goes to
--parity-out (default data/eval_checkpoint/<out stem>_parity.txt). Needs the onnx and onnxruntime packages (imported only after the arguments and
the refusals are checked).
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))

import numpy as np
import torch

import eval_checkpoint as ec

TOLERANCE = 1e-3                                        # as onnx_parity.py
V1_FILES = {"stgcn_v1.onnx", "RECOGNISER_V1.md", "results_onnx_parity.txt"}


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the .onnx file to write; must not exist")
    parser.add_argument("--parity-out", type=Path, help="default: data/eval_checkpoint/<out stem>_parity.txt; must not exist and be under data/")
    parser.add_argument("--parity-clips", type=int, default=20)
    return parser.parse_args(argv)


def refuse(args):
    """The checks that need neither onnx nor the checkpoint's contents."""
    out = args.out.resolve()
    if out.name in V1_FILES or out == (ec.WEIGHTS.parent / "stgcn_v1.onnx").resolve():
        sys.exit(f"STOP: {out.name} is a v1 file; this script never writes it")
    if out.suffix != ".onnx":
        sys.exit("STOP: --out must end in .onnx")
    if out.exists():
        sys.exit(f"STOP: {out.name} already exists; not overwriting it")
    parity = (args.parity_out or ec.DATA / "eval_checkpoint" / f"{out.stem}_parity.txt").resolve()
    if parity.name in V1_FILES:
        sys.exit("STOP: the parity file may not be a v1 record")
    if not parity.is_relative_to(ec.DATA.resolve()):
        sys.exit("STOP: --parity-out must be under data\\ (git-ignored)")
    if parity.exists():
        sys.exit(f"STOP: {parity.name} already exists; not overwriting it")
    if args.parity_clips < 1:
        sys.exit("STOP: --parity-clips must be at least 1")
    if not out.parent.is_dir():
        sys.exit(f"STOP: the folder of --out does not exist: {out.parent}")
    return out, parity


def main(argv=None):
    args = parse(argv)
    out, parity = refuse(args)
    model, kind = ec.load_model(args.ckpt, torch.float32, torch.device("cpu"))        # STOPs on an unknown format
    try:
        import onnx
        import onnxruntime as ort
        from export_onnx import REQUESTED_OPSET, shape_of, sha
    except ModuleNotFoundError as error:
        sys.exit(f"STOP: {error.name} is not installed in this Python; export needs onnx and onnxruntime")
    torch.set_default_dtype(torch.float32)
    model = model.float().eval()
    assert not any(m.training for m in model.modules())
    temporary = out.with_suffix(".onnx.tmp")
    torch.onnx.export(model, (torch.zeros(2, 2, 128, 27),), str(temporary), input_names=["pose"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},), opset_version=REQUESTED_OPSET, dynamo=True,
                      external_data=False, verbose=False)
    graph = onnx.load(str(temporary))
    onnx.checker.check_model(graph, full_check=True)
    opset = {o.domain: o.version for o in graph.opset_import}
    constants = list(graph.graph.initializer) + [a.t for n in graph.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"]
    doubles = [t.name for t in constants if t.data_type == onnx.TensorProto.DOUBLE]
    assert not doubles, doubles
    assert shape_of(graph.graph.input[0])[1:] == [2, 128, 27] and isinstance(shape_of(graph.graph.input[0])[0], str)

    rows, poses = ec.read_index("test")
    step = max(1, len(rows) // args.parity_clips)
    chosen = rows[::step][:args.parity_clips]
    x = torch.stack([ec.preprocess(np.load(poses / f"{r['clip_id']}.npy")) for r in chosen]).float()
    with torch.no_grad():
        reference = model(x).numpy()
    session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"pose": x.numpy()})[0]
    worst = float(np.abs(onnx_logits - reference).max())
    agree = int((onnx_logits.argmax(1) == reference.argmax(1)).sum())
    passed = worst <= TOLERANCE and agree == len(chosen)
    text = "\n".join([
        "ONNX CANDIDATE PARITY (aggregate numbers only)",
        f"checkpoint: {Path(args.ckpt).name}, SHA256 {ec.sha(args.ckpt)}; format: {kind}",
        f"onnx: {out.name}, opset {opset['']} (requested {REQUESTED_OPSET}), float64 tensors in the graph: none",
        f"clips: {len(chosen)} test-signer clips spread evenly over the {len(rows)} of the index; PyTorch float32, one pass, no mirror, vs ONNX Runtime CPU",
        f"max abs logit difference {worst:.3e} (tolerance {TOLERANCE:g}); top-1 agreement {agree}/{len(chosen)}",
        "PASS" if passed else "FAIL"])
    print(text)
    if not passed:
        sys.exit(f"STOP: parity failed; the checked graph stays as {temporary.name} and nothing else was written")
    temporary.replace(out)
    parity.parent.mkdir(parents=True, exist_ok=True)
    with open(parity, "x", encoding="utf-8") as f:
        f.write(text + f"\nonnx SHA256 {sha(out)}\n")
    print(f"wrote {out} ({out.stat().st_size} bytes), SHA256 {sha(out)}\nwrote {parity.name}")


if __name__ == "__main__":
    main()
