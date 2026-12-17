"""Export the frozen ST-GCN (recogniser v1) to ONNX: weights/stgcn_v1.onnx (holds the released weights, never committed).
    python demo/export_onnx.py
The graph is the model only: input "pose" (batch, 2, 128, 27) float32, output "logits" (batch, classes) float32.
Preprocessing (dataset_local.preprocess) and mirroring (mirror_tta.mirror) stay outside it.
The weights must have the SHA256 recorded in demo/RECOGNISER_V1.md.
Exporter: torch.export based (dynamo=True), opset 17 requested; the printed line says which opset the file really has.
(The older TorchScript exporter fails on the pooling size in st_gcn.py:223.) The model code is not changed.
"""
import hashlib
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import onnx
import torch
from model_local import WEIGHTS, build_model

ONNX_FILE = WEIGHTS.parent / "stgcn_v1.onnx"
REQUESTED_OPSET = 17


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_weights_sha():
    text = (DEMO / "RECOGNISER_V1.md").read_text(encoding="utf-8")
    return re.search(r"`weights/ASL_citizen_stgcn_weights\.pt` \| \d+ \| `([0-9a-f]{64})`", text).group(1)


def shape_of(value):
    return [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]


def main():
    if sha(WEIGHTS) != frozen_weights_sha():
        sys.exit("STOP: the weights differ from the SHA256 in demo/RECOGNISER_V1.md")
    print("PASS  weights SHA256 equals RECOGNISER_V1.md:", sha(WEIGHTS))
    if ONNX_FILE.exists():
        sys.exit(f"STOP: {ONNX_FILE} already exists; not overwriting it")
    model = build_model()                       # released weights, eval()
    torch.set_default_dtype(torch.float32)
    model = model.float().eval()
    assert not any(m.training for m in model.modules())
    temporary = ONNX_FILE.with_suffix(".onnx.tmp")
    torch.onnx.export(model, (torch.zeros(2, 2, 128, 27),), str(temporary), input_names=["pose"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch")},), opset_version=REQUESTED_OPSET, dynamo=True,
                      external_data=False, verbose=False)   # its progress marks crash a cp1252 console
    graph = onnx.load(str(temporary))
    onnx.checker.check_model(graph, full_check=True)
    opset = {o.domain: o.version for o in graph.opset_import}
    constants = list(graph.graph.initializer) + [a.t for n in graph.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"]
    doubles = [t.name for t in constants if t.data_type == onnx.TensorProto.DOUBLE]
    ops = sorted({n.op_type for n in graph.graph.node})
    assert not doubles, doubles
    assert shape_of(graph.graph.input[0])[1:] == [2, 128, 27] and isinstance(shape_of(graph.graph.input[0])[0], str)
    temporary.replace(ONNX_FILE)
    print(f"wrote {ONNX_FILE} ({ONNX_FILE.stat().st_size} bytes), opset {opset['']} (requested {REQUESTED_OPSET})")
    for kind, values in (("input", graph.graph.input), ("output", graph.graph.output)):
        for v in values:
            print(f"  {kind}: {v.name} {shape_of(v)} {onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)}")
    print("  operators:", ", ".join(ops))
    print("  float64 tensors in the graph: none; SHA256:", sha(ONNX_FILE))


if __name__ == "__main__":
    main()
