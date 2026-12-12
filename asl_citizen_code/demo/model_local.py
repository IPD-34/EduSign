"""Build the ST-GCN exactly as ST-GCN/stgcn_testing.py does and load the released weights on CPU."""
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ST-GCN"))

import torch

from architecture.st_gcn import STGCN
from architecture.fc import FC
from architecture.network import Network

WEIGHTS = ROOT / "weights" / "ASL_citizen_stgcn_weights.pt"
GLOSS_FILE = ROOT / "data" / "gloss_list.txt"


def load_gloss_list():
    return GLOSS_FILE.read_text(encoding="utf-8").splitlines()


def build_model(verbose=False):
    torch.set_default_dtype(torch.float64)
    n_classes = len(load_gloss_list())

    n_features = 256
    graph_args = {'num_nodes': 27, 'center': 0,
                  'inward_edges': [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5],
                                   [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                                   [9, 10], [7, 11], [11, 12], [7, 13], [13, 14],
                                   [7, 15], [15, 16], [17, 18], [17, 19], [19, 20],
                                   [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]}
    stgcn = STGCN(in_channels=2, graph_args=graph_args, edge_importance_weighting=True)
    fc = FC(n_features=n_features, num_class=n_classes, dropout_ratio=0.05)
    pose_model = Network(encoder=stgcn, decoder=fc)

    try:
        loaded = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        mode = "weights_only=True"
    except pickle.UnpicklingError as e:
        print("weights_only=True failed:", e)
        loaded = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
        mode = "weights_only=False"

    if isinstance(loaded, torch.nn.Module):
        kind, state = "whole model", loaded.state_dict()
    else:
        kind, state = "state_dict", loaded
    if verbose:
        print(f"loaded with {mode}; type={type(loaded).__name__}; treated as {kind}")
        print("entries:", len(state))
        for k in list(state)[:5] + list(state)[-5:]:
            print("  ", k, tuple(state[k].shape), state[k].dtype)

    result = pose_model.load_state_dict(state, strict=False)
    if verbose:
        print("missing keys:", result.missing_keys)
        print("unexpected keys:", result.unexpected_keys)
    if result.missing_keys or result.unexpected_keys:
        sys.exit("STOP: keys do not match")
    pose_model.load_state_dict(state, strict=True)  # also rejects shape mismatches
    pose_model.eval()
    return pose_model


if __name__ == "__main__":
    print("n_classes from gloss_list.txt:", len(load_gloss_list()))
    model = build_model(verbose=True)
    head = model.decoder.classifier.out_features
    print("head output size:", head)
    if head != 2731:
        sys.exit("STOP: head size is not 2731")
