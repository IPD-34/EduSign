"""PEFT 0.10.0 q/v LoRA on Uni_Sign.mt5_model; auxiliary weights kept separate.

models.py:100,267 identifies pose_proj. stgcn_layers/stgcn_block.py:
STGCNChain adds layer{i}_{j}; get_stgcn_chain('temporal') uses [[256,3]],
so the last block is fusion_gcn_modules[part].layer0_2 (STGCN_block).
Stage 2 means the last temporal block of each part; left/right are aliased.
Frozen modules stay in eval mode so their BatchNorm buffers do not change.
"""
import copy

import torch
from peft import LoraConfig, TaskType, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict


def auxiliary_modules(model, stage):
    if stage not in (1, 2):
        raise ValueError("stage must be 1 or 2")
    modules = {"pose_proj": model.pose_proj}
    if stage == 2:
        seen = set()
        for part, chain in model.fusion_gcn_modules.items():
            children = list(chain.named_children())
            if not children or children[-1][0] != "layer0_2":
                raise ValueError("UNKNOWN last ST-GCN block: expected temporal STGCNChain.layer0_2")
            name, block = children[-1]
            if id(block) not in seen:
                modules[f"fusion_gcn_modules.{part}.{name}"] = block
                seen.add(id(block))
    return modules


def configure_adapters(model, stage=1):
    model.requires_grad_(False)
    if not hasattr(model.mt5_model, "peft_config"):
        model.mt5_model = get_peft_model(model.mt5_model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, target_modules=["q", "v"],
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none"))
    for name, p in model.mt5_model.named_parameters():
        p.requires_grad_("lora_A" in name or "lora_B" in name)
    for module in auxiliary_modules(model, stage).values():
        module.requires_grad_(True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model._edusign_stage = stage
    return model


def trainable_names(model):
    return [name for name, p in model.named_parameters() if p.requires_grad]


def training_mode(model):
    """Activate LoRA dropout and stage-2 blocks only, not frozen backbone BN."""
    model.eval()
    model.mt5_model.train()
    for module in auxiliary_modules(model, model._edusign_stage).values():
        module.train()


def parameter_groups(model, lr_lora, lr_projection, lr_stgcn=None):
    if not 1e-4 <= lr_lora < lr_projection <= 3e-4:
        raise ValueError("require 1e-4 <= lr_lora < lr_projection <= 3e-4")
    lora, projection, stgcn = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("mt5_model.") and ("lora_A" in name or "lora_B" in name):
            lora.append(p)
        elif name.startswith("pose_proj."):
            projection.append(p)
        elif name.startswith("fusion_gcn_modules."):
            stgcn.append(p)
        else:
            raise ValueError(f"unexpected trainable parameter: {name}")
    groups = [{"params": lora, "lr": lr_lora}, {"params": projection, "lr": lr_projection}]
    if stgcn:
        if lr_stgcn is None or not 1e-4 <= lr_stgcn <= 3e-4:
            raise ValueError("stage 2 requires lr_stgcn in [1e-4,3e-4]")
        groups.append({"params": stgcn, "lr": lr_stgcn})
    return groups


def adapter_state(model):
    """In-memory artifact; contains no frozen base weights or sentence text."""
    stage = model._edusign_stage
    def cpu(state):
        return {k: v.detach().cpu().clone() for k, v in state.items()}
    return {"format": 1, "stage": stage,
            "lora": cpu(get_peft_model_state_dict(model.mt5_model, save_embedding_layers=False)),
            "auxiliary": {name: cpu(module.state_dict()) for name, module in auxiliary_modules(model, stage).items()}}


def load_adapter_state(model, state, stage=None):
    if state.get("format") != 1 or state.get("stage") not in (1, 2):
        raise ValueError("invalid EduSign adapter artifact")
    source_stage = state["stage"]
    configure_adapters(model, source_stage)
    expected = get_peft_model_state_dict(model.mt5_model, save_embedding_layers=False)
    if set(expected) != set(state["lora"]):
        raise ValueError("adapter q/v keys do not match model")
    set_peft_model_state_dict(model.mt5_model, copy.deepcopy(state["lora"]))
    modules = auxiliary_modules(model, source_stage)
    if set(modules) != set(state["auxiliary"]):
        raise ValueError("adapter auxiliary modules do not match model")
    for name, module in modules.items():
        module.load_state_dict(state["auxiliary"][name], strict=True)
    configure_adapters(model, source_stage if stage is None else stage)
    return model
