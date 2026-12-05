"""CPU tiny-config tests only. Adapter round trips use BytesIO, never checkpoints."""
import copy
import csv
import io
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from core import adapters, infer, runtime, splits
from eval import reporting, subsample
from scripts import check_gate
from train.train_lora import EarlyStopping, manifest_sets, rng_state, restore_training_state, train_epoch, validate_config


class TinyPoseModel(torch.nn.Module):
    """Config-built mT5 with reduced linear stand-ins for the inspected pose chains.

    This is NOT a loaded Uni-Sign model. Attribute and temporal-block names mirror
    models.Uni_Sign/STGCNChain so freeze/save logic is exercised without weights.
    """
    def __init__(self, cfg):
        super().__init__()
        self.mt5_model = transformers.MT5ForConditionalGeneration(cfg)
        d = cfg.d_model
        self.pose_proj = torch.nn.Linear(4 * d, d)
        self.gcn_modules = torch.nn.ModuleDict({p: torch.nn.Linear(d, d) for p in ("body", "left", "right", "face_all")})
        self.fusion_gcn_modules = torch.nn.ModuleDict({p: torch.nn.Sequential(OrderedDict(
            (f"layer0_{i}", torch.nn.Linear(d, d)) for i in range(3))) for p in self.gcn_modules})
        self.gcn_modules["left"] = self.gcn_modules["right"]
        self.fusion_gcn_modules["left"] = self.fusion_gcn_modules["right"]

    def forward(self, src, tgt):
        features = [self.fusion_gcn_modules[p](self.gcn_modules[p](src["hidden"])) for p in self.gcn_modules]
        embeds = self.pose_proj(torch.cat(features, dim=-1))
        out = self.mt5_model(inputs_embeds=embeds, labels=tgt["labels"])
        loss = torch.nn.functional.cross_entropy(out.logits.flatten(0, 1), tgt["labels"].flatten(), label_smoothing=0.1)
        return {"loss": loss, "logits": out.logits, "inputs_embeds": embeds,
                "attention_mask": torch.ones(embeds.shape[:2], dtype=torch.long)}


@pytest.fixture
def base(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    def forbidden(*args, **kwargs):
        pytest.fail("real base/checkpoint loading is forbidden in CPU tests")
    monkeypatch.setattr(runtime, "load_base", forbidden)
    cfg = transformers.MT5Config(vocab_size=32, d_model=8, d_kv=4, d_ff=16,
                                num_layers=1, num_decoder_layers=1, num_heads=2, dropout_rate=0.0)
    return TinyPoseModel(cfg)


@pytest.fixture
def batch():
    return {"hidden": torch.randn(2, 3, 8)}, {"labels": torch.tensor([[2, 3, 1], [4, 5, 1]])}


def test_adapter_off_equals_base(base, batch):
    base.eval()
    with torch.no_grad():
        expected = base(*batch)["logits"].clone()
    adapters.configure_adapters(base, 1)
    base.eval()
    with base.mt5_model.disable_adapter(), torch.no_grad():
        assert torch.equal(base(*batch)["logits"], expected)
    with torch.no_grad():
        assert torch.equal(base(*batch)["logits"], expected)  # PEFT zero-B initialization


@pytest.mark.parametrize("stage", [1, 2])
def test_exact_trainable_parameters_printed(base, stage):
    adapters.configure_adapters(base, stage)
    expected = {n for n, p in base.named_parameters() if
                (n.startswith("mt5_model.") and ("lora_A" in n or "lora_B" in n)) or
                n.startswith("pose_proj.") or (stage == 2 and n.startswith("fusion_gcn_modules.") and ".layer0_2." in n)}
    actual = set(adapters.trainable_names(base))
    assert actual == expected
    assert all(p.dtype == torch.float32 for p in base.parameters() if p.requires_grad)
    groups = adapters.parameter_groups(base, 1e-4, 3e-4, 1e-4 if stage == 2 else None)
    assert len({id(p) for g in groups for p in g["params"]}) == len(actual)
    print(f"STAGE {stage} trainable parameters:\n" + "\n".join(sorted(actual)))


@pytest.mark.parametrize("stage", [1, 2])
def test_two_step_finite_and_in_memory_roundtrip(base, batch, stage):
    pristine = copy.deepcopy(base)
    adapters.configure_adapters(base, stage)
    optimizer = torch.optim.AdamW(adapters.parameter_groups(base, 1e-4, 3e-4, 1e-4))
    frozen = {n:p.clone() for n,p in base.named_parameters() if not p.requires_grad}
    loss = train_epoch(base, [batch, batch], optimizer, 1, "cpu")
    assert np.isfinite(loss) and all(torch.isfinite(p).all() for p in base.parameters())
    assert all(torch.equal(p, frozen[n]) for n,p in base.named_parameters() if n in frozen)
    payload = adapters.adapter_state(base)
    assert set(payload["auxiliary"]) == set(adapters.auxiliary_modules(base, stage))
    assert all("lora_" in n for n in payload["lora"])
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    buffer.seek(0)
    adapters.load_adapter_state(pristine, torch.load(buffer, weights_only=True))
    base.eval()
    pristine.eval()
    with torch.no_grad():
        assert torch.equal(base(*batch)["logits"], pristine(*batch)["logits"])


def test_resume_matches_uninterrupted_next_step(base, batch):
    pristine = copy.deepcopy(base)
    adapters.configure_adapters(base, 1)
    opt = torch.optim.AdamW(adapters.parameter_groups(base, 1e-4, 3e-4))
    train_epoch(base, [batch], opt, 1, "cpu")
    state, optimizer_state, rng = adapters.adapter_state(base), copy.deepcopy(opt.state_dict()), rng_state()
    train_epoch(base, [batch], opt, 1, "cpu")
    adapters.configure_adapters(pristine, 1)
    other = torch.optim.AdamW(adapters.parameter_groups(pristine, 1e-4, 3e-4))
    saved = {"adapter": state, "optimizer": optimizer_state, "rng": rng, "epoch": 0,
             "config": {"stage": 1, "init_adapter": "initial"}, "early_stopping": dict(EarlyStopping(2).__dict__),
             "history": [], "best_adapter": state}
    restored = restore_training_state(pristine, other, EarlyStopping(2), saved, {"stage": 1, "resume": "in-memory"})
    assert restored[0] == 1
    train_epoch(pristine, [batch], other, 1, "cpu")
    base.eval()
    pristine.eval()
    with torch.no_grad():
        assert torch.equal(base(*batch)["logits"], pristine(*batch)["logits"])
    with pytest.raises(ValueError, match="configuration differs"):
        restore_training_state(pristine, other, EarlyStopping(2), saved, {"stage": 2})


def test_early_stop_synthetic_scores():
    stopping = EarlyStopping(2)
    assert stopping.update(1.0) == (True, False)
    assert stopping.update(2.0) == (True, False)
    assert stopping.update(2.0) == (False, False)
    assert stopping.update(1.0) == (False, True)
    with pytest.raises(ValueError):
        stopping.update(float("nan"))


def write_ids(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["clip_id", "article_id", "signer_id", "split"])
        writer.writeheader()
        writer.writerows(rows)


def row(cid, aid, split):
    return {"clip_id": cid, "article_id": str(aid), "signer_id": "P0", "split": split}


@pytest.mark.parametrize("other", [row("train", 2, "test"), row("eval", 1, "test")])
def test_eval_and_gate_guard_clip_or_article(tmp_path, other):
    train, evaluation = tmp_path / "train.csv", tmp_path / "eval.csv"
    write_ids(train, [row("train", 1, "train")])
    write_ids(evaluation, [other])
    with pytest.raises(ValueError, match="overlap"):
        reporting.read_manifest(evaluation, train_manifest=train)
    with pytest.raises(ValueError, match="overlap"):
        check_gate.main(["--metrics", str(tmp_path / "nonexistent.json"), "--manifest", str(evaluation),
                         "--train-manifest", str(train)])


def test_validation_full_manifest_guard_before_subsetting(tmp_path):
    train, val, evaluation = [tmp_path / s for s in ("train.csv", "val.csv", "eval.csv")]
    write_ids(train, [row("t", 1, "train")])
    write_ids(val, [row("v", 2, "val"), row("bad", 1, "val")])
    write_ids(evaluation, [row(f"e{i}", 100+i, "test") for i in range(300)])
    cfg = {"train_manifest": train, "train_guard_manifest": train, "validation_manifest": val,
           "eval_manifest": evaluation, "validation_subset_size": 1, "seed": 42}
    with pytest.raises(ValueError, match="validation/full-train.*article_id"):
        manifest_sets(cfg)
    write_ids(val, [row("v", 100, "val")])
    with pytest.raises(ValueError, match="validation/eval300"):
        manifest_sets(cfg)


def test_eval_guard_checks_full_manifest_before_limit(tmp_path):
    train, evaluation = tmp_path / "train.csv", tmp_path / "eval.csv"
    write_ids(train, [row("z", 1, "train")])
    write_ids(evaluation, [row("a", 2, "test"), row("z", 1, "test")])
    with pytest.raises(ValueError, match="overlap"):
        reporting.read_manifest(evaluation, limit=1, train_manifest=train)


def test_subsampling_reused_and_69_point_mapping():
    assert runtime.subsample_pose is subsample.subsample_pose
    assert infer.subsample_indices is subsample.subsample_indices
    assert len(infer.KEPT) == len(set(infer.KEPT)) == 69
    pose = np.random.default_rng(7).random((700, 69, 3), dtype=np.float32)
    raw = infer.retained_to_raw(pose)
    assert raw["keypoints"].shape == (256, 1, 133, 2)
    assert np.array_equal(raw["keypoints"][:, 0, infer.KEPT], pose[subsample.subsample_indices(700), :, :2])
    with pytest.raises(ValueError):
        infer.retained_to_raw(np.zeros((2, 68, 3)))


def test_infer_contract_without_loading_real_weights(base, monkeypatch, batch):
    loader = type("FakeLoader", (), {})()
    monkeypatch.setattr(runtime, "read_config", lambda p: {"device": "cpu"})
    monkeypatch.setattr(runtime, "load_base", lambda cfg, device: (base, loader))
    model = infer.load_model(config_path="synthetic-config")
    assert model.model is base and not base.training
    with pytest.raises(ValueError, match="beam"):
        model.translate(np.zeros((1, 69, 3)), beam=1)
    src = {"hidden": batch[0]["hidden"], "names": ["c0"], "mask": torch.ones(2, 3, dtype=torch.long)}
    moved = runtime.to_device(src, "cpu")
    assert moved["names"] == ["c0"] and moved["mask"].dtype == torch.long


def test_tiny_generation_returns_token_log_probs(base, batch):
    adapters.configure_adapters(base, 1)
    class NumericTokenizer:
        eos_token_id = 1
        def batch_decode(self, sequences, skip_special_tokens):
            return [",".join(map(str, sequence.tolist())) for sequence in sequences]
    class FakeOnlineLoader:
        def load_pose(self):
            assert len(self.pose_data["scores"]) <= 256
            return {}, {}
        def collate_fn(self, samples):
            assert len(samples) == 1
            return {"hidden": batch[0]["hidden"][:1]}, {"labels": batch[1]["labels"][:1]}
    base.mt5_tokenizer = NumericTokenizer()
    api = infer.Translator(base, FakeOnlineLoader(), "cpu")
    pose = np.random.default_rng(7).random((700, 69, 3), dtype=np.float32)
    text, scores = api.translate(pose)
    assert isinstance(text, str) and 1 <= len(scores) <= 100
    assert np.isfinite(scores).all() and max(scores) <= 1e-5
    assert api.translate(pose) == (text, scores)


def test_configs_use_existing_manifests_and_fixed_settings(monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    for name in ("UNISIGN_DIR", "CHECKPOINT", "POSE_DIR", "REFERENCES", "TRAIN_OUT", "INIT_ADAPTER"):
        monkeypatch.setenv("EDUSIGN_" + name, "synthetic-" + name.lower())
    counts = {"lora_smoke": 500, "lora_s1_1k": 1000, "lora_s1_3k": 3000,
              "lora_s2_1k": 1000, "lora_s2_3k": 3000, "lora_s1_10k": 10000}
    for name, n in counts.items():
        cfg = validate_config(runtime.read_config(repo / "experiments" / (name + ".yaml")))
        train, val = manifest_sets(cfg)
        assert len(train) == n and len(val) == 100
        assert cfg["eval_manifest"] == "manifests/eval300.csv"
        assert cfg["lr_projection"] > cfg["lr_lora"] and cfg["label_smoothing"] == 0.1
    assert not (repo / "manifests" / "train_10k.csv").exists()
    with pytest.raises(ValueError, match="num_beams"):
        validate_config({**cfg, "num_beams": 1})
