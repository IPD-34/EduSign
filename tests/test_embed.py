"""Tiny config-built pose encoder only; no real model/tokenizer/checkpoint."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')
pytest.importorskip('peft')  # existing core.infer loading module dependency

from core import embed as api, infer
from eval import subsample


class ProbeProjection(torch.nn.Linear):
    def forward(self, value):
        self.grad_enabled = torch.is_grad_enabled()
        self.frames = value.shape[1]
        return super().forward(value)


class TinyPoseEncoder(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.modes = ['body', 'left', 'right', 'face_all']
        self.proj_linear = torch.nn.ModuleDict({p: torch.nn.Linear(3, 4) for p in self.modes})
        self.gcn_modules = torch.nn.ModuleDict({p: torch.nn.Conv2d(4, 4, 1) for p in self.modes})
        self.fusion_gcn_modules = torch.nn.ModuleDict({
            p: torch.nn.Conv2d(4, 4, (3, 1), padding=(1, 0)) for p in self.modes})
        for modules in (self.proj_linear, self.gcn_modules, self.fusion_gcn_modules):
            modules['left'] = modules['right']
        self.part_para = torch.nn.Parameter(torch.zeros(16))
        self.pose_proj = ProbeProjection(16, cfg.d_model)

    def forward(self, *args):
        pytest.fail('embedding must not invoke the full loss/decoder forward')


class FakeOnlineLoader:
    padding = 0

    def load_pose(self):
        raw = np.concatenate((np.asarray(self.pose_data['keypoints']), np.asarray(self.pose_data['scores'])[..., None]), axis=-1)[:, 0]
        indices = (infer.KEPT[:9], infer.KEPT[9:30], infer.KEPT[30:51], infer.KEPT[51:])
        self.parts = {p: torch.from_numpy(raw[:, ids]) for p, ids in zip(
            ('body', 'left', 'right', 'face_all'), indices)}
        return self.parts, {}

    def collate_fn(self, samples):
        n = len(self.pose_data['scores'])
        src = {p: torch.cat([value, torch.full((self.padding, *value.shape[1:]), 999.0)], dim=0)[None]
               for p, value in self.parts.items()}
        src['attention_mask'] = torch.cat([torch.ones(n), torch.zeros(self.padding)])[None].long()
        return src, {'gt_sentence': ['SYNTHETIC_PLACEHOLDER']}


@pytest.fixture
def loaded(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(19)
    cfg = transformers.MT5Config(d_model=8)
    model, loader = TinyPoseEncoder(cfg), FakeOnlineLoader()
    model.mt5_tokenizer = SimpleNamespace()  # no real tokenizer construction
    monkeypatch.setattr(infer, '_default', infer.Translator(model, loader, 'cpu'))
    pose = np.random.default_rng(11).random((5, 69, 3), dtype=np.float32)
    yield model, loader, pose
    torch.set_num_threads(previous)


def test_shape_dtype_unit_norm_and_exact_determinism(loaded):
    model, _, pose = loaded
    model.train()
    first, second = api.embed(pose), api.embed(pose)
    assert first.shape == (8,) and first.dtype == np.float32
    assert abs(np.linalg.norm(first) - 1) < 1e-5
    assert np.array_equal(first, second)
    assert not model.training and not model.pose_proj.grad_enabled


def test_different_poses_give_different_vectors(loaded):
    _, _, pose = loaded
    assert not np.array_equal(api.embed(pose), api.embed(pose * 2 + 0.3))


@pytest.mark.parametrize('bias', [0.0, 1e-12])
def test_zero_or_near_zero_norm_raises(loaded, bias):
    model, _, pose = loaded
    with torch.no_grad():
        model.pose_proj.weight.zero_()
        model.pose_proj.bias.fill_(bias)
    with pytest.raises(ValueError, match='norm'):
        api.embed(pose)


@pytest.mark.parametrize('shape', [(69, 3), (0, 69, 3), (2, 68, 3), (2, 69, 2), (1, 1, 69, 3)])
def test_bad_pose_shapes_raise(loaded, shape):
    with pytest.raises(ValueError):
        api.embed(np.zeros(shape, dtype=np.float32))


def test_nonfinite_pose_raises(loaded):
    _, _, pose = loaded
    pose[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        api.embed(pose)


def test_padding_does_not_change_embedding_even_with_temporal_convolution(loaded):
    _, loader, pose = loaded
    original = api.embed(pose)
    loader.padding = 4
    assert np.array_equal(original, api.embed(pose))


def test_existing_subsampling_is_reused(loaded, monkeypatch):
    model, _, _ = loaded
    calls = []
    def indices(n, cap):
        calls.append((n, cap))
        return subsample.subsample_indices(n, cap)
    monkeypatch.setattr(infer, 'subsample_indices', indices)
    api.embed(np.random.default_rng(3).random((600, 69, 3), dtype=np.float32))
    assert calls == [(600, 256)] and model.pose_proj.frames == 256


def test_load_model_is_required(monkeypatch):
    monkeypatch.setattr(infer, '_default', None)
    with pytest.raises(RuntimeError, match='load_model'):
        api.embed(np.zeros((1, 69, 3), dtype=np.float32))
