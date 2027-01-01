import json

import numpy as np
import pytest
import torch

from mqbandnet.__main__ import main
from mqbandnet.episodes import EpisodeSampler
from mqbandnet.published import (
    DCFSL, SPN, DropBlock3d, SPNEncoder, dcfsl_modules, draw_task, labelled_episodes, scene_components,
)
from mqbandnet.scenes import synthetic_scene

# Stands in for the authors' file, with the same names and shapes, so no unlicensed code is copied here.
STAND_IN = '''
import torch
from torch import nn
class Mapping(nn.Sequential):
    def __init__(self, a, b): super().__init__(nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))
class D_Res_3d_CNN(nn.Module):
    def __init__(self, a, b, c):
        super().__init__(); self.f = nn.Linear(100, 160)
    def forward(self, x): return self.f(x.mean((-1, -2)))
class DomainClassifier(nn.Module):
    def __init__(self): super().__init__(); self.f = nn.Linear(1024, 1)
    def forward(self, x, i): calc_coeff(i); return self.f(x)
class RandomLayer(nn.Module):
    def __init__(self, dims, out):
        super().__init__(); self.random_matrix = [torch.randn(d, out) for d in dims]
    def forward(self, xs): return (xs[0] @ self.random_matrix[0]) * (xs[1] @ self.random_matrix[1]) / 32
'''


@pytest.mark.parametrize("protocol", ["random", "blocks"])
def test_episodes_reuse_one_labelled_set_and_never_query_it(protocol):
    sampler = EpisodeSampler(synthetic_scene(seed=1).gt, 5, 2, 15, 11, 32, protocol, min_count=20)
    labelled, episodes = labelled_episodes(sampler, sampler.classes, 2, 15, 5, 30, np.random.default_rng(0))
    fixed = {c: labelled[i] for i, c in enumerate(sampler.classes)}
    for e in episodes:
        for c, s in zip(e.classes, e.support):
            np.testing.assert_array_equal(s, fixed[c])
        gap = np.abs(e.query.reshape(-1, 1, 2) - labelled.reshape(1, -1, 2)).max(-1).min()
        assert gap >= (11 if protocol == "blocks" else 1)


def test_draw_task_keeps_support_and_query_apart():
    y = np.repeat(np.arange(6), 10)
    s, q = draw_task(y, 4, 3, 7, np.random.default_rng(0))
    assert (y[s] == y[s][:, :1]).all() and (y[q] == y[s][:, :1]).all()
    assert not set(s.ravel()) & set(q.ravel())


def test_dropblock_drops_the_expected_share_and_keeps_the_mean():
    torch.manual_seed(0)
    out = DropBlock3d(0.7, 3)(torch.ones(8, 16, 11, 11, 30))
    assert 0.2 < (out == 0).float().mean() < 0.35  # blocks overlap, so a little under 0.3
    assert out.mean().item() == pytest.approx(1, abs=1e-4)


def test_spn_sizes_follow_the_notebook():
    net = SPNEncoder()
    assert net(torch.randn(2, 30, 11, 11)).shape == (2, 128)
    assert net.hidden.in_features == 7 * 7 * 64 and net.plane[0].in_channels == 28 * 32


def test_components_are_white():
    scene = synthetic_scene("rosis", 3)
    z = scene_components(scene, 10)(scene.cube.reshape(-1, 80)[:, :, None, None].astype(np.float64))[..., 0, 0]
    np.testing.assert_allclose(np.cov(z.T), np.eye(10), atol=0.02)


@pytest.mark.parametrize("method, settings", [
    ("spn", ["train_episodes=2", "tune_episodes=2", "passes=2"]),
    ("dcfsl", ["train_episodes=4", "augmented=30"]),
])
def test_audit_command(tmp_path, method, settings):
    if method == "dcfsl":
        (tmp_path / "models.py").write_text(STAND_IN)
        settings = [*settings, f"folder={tmp_path.as_posix()}"]
    args = ["audit", "--method", method, "--runs", "2"]
    for s in settings:
        args += ["--method-set", s]
    for s in ["train_scenes=['synthetic:aviris:0']", "test_scenes=['synthetic:rosis:5']", "k_shot=2", "block=32",
              "min_count=20", "test_episodes=3", "device=cpu", f"out_dir={tmp_path.as_posix()}"]:
        args += ["--set", s]
    main(args)
    path = tmp_path / f"audit_{method}_2shot.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    row = result["audit"][0]
    assert row["runs"] == 2 and row["inflation"][0] == pytest.approx(row["OA_random"][0] - row["OA_blocks"][0])
    # a stopped audit repeats only what is missing
    second = result["raw"].pop("synthetic:rosis:5|1")
    result["raw"]["synthetic:rosis:5|0"]["random"] = [12.0]
    path.write_text(json.dumps(result), encoding="utf-8")
    main(args)
    raw = json.loads(path.read_text(encoding="utf-8"))["raw"]
    assert raw["synthetic:rosis:5|0"]["random"] == [12.0] and raw["synthetic:rosis:5|1"] == second


@pytest.mark.parametrize("method", [SPN(), DCFSL()])
def test_whole_scene_channels_match_cut_patches(method):
    scene, at = synthetic_scene("rosis", 1), np.array([[40, 50], [60, 7]])
    r = method.width // 2
    whole = method.channels(scene)[:, 40 - r : 41 + r, 50 - r : 51 + r]
    np.testing.assert_allclose(method.load(scene, at)[0], whole, atol=1e-3)


def test_missing_clone_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="clone"):
        dcfsl_modules(tmp_path)
