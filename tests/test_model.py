import numpy as np
import pytest
import torch

from mqbandnet.episodes import EpisodeSampler
from mqbandnet.grouping import group_scene
from mqbandnet.model import (MQBandNet, ModelConfig, SceneTensors, energies, subset_weights,
                             support_features)
from mqbandnet.scenes import synthetic_scene
from mqbandnet.solvers import make_solver


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    s = synthetic_scene(size=96, field=12)
    g = group_scene(s, 12)
    sampler = EpisodeSampler(s.gt, n_way=3, k_shot=2, n_query=5, min_count=15)
    return g, SceneTensors(g, 9), sampler.episodes(3, 0)


def test_patches_match_direct_indexing(setup):
    g, scene, _ = setup
    p = scene.patches(np.array([[20, 30], [0, 0]]))
    np.testing.assert_array_equal(p[0], g.maps[:, 16:25, 26:35])
    np.testing.assert_array_equal(p[1, :, 4, 4], g.maps[:, 0, 0])
    np.testing.assert_array_equal(p[1, :, 3, 4], g.maps[:, 1, 0])  # reflected


def test_support_features_follow_m2():
    v = torch.randn(4, 3, 6)
    f = support_features(v, torch.ones(6))
    mu = v.mean(1)
    np.testing.assert_allclose(f[:, 0].exp(), mu.var(0, unbiased=False), rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(f[:, 1].exp(), v.var(1).mean(0), rtol=1e-3, atol=1e-5)
    one = support_features(v[:, :1], torch.ones(6))
    assert (one[:, 1:3] == 0).all()  # the K = 1 mask


def test_generator_output_is_banded_nonnegative_and_index_free(setup):
    _, scene, eps = setup
    model = MQBandNet(ModelConfig(omega=2))
    h, J = model.coefficients(eps[0], scene)
    d = np.abs(np.subtract.outer(np.arange(12), np.arange(12)))
    assert (J[(d == 0) | (d > 2)] == 0).all() and (J >= 0).all()
    torch.testing.assert_close(J, J.T)
    assert model.qubo(eps[0], scene).bandwidth <= 2


def test_gradients_match_the_closed_form_of_m4():
    G, M = 7, 5
    rng = np.random.default_rng(0)
    h = torch.randn(G, dtype=torch.float64, requires_grad=True)
    J = torch.triu(torch.rand(G, G, dtype=torch.float64), 1)
    J = (J + J.T).requires_grad_()
    x = torch.as_tensor(np.stack([rng.permutation(G) < 3 for _ in range(M)]), dtype=torch.float64)
    loss = torch.rand(M, dtype=torch.float64)
    q, T = subset_weights(energies(h, J, x))
    L = (q * loss).sum()
    L.backward()
    w = (q * (loss - L) / T).detach()
    torch.testing.assert_close(h.grad, -(w[:, None] * x).sum(0))
    # each pair appears twice in the symmetric matrix, so each entry holds half
    torch.testing.assert_close(2 * h.new_tensor(J.grad.numpy()), -torch.einsum("m,mi,mj->ij", w, x, x))


def test_loss_does_not_depend_on_the_scale_of_the_qubo():
    x = torch.as_tensor(np.eye(6, dtype=np.float32)[:5])
    h, J = torch.randn(6), torch.zeros(6, 6)
    a, b = subset_weights(energies(h, J, x))[0], subset_weights(energies(50 * h, J, x))[0]
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_pooling_equals_encoding_only_the_chosen_channels(setup):
    _, scene, eps = setup
    enc = MQBandNet().encoder
    with torch.no_grad():
        enc.attention.normal_()
        z = enc.channels(scene.patches(eps[0].support), scene)
        x = torch.zeros(1, 12)
        x[0, [1, 5, 8]] = 1
        chosen = z[:, [8, 1, 5]]  # another order, other channels absent
        torch.testing.assert_close(enc.pool(z, x), enc.pool(chosen, torch.ones(1, 3)))


@pytest.mark.parametrize("kw", [
    dict(), dict(omega=0), dict(estimator="reinforce"), dict(estimator="straight_through"),
    dict(selector="gumbel"), dict(use_code=False),
])
def test_every_learned_selector_gets_a_gradient(setup, kw):
    _, scene, eps = setup
    torch.manual_seed(1)
    model, rng = MQBandNet(ModelConfig(k=3, **kw)), np.random.default_rng(0)
    sum(model.training_loss(ep, scene, rng) for ep in eps * 3).backward()
    assert model.generator.f[0].weight.grad.abs().sum() > 0
    assert model.encoder.stem[0].weight.grad.abs().sum() > 0
    has_pair_grad = model.generator.a.grad is not None and model.generator.a.grad.abs() > 0
    assert has_pair_grad == (kw.get("omega", 2) > 0 and kw.get("selector") != "gumbel")


def test_query_labels_and_pixels_do_not_affect_the_selection(setup):
    _, scene, eps = setup
    model, ep = MQBandNet(ModelConfig(k=3)), eps[0]
    a = model.select(ep, scene, np.random.default_rng(0))
    ep2 = type(ep)(ep.classes, ep.support, np.zeros_like(ep.query))
    torch.testing.assert_close(a, model.select(ep2, scene, np.random.default_rng(0)))
    assert a.sum() == 3


def test_solver_can_be_swapped_at_test_time(setup):
    _, scene, eps = setup
    model = MQBandNet(ModelConfig(k=3))
    a = model.select(eps[0], scene, np.random.default_rng(0))
    b = model.select(eps[0], scene, np.random.default_rng(0), solver=make_solver("sa", 3000))
    torch.testing.assert_close(a, b)


def test_scaled_h_is_standardised_and_keeps_the_ranking():
    """Scaling must not change which subsets are best when there is no pair term."""
    from mqbandnet.episodes import EpisodeSampler
    from mqbandnet.grouping import group_scene
    from mqbandnet.scenes import synthetic_scene

    scene = synthetic_scene(seed=2)
    tensors = SceneTensors(group_scene(scene, 8), 9)
    ep = EpisodeSampler(scene.gt, 5, 3, 15, min_count=20).sample(np.random.default_rng(0))
    torch.manual_seed(0)
    plain = MQBandNet(ModelConfig(k=3))
    scaled = MQBandNet(ModelConfig(k=3, scale_h=True))
    scaled.load_state_dict(plain.state_dict())
    a, b = plain.coefficients(ep, tensors)[0].detach(), scaled.coefficients(ep, tensors)[0].detach()
    assert b.mean().abs() < 1e-5 and abs(b.std().item() - 1) < 1e-3
    assert a.argsort().tolist() == b.argsort().tolist()


@pytest.mark.parametrize("selector", ["qubo", "gumbel"])
def test_exploration_trains_the_encoder_but_not_the_generator(selector):
    model = MQBandNet(ModelConfig(k=3, selector=selector, explore=2.0))
    losses = torch.tensor([1.0, 2.0, 4.0, 6.0])
    assert model._explored(losses, 2).item() == pytest.approx(3 + 2 * 5)
    x = model._random_subsets(torch.zeros(8), np.random.default_rng(0))
    assert x.shape == (4, 8) and (x.sum(1) == 3).all() and not x.requires_grad
