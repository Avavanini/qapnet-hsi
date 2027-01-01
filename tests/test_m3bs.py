import numpy as np
import torch

from mqbandnet.grouping import band_patches
from mqbandnet.m3bs import M3BS, BandScorer, M3BSConfig, band_graph, best_groups, vote
from mqbandnet.scenes import synthetic_scene

TINY = M3BSConfig(n_bands=6, w=9, epochs=3, batch=16, pool=60, teacher_steps=3, particles=2,
                  swarm_iterations=1, fitness_steps=2)


def test_band_patches_match_direct_slicing():
    scene = synthetic_scene("rosis", 0)
    got = band_patches(scene, np.array([[20, 30], [0, 0]]), 5, standardise=False)
    np.testing.assert_allclose(got[0], scene.cube[18:23, 28:33].transpose(2, 0, 1), rtol=1e-6)
    np.testing.assert_allclose(got[1, :, 2, 2], scene.cube[0, 0], rtol=1e-6)
    z = band_patches(scene, np.argwhere(scene.gt > 0), 1)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-3)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-3)


def test_graph_keeps_the_requested_number_of_edges():
    A = band_graph(torch.randn(3, 12, 7), max_edges=10)
    off = A * (1 - torch.eye(12))
    assert ((off > 0).sum((1, 2)) == 20).all()  # ten undirected edges
    torch.testing.assert_close(A, A.transpose(1, 2))
    assert torch.linalg.eigvalsh(A).max() <= 1 + 1e-5


def test_vote_prefers_agreement():
    label = vote([np.array([0, 1]), np.array([1, 2]), np.array([1, 2])], 5, 2, np.random.default_rng(0))
    assert label.tolist() == [0, 1, 1, 0, 0]


def test_best_groups_uses_the_group_mean():
    assert best_groups(np.array([0.9, 0.1, 0.6, 0.6, 0.2]), np.array([0, 2, 4, 5]), 1).tolist() == [0, 1, 0]


def test_training_moves_the_scorer_and_never_reads_target_labels():
    model = M3BS(TINY)
    before = model.scorer.first.bases.detach().clone()
    model.fit([synthetic_scene("aviris", 0), synthetic_scene("rosis", 1)], log=lambda *_: None)
    assert not torch.equal(before, model.scorer.first.bases)
    assert all(len(b) == 6 for picks in model.teacher_bands.values() for b in picks.values())
    target = synthetic_scene("rosis", 2)
    model.rng = np.random.default_rng(5)
    a = model.band_scores(target, 20)
    target.gt[:] = 0
    model.rng = np.random.default_rng(5)
    np.testing.assert_array_equal(a, model.band_scores(target, 20))
    assert a.shape == (80,) and np.ptp(a) > 0


def test_scorer_can_learn_a_band_label():
    torch.manual_seed(0)
    scene = synthetic_scene("rosis", 0)
    x = torch.as_tensor(band_patches(scene, np.argwhere(scene.gt > 0)[::500], 9))
    label = torch.zeros(80)
    label[30:40] = 1
    net = BandScorer(81)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(60):
        logits = net(x, 300)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, label.expand_as(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert label[logits.mean(0).topk(10).indices].mean() >= 0.7
