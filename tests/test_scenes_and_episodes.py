import itertools

import numpy as np
import pytest
from scipy import io as sio

from mqbandnet.episodes import EpisodeSampler, separate_roles, split_blocks
from mqbandnet.grouping import group_scene, pca_scene, segment_bands
from mqbandnet.scenes import SCENES, Scene, load_scene, synthetic_scene


@pytest.fixture(scope="module")
def scene():
    return synthetic_scene(size=96, field=12)


def min_distance(a, b):
    return np.abs(a[:, None] - b[None]).max(-1).min()


def test_separation_is_exactly_w_at_a_straight_boundary():
    roles = np.zeros((40, 40), int)
    roles[:, 20:] = 1
    kept = separate_roles(roles, 9)
    assert (~kept[0]).sum() == 8  # the strip of M7
    assert min_distance(np.argwhere(kept & (roles == 0)), np.argwhere(kept & (roles == 1))) == 9


@pytest.mark.parametrize("w", [3, 5, 9])
def test_separation_holds_for_any_role_map(w):
    roles = np.kron(np.random.default_rng(w).integers(0, 3, (4, 4)), np.ones((17, 17), int))
    kept = separate_roles(roles, w)
    for r, s in itertools.combinations(range(3), 2):
        a, b = np.argwhere(kept & (roles == r)), np.argwhere(kept & (roles == s))
        if len(a) and len(b):
            assert min_distance(a, b) >= w


def test_block_episodes_never_share_a_pixel(scene):
    sampler = EpisodeSampler(scene.gt, n_way=4, k_shot=5, w=9, block=24, min_count=20)
    for ep in sampler.episodes(30, seed=0):
        assert ep.support.shape == (4, 5, 2) and ep.query.shape == (4, 15, 2)
        assert min_distance(ep.support.reshape(-1, 2), ep.query.reshape(-1, 2)) >= 9
        for c, s, q in zip(ep.classes, ep.support, ep.query):
            assert (scene.gt[tuple(s.T)] == c).all() and (scene.gt[tuple(q.T)] == c).all()


def test_random_episodes_do_overlap(scene):
    sampler = EpisodeSampler(scene.gt, n_way=4, k_shot=5, protocol="random")
    gaps = [min_distance(e.support.reshape(-1, 2), e.query.reshape(-1, 2)) for e in sampler.episodes(20, 0)]
    assert min(gaps) >= 1 and np.median(gaps) < 9


def test_episodes_are_reproducible_and_small_classes_are_dropped(scene):
    gt = scene.gt.copy()
    gt[gt == 1] = 0
    gt[:2, :2] = 1  # four pixels left
    sampler = EpisodeSampler(gt, n_way=3, w=9, min_count=20)
    assert 1 in sampler.dropped
    a, b = sampler.episodes(3, 7), sampler.episodes(3, 7)
    assert all((x.support == y.support).all() and (x.query == y.query).all() for x, y in zip(a, b))
    with pytest.raises(ValueError, match="only"):
        EpisodeSampler(gt, n_way=20, min_count=20)


def test_segmentation_is_optimal_against_brute_force():
    z = np.random.default_rng(0).normal(size=(200, 9)).cumsum(1)
    corr = np.corrcoef(z.T)

    def cost(edges):
        return sum((b - a) - corr[a:b, a:b].sum() / (b - a) for a, b in zip(edges[:-1], edges[1:]))

    best = min(cost((0, *c, 9)) for c in itertools.combinations(range(1, 9), 3))
    edges = segment_bands(corr, 4)
    assert edges[0] == 0 and edges[-1] == 9 and (np.diff(edges) > 0).all()
    assert cost(edges) == pytest.approx(best)


def test_group_values_and_statistics(scene):
    g = group_scene(scene, 8)
    z = (scene.cube - scene.cube.mean((0, 1))) / scene.cube.std((0, 1))
    lo, hi = g.edges[2], g.edges[3]
    np.testing.assert_allclose(g.maps[2], z[..., lo:hi].mean(-1), atol=1e-4)
    np.testing.assert_allclose(g.rho, np.corrcoef(g.maps.reshape(8, -1)), atol=1e-5)
    assert (np.diff(g.wavelengths) > 0).all() and (g.snr > 0).all()
    assert group_scene(scene, None).G == 120


def test_constant_band_is_harmless(scene):
    cube = scene.cube.copy()
    cube[..., 3] = 7
    g = group_scene(Scene("x", cube, scene.gt, scene.wavelengths), None)
    assert np.isfinite(g.rho).all() and (g.maps[3] == 0).all() and np.isfinite(g.snr).all()


def test_pca_components_are_uncorrelated(scene):
    p = pca_scene(scene, 4)
    np.testing.assert_allclose(p.rho, np.eye(4), atol=1e-2)
    assert not p.has_wavelengths


def test_registered_wavelengths_match_published_band_counts():
    bands = dict(indian_pines=200, salinas=204, pavia_university=103, ksc=176, chikusei=128, houston2013=144)
    assert {n: len(s["wavelengths"]) for n, s in SCENES.items()} == bands


def test_loading_mat_files(tmp_path):
    cube, gt = np.random.default_rng(0).random((12, 10, 103)), np.arange(120).reshape(12, 10) % 4
    sio.savemat(tmp_path / "PaviaU.mat", {"paviaU": cube})
    sio.savemat(tmp_path / "PaviaU_gt.mat", {"paviaU_gt": gt})
    s = load_scene("pavia_university", tmp_path)
    np.testing.assert_allclose(s.cube, cube, rtol=1e-6)
    np.testing.assert_array_equal(s.gt, gt)
    with pytest.raises(FileNotFoundError):
        load_scene("salinas", tmp_path)


def test_loading_hdf5_and_struct_mat_files(tmp_path):
    h5py = pytest.importorskip("h5py")
    cube, gt = np.random.default_rng(0).random((6, 5, 128)), np.arange(30).reshape(6, 5)
    sio.savemat(tmp_path / SCENES["chikusei"]["gt"], {"GT": {"gt": gt, "note": "x"}})
    # the HDF5-based format has a MATLAB header that scipy recognises and rejects
    with h5py.File(tmp_path / SCENES["chikusei"]["cube"], "w", userblock_size=512) as f:
        f["chikusei"] = cube.T
    data = bytearray((tmp_path / SCENES["chikusei"]["cube"]).read_bytes())
    data[:128] = b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM"
    (tmp_path / SCENES["chikusei"]["cube"]).write_bytes(data)
    s = load_scene("chikusei", tmp_path)
    np.testing.assert_allclose(s.cube, cube, rtol=1e-6)
    np.testing.assert_array_equal(s.gt, gt)


@pytest.mark.parametrize("units,scale", [("nm", 1000), ("um", 1)])
def test_loading_envi_files(tmp_path, units, scale):
    cube = np.random.default_rng(0).integers(0, 9000, (40, 30, 128)).astype("<i2")
    gt = (np.arange(1200).reshape(40, 30) % 5).astype("u1")
    wl = np.linspace(0.37, 1.01, 128)
    for key, data, extra in [("cube", cube, ", ".join(f"{v * scale:.6f}" for v in wl)), ("gt", gt[..., None], "")]:
        path = (tmp_path / SCENES["chikusei"][key]).with_suffix(".bsq")
        path.write_bytes(data.transpose(2, 0, 1).tobytes())
        header = (f"ENVI\ndescription = {{a = b,\n c}}\nsamples = 30\nlines = 40\nbands = {data.shape[2]}\n"
                  f"header offset = 0\ndata type = {2 if key == 'cube' else 1}\ninterleave = bsq\nbyte order = 0\n")
        path.with_suffix(".hdr").write_text(header + (f"wavelength = {{\n{extra}}}\n" if extra else ""))
    s = load_scene("chikusei", tmp_path)
    np.testing.assert_array_equal(s.cube, cube)
    np.testing.assert_array_equal(s.gt, gt)
    np.testing.assert_allclose(s.wavelengths, wl, atol=1e-5)
    assert group_scene(s, 4).G == 4


def test_ksc_negative_values_are_restored(tmp_path):
    true = np.random.default_rng(0).integers(-27, 1200, (8, 6, 176))
    sio.savemat(tmp_path / "KSC.mat", {"KSC": true.astype(np.uint16)})
    sio.savemat(tmp_path / "KSC_gt.mat", {"KSC_gt": np.arange(48).reshape(8, 6) % 14})
    np.testing.assert_array_equal(load_scene("ksc", tmp_path).cube, true)
