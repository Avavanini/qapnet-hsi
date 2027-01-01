import io

import numpy as np
import pytest
import torch

from mqbandnet.s4l_fsc import (
    S4LFSC, JointNetwork, SpatialNetwork, SpectralNetwork, augment, load_pictures, random_crop_box, six_views, twist_loss,
)
from mqbandnet.published import audit_scene
from mqbandnet.scenes import synthetic_scene


def test_imagenet_weights_land_in_the_matching_layers(tmp_path):
    net = SpatialNetwork()
    state, fake = net.vgg.state_dict(), {}
    for i, k in enumerate(k for k in state if "num_batches" not in k):
        fake[f"features.{i}"] = torch.full_like(state[k], float(i))
    fake["features.99.weight"] = torch.zeros(512, 512, 3, 3)  # deeper layers are ignored
    torch.save(fake, tmp_path / "w.pth")
    net.load_imagenet(tmp_path / "w.pth")
    loaded = [v.flatten()[0].item() for k, v in net.vgg.state_dict().items() if "num_batches" not in k]
    assert loaded == list(range(42))


def test_network_sizes():
    assert SpatialNetwork()(torch.randn(2, 3, 33, 33)).shape == (2, 100)
    for bands in (103, 176, 200, 204):
        assert SpectralNetwork(bands)(torch.randn(2, bands)).shape == (2, 100)
    p = JointNetwork(103, 7)(torch.randn(4, 103, 33, 33), view=True)
    torch.testing.assert_close(p.sum(1), torch.ones(4))


def test_twist_loss_prefers_sharp_balanced_agreement():
    sharp = torch.eye(4) * 0.96 + 0.01
    assert twist_loss(sharp, sharp) < twist_loss(torch.full((4, 4), 0.25), torch.full((4, 4), 0.25))
    assert twist_loss(sharp, sharp) < twist_loss(sharp, sharp.roll(1, 0))


def test_views_and_crops():
    x = torch.arange(2 * 3 * 5 * 5.0).view(2, 3, 5, 5)
    v, kind = six_views(x)
    assert v.shape[0] == 12 and kind.tolist() == [i for i in range(6) for _ in range(2)]
    torch.testing.assert_close(v[4:6], x.flip(2).flip(3))  # label 2 is half a turn
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j, h, w = random_crop_box(33, 50, rng)
        assert 0 <= i <= 33 - h and 0 <= j <= 50 - w and h > 0 and w > 0
        assert augment(torch.randn(2, 4, 33, 33), rng).shape == (2, 4, 33, 33)


def write_pictures(folder, n_classes=8, each=5):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    Image = pytest.importorskip("PIL.Image")
    rng, rows = np.random.default_rng(0), []
    for i in range(n_classes * each):
        buffer = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (40 + i, 60, 3), dtype=np.uint8)).save(buffer, "PNG")
        rows.append({"image": {"bytes": buffer.getvalue(), "path": None}, "label": i % n_classes})
    pq.write_table(pa.Table.from_pylist(rows), folder / "train-00000-of-00001.parquet")


def test_whole_method_runs(tmp_path):
    write_pictures(tmp_path)
    pictures, labels = load_pictures(tmp_path)
    assert all(min(p.shape[:2]) == 33 for p in pictures) and len(labels) == 40
    again, _ = load_pictures(tmp_path)  # from the cache
    np.testing.assert_array_equal(pictures[7], again[7])
    torch.save({k: v for k, v in zip((f"features.{i}" for i in range(42)), (
        v for k, v in SpatialNetwork().vgg.state_dict().items() if "num_batches" not in k))}, tmp_path / "w.pth")
    method = S4LFSC(weights=str(tmp_path / "w.pth"), pictures=str(tmp_path), picture_episodes=1, spectral_episodes=2,
                    train_episodes=2, picture_batch=4, n_query=3, width=33)
    sources = [synthetic_scene("aviris", 0)]
    state = method.pretrain(sources, 5, 2, "cpu", np.random.default_rng(0), lambda *_: None)
    out = audit_scene(method, sources, state, synthetic_scene("rosis", 1, size=256, field=32), n_way=5, k_shot=2,
                      n_query=15, block=64, min_count=20, seed=0, n_episodes=2, device="cpu", log=lambda *_: None)
    assert len(out["random"]) == len(out["blocks"]) == 2 and len(state["spatial"]) == 1
