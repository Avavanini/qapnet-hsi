import json

import numpy as np
import pytest

from mqbandnet.__main__ import main, read_config
from mqbandnet.experiments import METHODS, Config, Workspace, load_model

SMALL = ["--set", "train_scenes=['synthetic:aviris:0']", "--set", "test_scenes=['synthetic:rosis:5']",
         "--set", "G=8", "--set", "k=3", "--set", "min_count=20", "--set", "train_episodes=2",
         "--set", "test_episodes=4", "--set", "device=cpu", "--set",
         "m3bs={w: 9, epochs: 1, batch: 8, pool: 40, teacher_steps: 1, particles: 2, swarm_iterations: 1, "
         "fitness_steps: 1}"]


def test_every_command_runs_end_to_end(tmp_path):
    """Trains on one sensor and tests on another with a different band count."""
    common = [*SMALL, "--set", f"out_dir={tmp_path.as_posix()}"]
    methods = [m for m in METHODS if m != "all_bands"]
    main(["compare", *common, "--set", f"methods={methods}"])
    result = json.loads((tmp_path / "compare.json").read_text(encoding="utf-8"))
    assert {r["method"] for r in result["accuracy"]} == set(methods)
    assert len(result["qubo_minus_other"]) == len(methods) - 1
    model = str(tmp_path / "qubo.pt")
    main(["interpret", *common, "--model", model])
    main(["audit", *common])
    main(["solvers", *common, "--model", model, "--episodes", "2"])
    table = json.loads((tmp_path / "solver_map_G8.json").read_text(encoding="utf-8"))["map"]
    assert all(row["r"] <= 1 + 1e-9 for row in table)
    assert all(row["r"] == pytest.approx(1) for row in table if row["solver"] == "exact")
    assert load_model(model, "cpu").cfg.k == 3
    main(["qaoa", *common, "--model", model, "--episodes", "2", "--shots", "50", "--trajectories", "5"])
    variants = json.loads((tmp_path / "qaoa_study.json").read_text(encoding="utf-8"))["variants"]
    assert len(variants) == 4 and all(0 < v["valid_fraction"] <= 1 and v["cnots"] > 0 for v in variants)


def test_transfer_scores_both_models_and_refuses_leaks(tmp_path):
    common = [*SMALL, "--set", f"out_dir={tmp_path.as_posix()}", "--set", "methods=[qubo, fixed]"]
    main(["transfer", *common, "--set", "in_sensor_scenes=['synthetic:rosis:1']"])
    result = json.loads((tmp_path / "transfer.json").read_text(encoding="utf-8"))
    assert len(result["transfer"]) == 2 and len(result["adaptive_over_fixed"]) == 1
    for row in result["transfer"]:
        assert row["drop"][0] == pytest.approx(row["OA_in_sensor"][0] - row["OA_cross"][0])
    with pytest.raises(ValueError, match="must not be used"):
        main(["transfer", *common, "--set", "in_sensor_scenes=['synthetic:rosis:5']"])


def test_fixed_subset_uses_no_target_labels():
    ws = Workspace(Config(train_scenes=["synthetic:aviris:0"], test_scenes=["synthetic:rosis:5"], G=8, k=3))
    a = ws.fixed_subset("synthetic:rosis:5")
    ws.grouped("synthetic:rosis:5").gt[:] = np.random.default_rng(0).integers(0, 3, (128, 128))
    np.testing.assert_array_equal(a, ws.fixed_subset("synthetic:rosis:5"))
    assert a.sum() == 3


def test_config_rejects_unknown_names():
    with pytest.raises(SystemExit):
        read_config(None, ["typo=1"])
    with pytest.raises(ValueError):
        read_config(None, ["methods=[typo]"])
