import numpy as np
import pytest

from mqbandnet.stats import episode_metrics, holm, mean_ci, paired_p


def test_metrics_on_a_hand_worked_example():
    pred = np.array([[0, 0, 0, 1], [1, 1, 0, 0]])  # confusion [[3, 1], [2, 2]]
    # observed agreement 5/8, chance (5*4 + 3*4)/64 = 1/2, kappa = (5/8 - 1/2) / (1/2)
    np.testing.assert_allclose(episode_metrics(pred), [62.5, 62.5, 25.0])
    np.testing.assert_allclose(episode_metrics(np.array([[0, 0], [1, 1]])), [100, 100, 100])


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_test_and_interval():
    a = np.arange(50.0)
    assert paired_p(a, a) == 1 and paired_p(a, a + 1) < 1e-6
    m, ci = mean_ci(a)
    assert m == 24.5 and ci == pytest.approx(1.96 * a.std(ddof=1) / 50**0.5)
