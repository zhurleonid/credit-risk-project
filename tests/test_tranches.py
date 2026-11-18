import numpy as np
import pytest

from crt import features, scenarios
from crt.deal import TRANCHES
from crt.tranches import distribution_table, tranche_loss


def test_tranche_loss_formula():
    # B-2 covers 0.10%-0.60% of the pool.
    assert tranche_loss(0.05, 0.10, 0.60) == 0
    assert tranche_loss(0.35, 0.10, 0.60) == pytest.approx(0.5)
    assert tranche_loss(2.00, 0.10, 0.60) == 1


def test_tranches_tile_the_pool():
    # Tranche losses in dollars must add up to the pool loss.
    for L in (0.0, 0.07, 0.9, 3.5, 12.0):
        total = sum(tranche_loss(L, t.attach, t.detach) * (t.detach - t.attach) for t in TRANCHES)
        assert total == pytest.approx(L)


def test_distribution_table():
    t = distribution_table([0.05, 0.35, 0.35, 2.0]).set_index("tranche")
    assert t.loc["B-2", "expected_loss_%"] == pytest.approx(50.0)
    assert t.loc["B-2", "prob_any_loss_%"] == 75.0
    assert t.loc["B-2", "prob_wiped_out_%"] == 25.0
    assert t.loc["A-H", "expected_loss_%"] == 0


def test_deterministic_scenarios():
    s = scenarios.deterministic(120)
    G, dU, dR = s["severe_hpi-20%_unemp+4pt"]
    assert G[23] == pytest.approx(0.80) and G.min() == pytest.approx(0.80)
    assert dU.max() == pytest.approx(4.0) and dU[-1] == pytest.approx(0.0)
    assert s["rates_+200bp"][2][0] == 2.0
    assert s["baseline"][0][11] == pytest.approx(1.03)


def test_hinge_segments_add_up():
    x = np.array([10.0, 85.0, 130.0, 500.0])
    cols = features.hinge(x, [80, 100, 120], 20, 200)
    assert np.sum(cols, axis=0) == pytest.approx(np.clip(x, 20, 200) - 20)


def test_probabilities_sum_below_one():
    X = np.random.default_rng(0).normal(size=(50, 4))
    p = features.probabilities(X, np.array([[0.1, 0.2, -0.3, 0.0], [-2.0, 0.5, 0.1, 0.3]]))
    assert p.shape == (50, 2) and (p > 0).all() and (p.sum(axis=1) < 1).all()
