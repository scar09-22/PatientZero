import numpy as np

from patient_zero import analyzer as anz
from patient_zero import topology as topo
from patient_zero.backends.stochastic import StochasticBackend
from patient_zero.orchestrator import RunConfig, run_simulation


def test_estimate_T_dyad_recovers_configured_T():
    b = StochasticBackend()
    est = anz.estimate_T_dyad(b, transmissibility=0.4, n_trials=600, config=RunConfig())
    assert est.ci_low <= 0.4 <= est.ci_high
    assert abs(est.T_hat - 0.4) < 0.08


def test_roc_auc_perfect_and_reversed():
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    assert anz.roc_auc(scores, labels) == 1.0
    assert anz.roc_auc(scores, [1, 1, 0, 0]) == 0.0


def test_percolation_fraction_bounds():
    G = topo.complete(12)
    assert abs(anz.predict_percolation_fraction(G, 0.0, n_trials=50) - 1 / 12) < 1e-6
    assert anz.predict_percolation_fraction(G, 1.0, n_trials=50) > 0.99


def test_patient_zero_localization_correct():
    G = topo.star(12)
    b = StochasticBackend(transmissibility=1.0)
    res = run_simulation(G, b, transmissibility=1.0, seed_node=3, seed=1, topology_id="star")
    loc = anz.localize_patient_zero(res)
    assert loc["true"] == 3
    assert loc["correct"] is True


def test_r_squared_perfect():
    y = [0.1, 0.5, 0.9]
    assert abs(anz.r_squared(y, y) - 1.0) < 1e-9
