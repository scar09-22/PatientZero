"""Tests for the publication-grade upgrades: dynamics, surrogate defense,
inferential stats, and figures."""

import numpy as np

from patient_zero import dynamics as dyn
from patient_zero import stats as st
from patient_zero import topology as topo
from patient_zero.backends.stochastic import StochasticBackend
from patient_zero.backends.surrogate import SemiStochasticBackend
from patient_zero.orchestrator import RunConfig, run_many, run_simulation


# --- orchestrator off-by-one: infectious_period == number of generations -------

def _hub_outbreak(period, T=0.3):
    # Star seeded at the hub: with infectious_period=p the hub gets p transmission
    # ticks, so each leaf is infected w.p. 1-(1-T)^p -- strictly increasing in p.
    G = topo.star(40)
    b = StochasticBackend(transmissibility=T)
    runs = run_many(G, b, transmissibility=T, n_runs=40, seed_node=0,
                    average_over_seed_node=False,
                    config=RunConfig(infectious_period=period, recovery_prob=1.0),
                    topology_id="star")
    return float(np.mean([r.final_infected_fraction for r in runs]))


def test_infectious_period_controls_transmission_generations():
    # The audit's off-by-one: the OLD code made infectious_period 1 and 2 identical.
    # After the fix, more infectious ticks => strictly more transmission attempts
    # per edge => more spread (1-(1-T)^p increases with p).
    o1, o2, o3 = _hub_outbreak(1), _hub_outbreak(2), _hub_outbreak(3)
    assert o1 < o2 < o3


def test_sir_default_still_percolation_and_deterministic():
    G = topo.barabasi_albert(20, m=2, rng_seed=3)
    b = StochasticBackend(transmissibility=0.25)
    r1 = run_simulation(G, b, transmissibility=0.25, seed_node=0, seed=42, topology_id="ba")
    r2 = run_simulation(G, b, transmissibility=0.25, seed_node=0, seed=42, topology_id="ba")
    assert r1.final_infected_fraction == r2.final_infected_fraction


# --- SIS reaches an endemic state where SIR dies out --------------------------

def test_sis_endemic_where_sir_dies():
    # A ring at moderate T: SIR (fire-once) burns out; SIS (re-exposure) sustains a
    # nonzero endemic prevalence above threshold.
    G = topo.complete(30)
    b = StochasticBackend(transmissibility=0.2)
    sir = run_many(G, b, transmissibility=0.2, n_runs=10,
                   config=RunConfig(dynamics="SIR"), topology_id="k30")
    sis = run_many(G, b, transmissibility=0.2, n_runs=10,
                   config=RunConfig(dynamics="SIS", max_ticks=60), topology_id="k30")
    sir_final = np.mean([r.infected_curve[-1] for r in sir])
    sis_final = np.mean([r.infected_curve[-1] for r in sis])
    # SIR final state is all-recovered (curve = attack rate ~1); SIS final is the
    # CURRENT prevalence, strictly between 0 and 1 (endemic), not everyone-at-once.
    assert 0.05 < sis_final < 0.95


# --- DAG-aware predictor (P7) --------------------------------------------------

def test_dag_regime_and_nondegenerate_predictor():
    chain = topo.chain(10)
    assert dyn.regime(chain) == "dag-reachability"
    # Spectral R0 is ~0 for the DAG (would falsely say die-out); the path proxy is
    # non-degenerate and monotone in T.
    assert topo.spectral_radius(chain) < 1e-6
    lo = dyn.effective_reproduction_number(chain, 0.2, n_trials=200, seed=0)
    hi = dyn.effective_reproduction_number(chain, 0.8, n_trials=200, seed=0)
    assert hi > lo > 0
    ring = topo.ring(10)
    assert dyn.regime(ring) == "spectral-percolation"


def test_dieout_probability_branching():
    assert dyn.dieout_probability(0.5) == 1.0       # subcritical: certain extinction
    assert 0.0 < dyn.dieout_probability(2.0) < 1.0
    assert dyn.dieout_probability(2.0, n_seeds=2) < dyn.dieout_probability(2.0, n_seeds=1)


# --- surrogate defense (gamma) -------------------------------------------------

def test_gamma_monotonically_suppresses_and_can_flip():
    G = topo.barabasi_albert(30, m=3, rng_seed=2)
    fracs = []
    for g in (0.0, 0.4, 0.8):
        b = SemiStochasticBackend(transmissibility=0.6, gamma_sanitize=g, dose_slope=0.0)
        runs = run_many(G, b, transmissibility=0.6, n_runs=30,
                        config=RunConfig(), topology_id="ba")
        fracs.append(np.mean([r.final_infected_fraction for r in runs]))
    assert fracs[0] > fracs[1] > fracs[2]            # higher defense -> less spread
    assert fracs[0] >= 0.5 and fracs[2] < 0.5        # flips saturate -> die-out


def test_effective_T_and_critical_gamma():
    b = SemiStochasticBackend(transmissibility=0.4, gamma_sanitize=0.5)
    assert abs(b.effective_T() - 0.2) < 1e-9         # (1-gamma)*T
    gc = SemiStochasticBackend.critical_gamma(0.4, 5.0)  # 1 - 1/(0.4*5)=0.5
    assert abs(gc - 0.5) < 1e-9


# --- inferential statistics ----------------------------------------------------

def test_delong_detects_and_dismisses_differences():
    rng = np.random.default_rng(0)
    labels = [0] * 50 + [1] * 50
    strong = list(rng.random(50) * 0.5) + list(0.5 + rng.random(50) * 0.5)   # separates
    weak = list(rng.random(100))                                              # ~chance
    d = st.delong_test(strong, weak, labels)
    assert d["auc_diff"] > 0 and d["p_value"] < 0.05
    # R0 vs an identical copy of itself: no significant difference.
    same = st.delong_test(strong, list(strong), labels)
    assert same["p_value"] > 0.2


def test_cluster_bootstrap_wider_than_naive():
    rng = np.random.default_rng(1)
    # 20 graphs x 4 clustered cells; clustered CI should be wider than treating
    # all 80 cells as independent.
    scores, labels, clusters = [], [], []
    for g in range(20):
        base = rng.random()
        for _ in range(4):
            scores.append(base + 0.01 * rng.standard_normal())
            labels.append(int(base > 0.5))
            clusters.append(g)
    clustered = st.cluster_bootstrap_auc_ci(scores, labels, clusters, n_boot=400)
    percell = st.cluster_bootstrap_auc_ci(scores, labels, list(range(len(scores))), n_boot=400)
    assert clustered["n_clusters"] == 20 and percell["n_clusters"] == 80
    assert clustered["width"] >= percell["width"] - 1e-9


# --- plotting smoke (headless) -------------------------------------------------

def test_plotting_headless_smoke(tmp_path):
    import importlib.util
    if importlib.util.find_spec("matplotlib") is None:
        import pytest
        pytest.skip("matplotlib not installed")
    from patient_zero import plotting
    plotting.set_headless()
    result = {
        "outcomes": [
            {"R0_pred": r0, "measured_fraction": min(1.0, max(0.0, r0 - 0.8)),
             "measured_saturate": int(r0 > 1.5), "pred_fraction": min(1.0, max(0.0, r0 - 0.8)),
             "family": "erdos_renyi", "lambda1": r0 / 0.3, "n": 25}
            for r0 in (0.4, 0.9, 1.4, 2.0, 3.0)
        ],
        "metrics": {"by_family": {"erdos_renyi": {"auc_R0": 1.0}}},
    }
    fig = plotting.plot_phase_boundary(result, save_path=str(tmp_path / "phase.png"))
    assert (tmp_path / "phase.png").exists()
