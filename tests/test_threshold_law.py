"""The core scientific validation (SRS section 10 acceptance test).

With the stochastic backend the simulation engine IS bond percolation with a
known transmissibility, so the analyzer + experiment harness must recover the
R0 = T*lambda_1 threshold: spectral radius ranks topologies by saturation better
than agent-count / density / max-degree, and the empirical die-out -> saturate
crossing sits near R0 = 1. Passing this proves the whole pipeline is correct
BEFORE any LLM is attached; the LLM backends then measure whether real agents
obey the same law.
"""

import numpy as np

from patient_zero import experiment as exp
from patient_zero import topology as topo
from patient_zero.backends.stochastic import StochasticBackend
from patient_zero.orchestrator import RunConfig, run_many


def _mean_outbreak(G, T, n_runs=40, base_seed=0):
    b = StochasticBackend(transmissibility=T)
    runs = run_many(G, b, transmissibility=T, n_runs=n_runs, base_seed=base_seed,
                    config=RunConfig(), topology_id="sweep")
    return float(np.mean([r.final_infected_fraction for r in runs]))


def test_high_lambda1_saturates_more_than_low_at_matched_T():
    T = 0.2
    dense = topo.complete(30)            # lambda_1 = 29  -> R0 = 5.8 >> 1
    sparse = topo.random_regular(30, d=2, rng_seed=1)  # lambda_1 ~ 2 -> R0 = 0.4 < 1
    assert topo.spectral_radius(dense) > topo.spectral_radius(sparse)
    out_dense = _mean_outbreak(dense, T)
    out_sparse = _mean_outbreak(sparse, T)
    assert out_dense > out_sparse + 0.2   # clear separation predicted by lambda_1


def test_empirical_crossing_near_R0_equals_one():
    # Random 3-regular graph: bond-percolation threshold T_c = 1/(d-1) = 0.5,
    # spectral 1/lambda_1 ~ 0.33. The measured 50% crossing must land in that band.
    G = topo.random_regular(200, d=3, rng_seed=5)
    lam1 = topo.spectral_radius(G)
    Ts = np.linspace(0.1, 0.9, 9)
    outbreaks = [_mean_outbreak(G, float(T), n_runs=30) for T in Ts]
    # Monotone increasing in T.
    assert outbreaks[-1] > outbreaks[0] + 0.3
    # Find the first T where outbreak crosses 50%.
    crossing_T = next((float(T) for T, o in zip(Ts, outbreaks) if o >= 0.5), None)
    assert crossing_T is not None
    # Crossing brackets the QMF (1/lambda_1) and HMF (1/(d-1)) predictions.
    assert (1.0 / lam1) - 0.15 <= crossing_T <= (1.0 / (3 - 1)) + 0.25


def test_decisive_experiment_passes_acceptance_with_stochastic_engine():
    backend = StochasticBackend()
    # Default multi-level T sweep: this is what gives R0 the power to significantly
    # beat the T-aware T*max_degree baseline and destroys the T-blind ones.
    result = exp.run_decisive_experiment(
        backend, sizes=(16, 25, 40), n_runs_per_graph=18, dyad_trials=250, config=RunConfig(),
    )
    m = result.metrics
    # Strong ordinal predictor that beats the meaningful (T-blind + T*max_degree)
    # baselines; tying T*<k> on a near-homogeneous mixed zoo is EXPECTED (QMF
    # reduces to HMF there) and is not required -- the lambda_1-specific advantage
    # is carried by test_spectral_isolation below.
    assert m["n_cells_cyclic"] >= 30
    assert 0 < m["n_saturate"] < m["n_cells_cyclic"]   # the zoo straddles the threshold
    assert m["auc_R0_spectral"] >= 0.85
    assert m["significantly_beats_meaningful_baselines"]
    assert m["passes_acceptance"]
    # Each stochastic level is recovered on the dyad ~ its configured value.
    for level, T_hat in result.level_T_hats.items():
        assert abs(T_hat - level) < 0.12


def test_spectral_isolation_isolates_leading_eigenvalue():
    # The decisive lambda_1-specific evidence: at FIXED <k> and |E|, outbreak must
    # still track lambda_1 -- which mean degree / density cannot explain.
    r = exp.run_spectral_isolation_experiment(n=60, mean_degree=4.0, steps=9, T=0.3, n_runs=40)
    assert r["edge_count_spread"] == 0           # |E| held fixed
    assert r["mean_degree_spread"] < 1e-9        # <k> held fixed
    assert r["lambda1_range"][1] > r["lambda1_range"][0] + 2.0
    assert r["spearman_lambda1_vs_outbreak"] >= 0.8
    assert r["spectral_isolated"]


def test_recovery_creates_the_threshold():
    # The wedge over ClawWorm: with no recovery (SI) sub-threshold graphs saturate;
    # with recovery (SIR) they die out.
    rc = exp.run_recovery_contrast(sizes=(25,), T=0.22, n_runs_per_graph=20)
    assert rc["SI"]["subcritical_saturate_rate"] > rc["SIR"]["subcritical_saturate_rate"] + 0.25
    assert rc["recovery_creates_threshold"]
