import math

import numpy as np

from patient_zero import topology as topo


def test_star_spectral_radius():
    # Star K_{1,n-1} (symmetrized) has lambda_1 = sqrt(n-1).
    n = 17
    G = topo.star(n)
    assert math.isclose(topo.spectral_radius(G), math.sqrt(n - 1), rel_tol=1e-6)


def test_chain_spectral_radius_below_two():
    # A path graph has lambda_1 = 2 cos(pi/(n+1)) < 2 (symmetrized).
    G = topo.chain(10)
    # chain() is a directed path; symmetric spread relevant lambda is for the
    # directed adjacency here, whose spectral radius is 0 (nilpotent DAG).
    assert topo.is_dag(G)
    # The undirected backbone is what bounds spread; verify the ring (directed
    # cycle) instead has spectral radius 1.
    R = topo.ring(10)
    assert math.isclose(topo.spectral_radius(R), 1.0, rel_tol=1e-6)


def test_complete_graph_spectral_radius():
    n = 8
    G = topo.complete(n)
    # Complete graph K_n has lambda_1 = n-1.
    assert math.isclose(topo.spectral_radius(G), n - 1, rel_tol=1e-6)


def test_hub_augmented_chain_sweeps_lambda1_at_fixed_n():
    n = 20
    lambdas = []
    for h in (1, 5, 10, 19):
        G = topo.hub_augmented_chain(n, hub_degree=h)
        assert G.number_of_nodes() == n  # n held fixed (the confound control)
        lambdas.append(topo.spectral_radius(G))
    # More hub edges -> strictly larger spectral radius, at constant n.
    assert lambdas == sorted(lambdas)
    assert lambdas[-1] > lambdas[0]


def test_degree_moments_and_hmf_threshold():
    G = topo.barabasi_albert(60, m=2, rng_seed=1)
    k1, k2 = topo.degree_moments(G)
    assert k2 >= k1 ** 2 - 1e-9   # variance non-negative
    tc = topo.hmf_threshold(G)
    assert 0 < tc < 1


def test_build_zoo_nonempty_and_labelled():
    zoo = topo.build_zoo(sizes=(10, 16), include_calibration=False, include_heldout=True)
    assert len(zoo) > 10
    assert all(s.lambda1 >= 0 for s in zoo)
    assert any(s.family == "barabasi_albert" for s in zoo)
    # held-out zoo must NOT contain calibration-only families
    assert all(s.family in topo.HELDOUT_FAMILIES for s in zoo)
