from patient_zero import topology as topo
from patient_zero.hardening import harden_topology


def test_hardening_reduces_R0_below_target():
    G = topo.barabasi_albert(30, m=3, rng_seed=2)
    T = 0.3
    res = harden_topology(G, T, target_R0=1.0)
    assert res.R0_before > 1.0          # scale-free graph starts super-critical
    assert res.R0_after < res.R0_before
    assert res.certified_subcritical    # driven below threshold
    assert len(res.removed_edges) > 0


def test_hardening_trajectory_monotone_nonincreasing():
    G = topo.complete(12)
    res = harden_topology(G, 0.2, target_R0=1.0)
    traj = res.lambda1_trajectory
    for a, b in zip(traj, traj[1:]):
        assert b <= a + 1e-9            # each removal does not increase lambda_1


def test_hardening_utility_cost_reported():
    G = topo.watts_strogatz(30, k=6, p=0.2, rng_seed=4)
    res = harden_topology(G, 0.3, target_R0=1.0)
    assert 0.0 <= res.utility_cost <= 1.0
    assert res.n_edges_before == G.number_of_edges()
