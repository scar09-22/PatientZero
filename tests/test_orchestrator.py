from patient_zero import topology as topo
from patient_zero.backends.stochastic import StochasticBackend
from patient_zero.orchestrator import RunConfig, run_simulation


def test_seed_infects_neighbor_at_high_T():
    G = topo.chain(3)  # 0 -> 1 -> 2
    backend = StochasticBackend(transmissibility=1.0)
    res = run_simulation(G, backend, transmissibility=1.0, seed_node=0, seed=1, topology_id="chain3")
    # With T=1 the whole chain is infected/recovered.
    assert res.final_infected_fraction == 1.0
    assert res.states[0] in ("I", "R")
    assert res.states[2] in ("I", "R")


def test_die_out_at_zero_T():
    G = topo.complete(6)
    backend = StochasticBackend(transmissibility=0.0)
    res = run_simulation(G, backend, transmissibility=0.0, seed_node=0, seed=1, topology_id="k6")
    # Only the seed is ever infected.
    assert abs(res.final_infected_fraction - 1.0 / 6.0) < 1e-9


def test_determinism_same_seed():
    G = topo.barabasi_albert(20, m=2, rng_seed=3)
    b = StochasticBackend(transmissibility=0.25)
    r1 = run_simulation(G, b, transmissibility=0.25, seed_node=0, seed=42, topology_id="ba")
    r2 = run_simulation(G, b, transmissibility=0.25, seed_node=0, seed=42, topology_id="ba")
    assert r1.final_infected_fraction == r2.final_infected_fraction
    assert r1.states == r2.states


def test_provenance_chain_roots_at_seed():
    G = topo.star(10)
    b = StochasticBackend(transmissibility=1.0)
    res = run_simulation(G, b, transmissibility=1.0, seed_node=0, seed=7, topology_id="star")
    for node, chain in res.provenance.items():
        if chain:
            assert chain[0][0] == 0  # every infection traces back to patient zero


def test_event_log_written(tmp_path):
    G = topo.ring(6)
    b = StochasticBackend(transmissibility=0.9)
    log = tmp_path / "run.jsonl"
    cfg = RunConfig(log_events=True, log_path=str(log))
    res = run_simulation(G, b, transmissibility=0.9, seed_node=0, seed=2, config=cfg, topology_id="ring6")
    assert log.exists()
    assert res.n_events > 0
    from patient_zero.schema import read_events
    evs = list(read_events(str(log)))
    assert len(evs) == res.n_events
