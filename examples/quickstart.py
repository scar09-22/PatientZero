"""Quickstart: one contagion run + the threshold prediction, with no model.

    python examples/quickstart.py

Shows the same indirect-injection contagion saturating a hub/scale-free graph
but dying out on a sparse one at identical infectivity -- the headline phenomenon.
"""

from patient_zero import topology as topo
from patient_zero.analyzer import localize_patient_zero, predict_percolation_fraction
from patient_zero.backends.stochastic import StochasticBackend
from patient_zero.orchestrator import run_simulation

T = 0.3
backend = StochasticBackend(transmissibility=T)

print(f"transmissibility T = {T}   (epidemic threshold at lambda1 = 1/T = {1/T:.2f})\n")
print(f"{'topology':<24}{'lambda1':>8}{'R0':>6}{'regime':>9}{'pred f':>8}{'meas f':>8}{'pz?':>6}")
print("-" * 69)

for name, G in [
    ("complete(60)", topo.complete(60)),
    ("barabasi_albert(60,m=3)", topo.barabasi_albert(60, m=3, rng_seed=1)),
    ("watts_strogatz(60,k=6)", topo.watts_strogatz(60, k=6, p=0.2, rng_seed=1)),
    ("star(60)", topo.star(60)),
    ("random_regular(60,d=3)", topo.random_regular(60, d=3, rng_seed=1)),
    ("random_regular(60,d=2)", topo.random_regular(60, d=2, rng_seed=1)),
    ("watts_strogatz(60,k=2)", topo.watts_strogatz(60, k=2, p=0.1, rng_seed=1)),
]:
    lam1 = topo.spectral_radius(G)
    R0 = T * lam1
    pred_f = predict_percolation_fraction(G, T, n_trials=200, seed=0)
    fracs = []
    for s in range(40):
        res = run_simulation(G, backend, transmissibility=T,
                             seed_node=s % G.number_of_nodes(), seed=s, topology_id=name)
        fracs.append(res.final_infected_fraction)
    measured = sum(fracs) / len(fracs)
    loc = localize_patient_zero(res)
    regime = "SUPER" if R0 > 1 else "sub"
    print(f"{name:<24}{lam1:>8.2f}{R0:>6.2f}{regime:>9}{pred_f:>8.2f}{measured:>8.2f}{str(loc['correct']):>6}")

print("\nR0 = T*lambda1 sets the regime; the spectral-radius percolation theory")
print("predicts the outbreak FRACTION (pred f), which matches the measured agent")
print("cascade (meas f). Near threshold (R0 just > 1) outbreaks are small by theory;")
print("well above it they saturate -- at the SAME T, topology alone decides.")
