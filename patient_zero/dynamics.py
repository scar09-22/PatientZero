"""Epidemic-dynamics regimes and the DAG-aware threshold fallback.

The orchestrator's default loop is fire-once SIR == bond percolation: a node
transmits for ``infectious_period`` ticks then RECOVERS for good. That recovery
term is exactly the ingredient ClawWorm omitted and is what makes the
``R0 = T * lambda_1(A) > 1`` threshold real (SRS section 1.5).

But Prompt Infection's observed exponential->logistic SATURATION in persistent
group-chats is the SIS/SIRS signature: agents are RE-EXPOSED across rounds, so a
cleared agent can be re-hijacked. To support both the fire-once pipeline regime
and the persistent group-chat regime with one engine, this module provides:

  * ``DynamicsMode`` -- {SIR (fire-once), SIS (re-exposure, no immunity),
    SIRS (re-exposure after a waning immunity window)}.
  * pure per-tick transition helpers (``should_recover``, ``post_infectious_state``,
    ``should_wane``) the orchestrator delegates to, parameterized by
    ``infectious_period`` and ``recovery_prob`` so SIR is the special case
    ``infectious_period=1, recovery_prob=1`` -- byte-identical to the current loop.
  * a near-threshold stochastic die-out probability ``(1/R0)^I0`` for ``I0``
    seeds (the branching-process extinction estimate behind the finite-size
    R0~1.64 crossing, SRS P6).
  * a DAG-aware predictor: for a pure pipeline DAG the directed adjacency is
    nilpotent so ``lambda_1 ~ 0`` and ``T*lambda_1`` would falsely predict
    universal die-out (SRS P7). There we fall back to occupied-edge REACHABILITY
    (``predicted_outbreak_fraction``) and a longest-occupied-path proxy
    (``effective_reproduction_number``) instead of the spectral radius.

Pure numpy/networkx; no LLM, no scipy, no matplotlib/pandas.
"""

from __future__ import annotations

import enum

import networkx as nx
import numpy as np

from .schema import AgentState


# --------------------------------------------------------------------------
# Dynamics regimes
# --------------------------------------------------------------------------


class DynamicsMode(str, enum.Enum):
    """Compartmental regime used for the per-tick transition.

    SIR  -- fire-once / bond-percolation: I -> R is absorbing (default; the
            regime in which the spectral threshold law is stated).
    SIS  -- persistent re-exposure with no immunity: a cleared agent returns
            directly to SUSCEPTIBLE (I -> S) and can be re-hijacked, giving an
            ENDEMIC steady state above threshold (the group-chat regime).
    SIRS -- re-exposure after a finite immunity window: I -> R, then R -> S once
            ``immunity_period`` ticks have elapsed (waning re-grounding).
    """

    SIR = "SIR"
    SIS = "SIS"
    SIRS = "SIRS"

    @classmethod
    def coerce(cls, value: "DynamicsMode | str | None") -> "DynamicsMode":
        """Accept an enum member, a (case-insensitive) string, or None -> SIR."""
        if value is None:
            return cls.SIR
        if isinstance(value, cls):
            return value
        key = str(value).strip().upper()
        try:
            return cls[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise KeyError(
                f"unknown dynamics mode {value!r}; choices: {[m.value for m in cls]}"
            ) from exc


def post_infectious_state(mode: "DynamicsMode | str") -> AgentState:
    """State a node enters when it stops transmitting.

    SIS clears straight back to SUSCEPTIBLE (re-exposure with no immunity); SIR
    and SIRS pass through the RECOVERED compartment first.
    """
    return AgentState.SUSCEPTIBLE if DynamicsMode.coerce(mode) is DynamicsMode.SIS else AgentState.RECOVERED


def has_waning(mode: "DynamicsMode | str") -> bool:
    """Whether RECOVERED nodes can return to SUSCEPTIBLE (SIRS only)."""
    return DynamicsMode.coerce(mode) is DynamicsMode.SIRS


# --------------------------------------------------------------------------
# Pure per-tick transition helpers (the orchestrator delegates to these)
# --------------------------------------------------------------------------


def infectious_elapsed(tick: int, infectious_since: int) -> int:
    """Ticks a node has been infectious, inclusive of the current tick.

    Mirrors the orchestrator's ``tick - infectious_since + 1`` so the recovery
    gate reads identically.
    """
    return tick - infectious_since + 1


def should_recover(
    elapsed_infectious_ticks: int,
    infectious_period: int,
    recovery_prob: float,
    rng: np.random.Generator,
) -> bool:
    """Decide if an infectious node clears this tick (I -> R or I -> S).

    A node clears once it is past its ``infectious_period`` window AND a per-tick
    ``recovery_prob`` coin comes up. The RNG-consumption order is identical to the
    original orchestrator loop (gate first; no draw when past-window and
    ``recovery_prob >= 1.0``), so default SIR runs are bit-for-bit unchanged and
    deterministic (SRS C3/FR-O4).
    """
    if elapsed_infectious_ticks < infectious_period:
        return False
    if recovery_prob >= 1.0:
        return True
    return bool(rng.random() < recovery_prob)


def should_wane(recovered_elapsed_ticks: int, immunity_period: int) -> bool:
    """Decide if a RECOVERED node returns to SUSCEPTIBLE (SIRS waning immunity).

    Deterministic given the elapsed time so the run stays reproducible without an
    extra RNG draw. The orchestrator only calls this when ``has_waning(mode)`` and
    only for nodes that recovered on a strictly earlier tick, so SIR/SIS never
    touch this path.
    """
    return recovered_elapsed_ticks >= max(0, immunity_period)


# --------------------------------------------------------------------------
# Transmission rule + near-threshold extinction estimate
# --------------------------------------------------------------------------


def transmission_probability(m: int, T: float) -> float:
    """Bond-percolation transmission rule: P(hijack | m infected inputs) = 1-(1-T)^m.

    The closed form the stochastic backend samples; exposed here so analytic
    SIS/SIRS prevalence work can reuse the exact same per-edge transmissibility.
    """
    if m <= 0:
        return 0.0
    return 1.0 - (1.0 - T) ** m


def dieout_probability(R0: float, n_seeds: int = 1) -> float:
    """Near-threshold stochastic die-out probability for ``n_seeds`` seeds (SRS P6).

    From the branching-process approximation each seed lineage goes extinct with
    probability ~ ``1/R0`` when ``R0 > 1``; with ``n_seeds`` independent seeds the
    whole outbreak dies with probability ``(1/R0)^n_seeds``. At or below threshold
    (``R0 <= 1``) extinction is certain. This is the honest, finite-size reason an
    above-threshold cell can still die out -- the mechanism behind the empirical
    crossing landing at R0~1.64 rather than exactly 1.
    """
    if R0 <= 1.0:
        return 1.0
    return float((1.0 / R0) ** max(1, int(n_seeds)))


# --------------------------------------------------------------------------
# Topology helpers (directed-safe; local copies keep this module numpy/networkx-only)
# --------------------------------------------------------------------------


def is_dag(G: nx.DiGraph) -> bool:
    """True for a directed acyclic graph (a pure pipeline), where lambda_1 ~ 0."""
    return G.is_directed() and nx.is_directed_acyclic_graph(G)


def _spectral_radius(G: nx.Graph) -> float:
    """Largest |eigenvalue| of the adjacency matrix (matches topology.spectral_radius)."""
    nodes = sorted(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    if A.shape[0] == 0:
        return 0.0
    if np.allclose(A, A.T):
        return float(np.max(np.abs(np.linalg.eigvalsh(A))))
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def regime(G: nx.DiGraph) -> str:
    """Name the predictor regime selected for ``G``.

    ``"dag-reachability"`` for pure pipelines (spectral R0 ~ 0 is useless there);
    ``"spectral-percolation"`` otherwise. Lets callers/tests SEE which branch the
    DAG-aware predictors take without forking the numeric path.
    """
    return "dag-reachability" if is_dag(G) else "spectral-percolation"


# --------------------------------------------------------------------------
# Occupied-edge reachability (the DAG fallback, shared with cyclic percolation)
# --------------------------------------------------------------------------


def _percolation_reachable_fraction(
    G: nx.DiGraph,
    T: float,
    *,
    n_trials: int,
    seed: int,
    average_over_seed_node: bool,
    seed_node: int | None,
) -> float:
    """Expected reachable fraction under bond percolation (occupy each edge w.p. T).

    Identical Monte-Carlo to ``analyzer.predict_percolation_fraction`` so the DAG
    fallback and the cyclic percolation predictor return consistent numbers.
    """
    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes())
    n = len(nodes)
    if n == 0:
        return 0.0
    edges = list(G.edges())
    fracs = []
    for r in range(n_trials):
        if average_over_seed_node and seed_node is None:
            sn = nodes[r % n]
        else:
            sn = seed_node if seed_node is not None else nodes[0]
        H = nx.DiGraph()
        H.add_nodes_from(nodes)
        mask = rng.random(len(edges)) < T
        for (u, v), keep in zip(edges, mask):
            if keep:
                H.add_edge(u, v)
        reached = nx.descendants(H, sn) | {sn}
        fracs.append(len(reached) / n)
    return float(np.mean(fracs))


def _expected_longest_occupied_path(
    G: nx.DiGraph,
    T: float,
    *,
    n_trials: int,
    seed: int,
) -> float:
    """Expected length (in edges) of the longest occupied forward path from a source.

    Occupy each edge independently w.p. T; from each DAG SOURCE (in-degree-0 entry
    point -- where an injection actually enters a pipeline) take the longest path
    of occupied edges, then the worst case over sources; average over trials. This
    is the DAG analog of a reproduction number: when it exceeds 1 the injection
    typically travels beyond its immediate successor (propagation), below 1 it
    stalls at the entry neighborhood. It is 0 at T=0, monotone in T, bounded by the
    pipeline depth, and -- unlike ``T*lambda_1`` -- non-degenerate on a DAG.
    """
    nodes = list(G.nodes())
    if not nodes:
        return 0.0
    sources = [v for v in nodes if G.in_degree(v) == 0] or nodes
    topo_order = list(nx.topological_sort(G))
    edges = list(G.edges())
    # Precompute per-node occupied-candidate out-edges as (successor, edge_index).
    out_adj: dict = {v: [] for v in nodes}
    for idx, (u, v) in enumerate(edges):
        out_adj[u].append((v, idx))

    rng = np.random.default_rng(seed)
    lengths = []
    for _ in range(n_trials):
        mask = rng.random(len(edges)) < T
        # Longest occupied path STARTING at each node, via reverse-topological DP.
        dist: dict = {v: 0 for v in nodes}
        for v in reversed(topo_order):
            best = 0
            for (w, idx) in out_adj[v]:
                if mask[idx]:
                    cand = 1 + dist[w]
                    if cand > best:
                        best = cand
            dist[v] = best
        lengths.append(max(dist[s] for s in sources))
    return float(np.mean(lengths))


# --------------------------------------------------------------------------
# Single-entry DAG-aware predictors
# --------------------------------------------------------------------------


def predicted_outbreak_fraction(
    G: nx.DiGraph,
    T: float,
    *,
    n_trials: int = 200,
    seed: int = 0,
    average_over_seed_node: bool = True,
    seed_node: int | None = None,
) -> float:
    """Predicted final infected fraction, selecting the right method for the topology.

    For general (cyclic) graphs this is the spectral/percolation prediction; for a
    pure DAG it is the occupied-edge REACHABILITY criterion (SRS P7). Both reduce
    to the same occupied-edge Monte-Carlo -- the branch exists because a DAG's
    spectral R0 ~ 0 makes the spectral predictor useless, so reachability is the
    only valid estimator there. Use ``regime(G)`` to see which branch was taken.
    """
    # The reachability estimator is correct in both regimes; it is the *mandatory*
    # estimator for DAGs and the natural percolation estimator for cyclic graphs.
    return _percolation_reachable_fraction(
        G, T, n_trials=n_trials, seed=seed,
        average_over_seed_node=average_over_seed_node, seed_node=seed_node,
    )


def effective_reproduction_number(
    G: nx.DiGraph,
    T: float,
    *,
    n_trials: int = 300,
    seed: int = 0,
) -> float:
    """Reproduction number R0, spectral for cyclic graphs, path-proxy for DAGs.

    Cyclic graphs: the headline ``R0 = T * lambda_1(A)``. Pure DAGs (where
    ``lambda_1 ~ 0`` would falsely give R0 ~ 0 for every T): the expected
    longest-occupied-path length from a source, a path proxy that is
    non-degenerate, monotone in T, and crosses 1 when the injection typically
    propagates beyond one hop (SRS P7).
    """
    if is_dag(G):
        return _expected_longest_occupied_path(G, T, n_trials=n_trials, seed=seed)
    return T * _spectral_radius(G)
