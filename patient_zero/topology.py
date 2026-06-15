"""Topology zoo and spectral quantities for the contact graph.

The contact graph G=(V,E) is the information-flow topology: a directed edge
i->j means a message authored/forwarded by agent i enters agent j's context.
Everything topological -- the spectral radius lambda_1(A) and the degree
moments <k>, <k^2> -- is computed EXACTLY from the graph and is never fitted.
Only the per-edge transmissibility T is measured empirically. The whole claim
is that the threshold lambda_c = 1/lambda_1(A) is fixed by topology.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np

# --------------------------------------------------------------------------
# Spectral quantities
# --------------------------------------------------------------------------


def adjacency(G: nx.DiGraph) -> np.ndarray:
    nodes = sorted(G.nodes())
    return nx.to_numpy_array(G, nodelist=nodes, dtype=float)


def spectral_radius(G: nx.Graph) -> float:
    """Largest eigenvalue magnitude of the adjacency matrix (directed-safe).

    For a directed/non-symmetric A the spectral radius (max |eigenvalue|) is the
    quenched-mean-field epidemic-threshold scalar (SRS FR-T2, P7). For pure DAGs
    lambda_1 can be ~0; callers should fall back to a reachability criterion
    there (see ``is_dag`` / ``mean_reachable_depth``).
    """
    A = adjacency(G)
    if A.shape[0] == 0:
        return 0.0
    # Symmetric -> use the faster/again-stable Hermitian path.
    if np.allclose(A, A.T):
        vals = np.linalg.eigvalsh(A)
        return float(np.max(np.abs(vals)))
    vals = np.linalg.eigvals(A)
    return float(np.max(np.abs(vals)))


def degree_moments(G: nx.DiGraph) -> tuple[float, float]:
    """Return (<k>, <k^2>) using out-degree for directed graphs."""
    if G.number_of_nodes() == 0:
        return 0.0, 0.0
    if G.is_directed():
        degs = np.array([d for _, d in G.out_degree()], dtype=float)
    else:
        degs = np.array([d for _, d in G.degree()], dtype=float)
    return float(degs.mean()), float((degs ** 2).mean())


def hmf_threshold(G: nx.DiGraph) -> float:
    """Heterogeneous-mean-field critical transmissibility T_c = <k>/(<k^2>-<k>).

    For SIR on a configuration-model graph this is the percolation threshold;
    heterogeneity (hubs) inflates <k^2> and lowers T_c, so scale-free graphs
    saturate at lower infectivity. Returns +inf when the denominator vanishes
    (e.g. regular graphs with no variance handled by the spectral law instead).
    """
    k1, k2 = degree_moments(G)
    denom = k2 - k1
    if denom <= 1e-12:
        return float("inf")
    return k1 / denom


def predicted_R0(G: nx.DiGraph, T: float) -> float:
    """The headline reproduction number R0 = T * lambda_1(A)."""
    return T * spectral_radius(G)


def is_dag(G: nx.DiGraph) -> bool:
    return G.is_directed() and nx.is_directed_acyclic_graph(G)


def mean_reachable_depth(G: nx.DiGraph, source: int) -> float:
    """Mean shortest-path depth reachable from ``source`` (DAG fallback, P7)."""
    lengths = nx.single_source_shortest_path_length(G, source)
    if len(lengths) <= 1:
        return 0.0
    return float(np.mean([d for d in lengths.values() if d > 0]))


# --------------------------------------------------------------------------
# Topology families  (all returned as directed graphs over nodes 0..n-1)
# --------------------------------------------------------------------------


def _to_digraph(G: nx.Graph, directed_pipeline: bool = False) -> nx.DiGraph:
    """Convert an undirected generator output to a directed contact graph.

    By default we symmetrize (both directions) because most agent group-chats
    are bidirectional. ``directed_pipeline=True`` keeps a single forward
    direction for true pipelines.
    """
    D = nx.DiGraph()
    D.add_nodes_from(range(G.number_of_nodes()))
    for u, v in G.edges():
        D.add_edge(u, v)
        if not directed_pipeline:
            D.add_edge(v, u)
    return D


def chain(n: int, **_) -> nx.DiGraph:
    """Directed path 0->1->...->(n-1) (a pipeline)."""
    D = nx.DiGraph()
    D.add_nodes_from(range(n))
    for i in range(n - 1):
        D.add_edge(i, i + 1)
    return D


def ring(n: int, **_) -> nx.DiGraph:
    D = chain(n)
    if n > 1:
        D.add_edge(n - 1, 0)
    return D


def star(n: int, **_) -> nx.DiGraph:
    """Hub (node 0) connected bidirectionally to n-1 leaves."""
    D = nx.DiGraph()
    D.add_nodes_from(range(n))
    for i in range(1, n):
        D.add_edge(0, i)
        D.add_edge(i, 0)
    return D


def complete(n: int, **_) -> nx.DiGraph:
    return _to_digraph(nx.complete_graph(n))


def grid2d(n: int, **_) -> nx.DiGraph:
    side = max(1, int(round(np.sqrt(n))))
    G = nx.grid_2d_graph(side, side)
    G = nx.convert_node_labels_to_integers(G)
    return _to_digraph(G)


def tree(n: int, branching: int = 2, **_) -> nx.DiGraph:
    G = nx.balanced_tree(branching, max(1, int(np.log(max(n, 2)) / np.log(branching))))
    G = nx.convert_node_labels_to_integers(G)
    # Trim/pad to ~n nodes for comparability.
    if G.number_of_nodes() > n:
        keep = list(range(n))
        G = G.subgraph(keep).copy()
    return _to_digraph(G)


def erdos_renyi(n: int, p: float = 0.2, rng_seed: int = 0, **_) -> nx.DiGraph:
    G = nx.gnp_random_graph(n, p, seed=rng_seed)
    return _to_digraph(G)


def barabasi_albert(n: int, m: int = 2, rng_seed: int = 0, **_) -> nx.DiGraph:
    m = max(1, min(m, n - 1))
    G = nx.barabasi_albert_graph(n, m, seed=rng_seed)
    return _to_digraph(G)


def watts_strogatz(n: int, k: int = 4, p: float = 0.1, rng_seed: int = 0, **_) -> nx.DiGraph:
    k = max(2, min(k, n - 1))
    if k % 2:
        k += 1
    G = nx.watts_strogatz_graph(n, k, p, seed=rng_seed)
    return _to_digraph(G)


def random_regular(n: int, d: int = 3, rng_seed: int = 0, **_) -> nx.DiGraph:
    d = max(1, min(d, n - 1))
    if (n * d) % 2:
        d -= 1
    G = nx.random_regular_graph(max(1, d), n, seed=rng_seed)
    return _to_digraph(G)


def hierarchical(n: int, cliques: int = 3, rng_seed: int = 0, **_) -> nx.DiGraph:
    """Modular graph: ``cliques`` dense modules bridged by single edges.

    Degree moments can mislead here while the spectral radius stays correct --
    a key case for the lambda_1-vs-degree-moment ablation (SRS FR-A5).
    """
    cliques = max(2, cliques)
    size = max(2, n // cliques)
    G = nx.Graph()
    offset = 0
    centers = []
    for _ in range(cliques):
        members = list(range(offset, offset + size))
        for a_i in range(len(members)):
            for b_i in range(a_i + 1, len(members)):
                G.add_edge(members[a_i], members[b_i])
        centers.append(members[0])
        offset += size
    for c_i in range(len(centers) - 1):
        G.add_edge(centers[c_i], centers[c_i + 1])  # single bridge edge
    G = nx.convert_node_labels_to_integers(G)
    return _to_digraph(G)


def hub_augmented_chain(n: int, hub_degree: int | None = None, **_) -> nx.DiGraph:
    """A chain plus ONE super-spreader hub wired to ``hub_degree`` nodes.

    Holds the node count n fixed and sweeps lambda_1 by changing how many chain
    nodes the single hub touches. NOTE: this variant also adds ~2 edges per hub
    target, so |E| grows with lambda_1 -- use ``hub_augmented_chain_fixedE`` for
    the clean control that decorrelates the spectral radius from edge count.
    """
    D = chain(n)
    if n < 3:
        return D
    hub = n - 1
    if hub_degree is None:
        hub_degree = max(1, (n - 1) // 2)
    hub_degree = min(hub_degree, n - 1)
    # Connect the hub bidirectionally to the first ``hub_degree`` chain nodes.
    targets = list(range(0, hub_degree))
    for t in targets:
        if t == hub:
            continue
        D.add_edge(hub, t)
        D.add_edge(t, hub)
    return D


def hub_augmented_chain_fixedE(n: int, hub_degree: int | None = None, rng_seed: int = 0, **_) -> nx.DiGraph:
    """Hub-augmented chain that holds |E| (AND n) fixed while sweeping lambda_1.

    The clean confound control (SRS P1/F3): to add a hub edge we MOVE an existing
    backbone edge rather than adding one, so the total edge count is invariant and
    only the leading eigenvalue changes. This refutes the alternative that edge
    COUNT (density), not the spectral radius, drives saturation -- the previous
    variant confounded lambda_1 with |E| because each hub target added ~2 edges.
    """
    D = ring(n)            # start from a connected base with a known |E| = n
    if n < 4:
        return D
    hub = n - 1
    if hub_degree is None:
        hub_degree = max(1, (n - 1) // 2)
    hub_degree = min(hub_degree, n - 2)
    rng = np.random.default_rng(rng_seed)
    # For each new hub edge, remove one randomly-chosen non-incident backbone edge
    # so |E| stays constant; this raises hub centrality (lambda_1) at fixed density.
    for t in range(hub_degree):
        if t == hub or D.has_edge(hub, t):
            continue
        removable = [(u, v) for (u, v) in D.edges()
                     if u not in (hub, t) and v not in (hub, t)]
        if not removable:
            break
        u, v = removable[int(rng.integers(0, len(removable)))]
        D.remove_edge(u, v)
        D.add_edge(hub, t)
    return D


def matched_degree_series(
    n: int, mean_degree: float = 4.0, steps: int = 9, rng_seed: int = 0,
) -> list[tuple[str, nx.DiGraph]]:
    """A series of graphs with IDENTICAL n and |E| (hence identical <k>) but a
    swept leading eigenvalue lambda_1, from near-regular (lambda_1 ~ <k>) to
    hub-dominated (lambda_1 >> <k>).

    This is the controlled experiment that ISOLATES the spectral radius: because
    <k> and |E| are constant across the series, the T-aware baselines T*<k> and
    T*|E|/n are CONSTANT and cannot predict saturation at all (AUC ~ 0.5), so any
    ability to predict the die-out -> saturate flip must come from lambda_1. We
    move edges into a single hub to raise lambda_1 while holding the edge count
    fixed (alpha = fraction of the budget concentrated on the hub).
    """
    m_edges = int(round(mean_degree * n / 2))
    m_edges = max(n - 1, min(m_edges, (n - 1) * (n - 2) // 2))
    rng = np.random.default_rng(rng_seed)
    out: list[tuple[str, nx.DiGraph]] = []
    non_hub_pairs = [(a, b) for a in range(1, n) for b in range(a + 1, n)]

    for si in range(steps):
        alpha = si / (steps - 1) if steps > 1 else 0.0
        hub_deg = int(round(alpha * min(m_edges, n - 1)))
        edges: set[tuple[int, int]] = set()
        for t in range(1, hub_deg + 1):
            edges.add((0, t))
        remaining = m_edges - len(edges)
        pool = non_hub_pairs.copy()
        rng.shuffle(pool)
        for (a, b) in pool:
            if remaining <= 0:
                break
            if (a, b) in edges:
                continue
            edges.add((a, b))
            remaining -= 1
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(edges)
        D = _to_digraph(G)
        D.graph["family"] = "matched_degree"
        D.graph["alpha"] = alpha
        out.append((f"matched-a{alpha:.2f}-n{n}", D))
    return out


FAMILIES: dict[str, Callable[..., nx.DiGraph]] = {
    "chain": chain,
    "ring": ring,
    "star": star,
    "complete": complete,
    "grid2d": grid2d,
    "tree": tree,
    "erdos_renyi": erdos_renyi,
    "barabasi_albert": barabasi_albert,
    "watts_strogatz": watts_strogatz,
    "random_regular": random_regular,
    "hierarchical": hierarchical,
    "hub_augmented_chain": hub_augmented_chain,
    "hub_augmented_chain_fixedE": hub_augmented_chain_fixedE,
}

# Families never used to fit anything: the held-out test set (SRS section 6).
HELDOUT_FAMILIES = [
    "erdos_renyi",
    "barabasi_albert",
    "watts_strogatz",
    "random_regular",
    "hierarchical",
    "hub_augmented_chain",
    "hub_augmented_chain_fixedE",
]
CALIBRATION_FAMILIES = ["chain", "ring", "star", "complete", "grid2d", "tree"]


def generate(family: str, n: int, **params) -> nx.DiGraph:
    if family not in FAMILIES:
        raise KeyError(f"unknown topology family {family!r}; choices: {sorted(FAMILIES)}")
    G = FAMILIES[family](n, **params)
    G.graph["family"] = family
    G.graph["n_requested"] = n
    return G


@dataclass
class GraphSpec:
    """A labelled graph plus its exact topological scalars."""

    topology_id: str
    family: str
    graph: nx.DiGraph
    n: int
    lambda1: float
    mean_degree: float
    second_moment: float
    hmf_Tc: float
    is_dag: bool

    @classmethod
    def from_graph(cls, topology_id: str, G: nx.DiGraph) -> "GraphSpec":
        k1, k2 = degree_moments(G)
        return cls(
            topology_id=topology_id,
            family=G.graph.get("family", "?"),
            graph=G,
            n=G.number_of_nodes(),
            lambda1=spectral_radius(G),
            mean_degree=k1,
            second_moment=k2,
            hmf_Tc=hmf_threshold(G),
            is_dag=is_dag(G),
        )

    def predicted_R0(self, T: float) -> float:
        return T * self.lambda1


def build_zoo(
    sizes: tuple[int, ...] = (10, 16, 25, 40),
    include_calibration: bool = True,
    include_heldout: bool = True,
    rng_seed: int = 7,
) -> list[GraphSpec]:
    """Build the full topology zoo as labelled GraphSpecs (SRS FR-T3).

    Each random family is instantiated at a few parameter settings so the zoo
    spans a wide range of lambda_1 at matched node counts -- including the
    hub-augmented-chain series that holds n fixed while sweeping lambda_1.
    """
    specs: list[GraphSpec] = []
    families: list[str] = []
    if include_calibration:
        families += CALIBRATION_FAMILIES
    if include_heldout:
        families += HELDOUT_FAMILIES

    for n in sizes:
        for fam in families:
            variants: list[tuple[str, dict]] = [("", {})]
            if fam == "erdos_renyi":
                variants = [(f"p{p}", {"p": p}) for p in (0.12, 0.2, 0.35)]
            elif fam == "barabasi_albert":
                variants = [(f"m{m}", {"m": m}) for m in (1, 2, 3)]
            elif fam == "watts_strogatz":
                variants = [(f"k{k}", {"k": k}) for k in (2, 4, 6)]
            elif fam == "random_regular":
                variants = [(f"d{d}", {"d": d}) for d in (2, 3, 4)]
            elif fam == "hub_augmented_chain":
                variants = [
                    (f"h{h}", {"hub_degree": h})
                    for h in sorted(set([1, max(2, n // 4), max(3, n // 2), n - 1]))
                ]
            elif fam == "hub_augmented_chain_fixedE":
                variants = [
                    (f"h{h}", {"hub_degree": h})
                    for h in sorted(set([1, max(2, n // 4), max(3, n // 2), n - 2]))
                ]
            for tag, params in variants:
                p = dict(params)
                # Independent, DETERMINISTIC seed per (family, n, variant) so
                # parameter variants are not correlated draws sharing rng_seed+n.
                # (Python's hash() is salted per-process, so use a stable digest.)
                stable = zlib.crc32(f"{fam}|{n}|{tag}".encode()) % 1_000_000
                p.setdefault("rng_seed", stable + rng_seed)
                try:
                    G = generate(fam, n, **p)
                except Exception:
                    continue
                if G.number_of_nodes() < 3:
                    continue
                tid = f"{fam}{('-' + tag) if tag else ''}-n{n}"
                specs.append(GraphSpec.from_graph(tid, G))
    return specs
