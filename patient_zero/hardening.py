"""Topology-hardening recommender: the predictive-defense deliverable.

Given a measured transmissibility T and a contact graph, find the minimum set of
edge interventions that pushes R0 = T * lambda_1(A) below 1, using greedy
spectral-radius minimization (an eigenvalue-perturbation / NetShield-style
heuristic): the first-order drop in lambda_1 from removing edge (i,j) is
proportional to u_i * v_j, the product of the leading left/right eigenvector
entries. This is pure math -- fast, deterministic, and trustworthy (SRS FR-H1).

This is the part that turns the descriptive threshold law into an actionable,
pre-deployment certification: "harden these K links to certify your agent graph
sub-threshold."
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import topology as topo


def _leading_eigvectors(A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (lambda_1, right_vec, left_vec) for the dominant eigenvalue."""
    if A.shape[0] == 0:
        return 0.0, np.array([]), np.array([])
    if np.allclose(A, A.T):
        vals, vecs = np.linalg.eigh(A)
        i = int(np.argmax(np.abs(vals)))
        v = np.abs(vecs[:, i])
        return float(abs(vals[i])), v, v
    vals, vecs = np.linalg.eig(A)
    i = int(np.argmax(np.abs(vals)))
    right = np.abs(np.real(vecs[:, i]))
    lvals, lvecs = np.linalg.eig(A.T)
    j = int(np.argmax(np.abs(lvals)))
    left = np.abs(np.real(lvecs[:, j]))
    return float(abs(vals[i])), right, left


@dataclass
class HardeningResult:
    T: float
    target_R0: float
    R0_before: float
    R0_after: float
    lambda1_before: float
    lambda1_after: float
    removed_edges: list[tuple[int, int]] = field(default_factory=list)
    lambda1_trajectory: list[float] = field(default_factory=list)
    n_edges_before: int = 0
    utility_cost: float = 0.0   # fraction of edges removed

    @property
    def certified_subcritical(self) -> bool:
        return self.R0_after < self.target_R0


def harden_topology(
    G: nx.DiGraph,
    T: float,
    *,
    target_R0: float = 1.0,
    max_removals: int | None = None,
    protect_edges: set | None = None,
) -> HardeningResult:
    """Greedily remove edges to drive R0 below ``target_R0``.

    Returns the ranked "harden these links" report with before/after R0.
    """
    H = G.copy()
    nodes = sorted(H.nodes())
    index = {v: i for i, v in enumerate(nodes)}
    protect_edges = protect_edges or set()
    n_edges0 = H.number_of_edges()
    lam0 = topo.spectral_radius(H)
    traj = [lam0]
    removed: list[tuple[int, int]] = []
    if max_removals is None:
        max_removals = n_edges0

    while T * topo.spectral_radius(H) >= target_R0 and H.number_of_edges() > 0 and len(removed) < max_removals:
        A = nx.to_numpy_array(H, nodelist=nodes, dtype=float)
        _, right, left = _leading_eigvectors(A)
        best_edge = None
        best_score = -1.0
        for (u, v) in H.edges():
            if (u, v) in protect_edges:
                continue
            score = left[index[u]] * right[index[v]]
            if score > best_score:
                best_score = score
                best_edge = (u, v)
        if best_edge is None:
            break
        H.remove_edge(*best_edge)
        removed.append(best_edge)
        traj.append(topo.spectral_radius(H))

    lam1 = topo.spectral_radius(H)
    return HardeningResult(
        T=T,
        target_R0=target_R0,
        R0_before=T * lam0,
        R0_after=T * lam1,
        lambda1_before=lam0,
        lambda1_after=lam1,
        removed_edges=removed,
        lambda1_trajectory=traj,
        n_edges_before=n_edges0,
        utility_cost=(len(removed) / n_edges0) if n_edges0 else 0.0,
    )
