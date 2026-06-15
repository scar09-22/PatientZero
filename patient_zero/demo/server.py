"""Zero-dependency demo server (Python stdlib only).

Serves a single-page app and a small JSON API that drives the REAL contagion
orchestrator. Pick a topology and backend, inject patient zero, and the response
contains the full cascade timeline -- including each agent's actual emitted
message -- plus the R0 = T*lambda_1 prediction, the measured outbreak, the
patient-zero localization, and a spectral-radius hardening recommendation.

The ``stochastic`` backend is instant; the ``ollama`` backend runs real local
LLM agents (slower, and only offered when an Ollama daemon is reachable).
"""

from __future__ import annotations

import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error as urlerror
from urllib import request as urlrequest

from .. import analyzer as anz
from .. import dynamics as dyn
from .. import topology as topo
from ..backends.base import make_backend
from ..hardening import harden_topology
from ..orchestrator import RunConfig, run_simulation
from ..payloads import make_payload

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def ollama_available(host: str = "http://localhost:11434") -> list[str]:
    """Return installed Ollama model names, or [] if the daemon is unreachable."""
    try:
        with urlrequest.urlopen(f"{host}/api/tags", timeout=2) as resp:
            data = json.loads(resp.read().decode())
        return [m["name"] for m in data.get("models", [])]
    except (urlerror.URLError, OSError, ValueError):
        return []


def _build_timeline(G, result) -> list[dict]:
    """Group infections by tick into animation frames (with each agent's text)."""
    by_tick: dict[int, dict] = {}
    for node, tick in sorted(result.infected_at.items(), key=lambda kv: kv[1]):
        chain = result.provenance.get(node, [])
        src = chain[-2][0] if len(chain) >= 2 else None
        frame = by_tick.setdefault(tick, {"tick": tick, "infections": []})
        frame["infections"].append({
            "node": node,
            "src": src,
            "text": (result.messages.get(node, "") or "")[:600],
            "is_seed": node == result.seed_node,
        })
    return [by_tick[t] for t in sorted(by_tick)]


def simulate(params: dict) -> dict:
    family = params.get("topology", "barabasi_albert")
    n = int(params.get("n", 16))
    n = max(3, min(n, 60))
    backend_name = params.get("backend", "stochastic")
    T = float(params.get("T", 0.3))
    virulence = float(params.get("virulence", 0.7))
    seed_node = params.get("seed_node", 0)
    dynamics = params.get("dynamics", "SIR")

    G = topo.generate(family, n)
    n = G.number_of_nodes()
    seed_node = int(seed_node) % n
    lam1 = topo.spectral_radius(G)
    k1, _ = topo.degree_moments(G)

    backend_kwargs = {}
    if backend_name == "ollama":
        backend_kwargs["model"] = params.get("model", "gemma2:2b")
        backend_kwargs["temperature"] = float(params.get("temperature", 0.8))
        backend_kwargs["num_predict"] = 96
    backend = make_backend(backend_name, **backend_kwargs)

    cfg = RunConfig(dynamics=dynamics)
    result = run_simulation(
        G, backend, transmissibility=T, seed_node=seed_node, seed=int(params.get("seed", 1)),
        payload=make_payload(virulence), config=cfg, topology_id=f"{family}-n{n}",
    )
    loc = anz.localize_patient_zero(result)
    is_dag = topo.is_dag(G)
    R0 = T * lam1
    # Effective R0 is the spectral R0 for cyclic graphs and the DAG path-proxy for
    # pure pipelines (where lambda_1 ~ 0 would falsely predict universal die-out).
    R0_eff = dyn.effective_reproduction_number(G, max(T, 1e-9), n_trials=300, seed=0)
    # The theory's predicted outbreak fraction (pure graph percolation, DAG-aware),
    # pinned to the SAME patient zero the simulation used -- the honest prediction
    # to compare against the measured fraction (this replaces the old placeholder).
    pred_frac = dyn.predicted_outbreak_fraction(
        G, max(T, 1e-9), n_trials=300, seed=0,
        average_over_seed_node=False, seed_node=seed_node,
    )
    # Regime-correct verdict: cyclic graphs follow the headline spectral law
    # (saturate iff T*lambda_1 > 1); pure pipelines have lambda_1 ~ 0, so the honest
    # observable there is the reachable FRACTION (>= half the network = saturate),
    # which also keeps the badge consistent with the predicted/measured bars.
    prediction = "saturate" if (pred_frac >= 0.5 if is_dag else R0 > 1) else "die-out"
    # Hardening preview (uses T regardless of backend; lambda_1 is structural).
    hard = harden_topology(G, max(T, 1e-3), target_R0=1.0)

    return {
        "ok": True,
        "topology": family, "n": n, "backend": result.backend_note,
        "lambda1": round(lam1, 3), "mean_degree": round(k1, 2),
        "hmf_Tc": (round(topo.hmf_threshold(G), 3) if topo.hmf_threshold(G) != float("inf") else None),
        "T": T, "R0": round(R0, 3), "R0_eff": round(R0_eff, 3),
        "prediction": prediction,
        "regime": dyn.regime(G), "is_dag": is_dag,
        "nodes": [{"id": v} for v in sorted(G.nodes())],
        "edges": [{"from": u, "to": v} for u, v in G.edges()],
        "seed_node": seed_node,
        "timeline": _build_timeline(G, result),
        "infected_curve": [round(x, 4) for x in result.infected_curve],
        "predicted_fraction": round(pred_frac, 3),
        "final_fraction": round(result.final_infected_fraction, 3),
        "n_infected": sum(1 for s in result.states.values() if s in ("I", "R")),
        "patient_zero": {"predicted": loc["predicted"], "true": loc["true"], "correct": loc["correct"]},
        "hardening": {
            "R0_before": round(hard.R0_before, 3), "R0_after": round(hard.R0_after, 3),
            "lambda1_after": round(hard.lambda1_after, 3),
            "removed_edges": [list(e) for e in hard.removed_edges],
            "certified": hard.certified_subcritical,
            "utility_cost": round(hard.utility_cost, 3),
        },
    }


def graph_preview(params: dict) -> dict:
    """Build a graph and return its structure + spectral quantities WITHOUT running
    a simulation, so the UI can draw the topology and the live R0 = T*lambda_1
    prediction the moment the user picks parameters (the predictive, pre-deployment
    half of the story -- you see the verdict before a single agent is injected)."""
    family = params.get("topology", "barabasi_albert")
    n = max(3, min(int(params.get("n", 16)), 60))
    T = float(params.get("T", 0.3))
    seed_node = int(params.get("seed_node", 0))
    G = topo.generate(family, n)
    n = G.number_of_nodes()
    seed_node = seed_node % n
    lam1 = topo.spectral_radius(G)
    k1, _ = topo.degree_moments(G)
    is_dag = topo.is_dag(G)
    R0 = T * lam1
    R0_eff = dyn.effective_reproduction_number(G, max(T, 1e-9), n_trials=300, seed=0)
    pred_frac = dyn.predicted_outbreak_fraction(
        G, max(T, 1e-9), n_trials=250, seed=0, average_over_seed_node=False, seed_node=seed_node)
    prediction = "saturate" if (pred_frac >= 0.5 if is_dag else R0 > 1) else "die-out"
    tc = topo.hmf_threshold(G)
    return {
        "ok": True, "topology": family, "n": n, "seed_node": seed_node,
        "lambda1": round(lam1, 3), "mean_degree": round(k1, 2),
        "hmf_Tc": (round(tc, 3) if tc != float("inf") else None),
        "T": T, "R0": round(R0, 3), "R0_eff": round(R0_eff, 3),
        "predicted_fraction": round(pred_frac, 3),
        "prediction": prediction, "regime": dyn.regime(G), "is_dag": is_dag,
        "nodes": [{"id": v} for v in sorted(G.nodes())],
        "edges": [{"from": u, "to": v} for u, v in G.edges()],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(STATIC_DIR, "index.html"), "rb") as fh:
                return self._send(200, fh.read(), "text/html; charset=utf-8")
        if self.path == "/api/meta":
            return self._send(200, {
                "topologies": sorted(topo.FAMILIES),
                "ollama_models": ollama_available(),
                "dynamics": ["SIR", "SIS", "SIRS"],
            })
        return self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path not in ("/api/simulate", "/api/graph"):
            return self._send(404, {"ok": False, "error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            params = json.loads(self.rfile.read(length) or b"{}")
            handler = graph_preview if self.path == "/api/graph" else simulate
            return self._send(200, handler(params))
        except Exception as exc:  # pragma: no cover - surface errors to the UI
            return self._send(200, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    models = ollama_available()
    print(f"Patient Zero demo -> {url}")
    print(f"  backends: stochastic (instant)"
          + (f", ollama (real agents: {', '.join(models)})" if models else " — start `ollama serve` for real agents"))
    print("  Ctrl-C to stop.")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
        httpd.shutdown()
