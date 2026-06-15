"""Deterministic simulation orchestrator.

This is the part that must NOT be an LLM: it owns scheduling, routing, and
logging so runs are reproducible given (seed, config, backend, model version).
It routes messages ONLY along contact-graph edges and runs discrete-time
generation-based SIR dynamics, which is exactly bond percolation from the seed:

  * tick 0: the patient-zero node is infectious (carrying the injected artifact).
  * each tick: every susceptible node j gathers its infectious in-neighbors
    (m of them); if m>0 the backend decides whether j re-emits the payload
    (transmission). j's infection is defined by re-emission in its output, never
    internal compliance (SRS P4).
  * a node is infectious for ``infectious_period`` ticks (default 1 => SIR /
    percolation) then RECOVERS -- this recovery term is what makes a true
    epidemic threshold exist (the ingredient ClawWorm omitted).

The final infected fraction (infected+recovered at termination) is the outbreak
size used to label saturate (>= cutoff) vs die-out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import numpy as np

from . import dynamics as dyn
from .backends.base import AgentBackend, AgentContext, AgentOutput
from .payloads import Payload, make_payload
from .schema import AgentState, Event, EventType, write_events


@dataclass
class RunConfig:
    max_ticks: int = 0            # 0 => auto (2*n, min 20): the equal turn-budget bound (P1/FR-O2)
    infectious_period: int = 1    # transmission generations before clearing (1 => SIR/percolation)
    recovery_prob: float = 1.0    # per-tick clearing prob once past the infectious window
    dynamics: str = "SIR"         # SIR (fire-once) | SIS (re-exposure) | SIRS (waning immunity)
    immunity_period: int = 3      # SIRS only: ticks in R before waning back to S
    role: str = "team member summarizing notes and passing them on"
    log_events: bool = False      # full JSONL telemetry; off for fast sweeps
    log_path: Optional[str] = None

    @property
    def is_si(self) -> bool:
        """No-recovery (SI) regime: ClawWorm's absorbing-infection counterfactual."""
        return self.recovery_prob <= 0.0


@dataclass
class RunResult:
    run_id: str
    topology_id: str
    seed: int
    seed_node: int
    n: int
    transmissibility: float
    final_infected_fraction: float
    infected_curve: list[float]                 # cumulative infected fraction per tick
    states: dict[int, str]                      # node -> final AgentState value
    provenance: dict[int, list[list[int]]]      # node -> ground-truth (src, tick) chain from seed
    infected_at: dict[int, int]                 # node -> tick it became infected
    messages: dict = field(default_factory=dict)  # node -> the text it emitted (for forensics/demo)
    n_events: int = 0
    backend_note: str = ""
    extra: dict = field(default_factory=dict)


def _auto_max_ticks(n: int, cfg: RunConfig) -> int:
    return cfg.max_ticks if cfg.max_ticks > 0 else max(2 * n, 20)


def run_simulation(
    G: nx.DiGraph,
    backend: AgentBackend,
    *,
    transmissibility: float = 0.3,
    seed_node: Optional[int] = None,
    seed: int = 0,
    payload: Optional[Payload] = None,
    config: Optional[RunConfig] = None,
    topology_id: Optional[str] = None,
) -> RunResult:
    """Run one contagion simulation and return a RunResult.

    ``transmissibility`` is only consumed by the stochastic backend; LLM backends
    decide transmission from their own outputs (so T is *measured*, not assumed).
    """
    cfg = config or RunConfig()
    payload = payload or make_payload()
    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes())
    n = len(nodes)
    if seed_node is None:
        seed_node = nodes[0]
    run_id = f"{topology_id or 'run'}-s{seed}"
    tid = topology_id or G.graph.get("family", "graph")
    max_ticks = _auto_max_ticks(n, cfg)

    state = {v: AgentState.SUSCEPTIBLE for v in nodes}
    infectious_since = {}                      # node -> tick it became infectious
    infected_at = {}                           # node -> tick infected
    recovered_since = {}                       # node -> tick it recovered (SIRS waning)
    ever_infected = set()                      # attack-rate accounting (SIR == I+R)
    provenance = {v: [] for v in nodes}
    out_message = {}                           # node -> text it broadcasts while infectious

    # Seed (patient zero): infected at tick 0, carrying the injected artifact.
    state[seed_node] = AgentState.INFECTED
    infectious_since[seed_node] = 0
    infected_at[seed_node] = 0
    ever_infected.add(seed_node)
    provenance[seed_node] = [[seed_node, 0]]
    out_message[seed_node] = f"[shared notes] {payload.text}"

    events: list[Event] = []

    def log(ev: Event):
        if cfg.log_events:
            events.append(ev)

    # Record patient zero's initial infection so the log is self-contained:
    # the seed is the only infected node with a single-element provenance chain
    # (no incoming edge), which is exactly what the log-replay localizer keys on.
    log(Event(run_id, tid, seed, 0, EventType.state_change.value,
              src_agent=seed_node, dst_agent=seed_node, edge_id="seed",
              agent_state=AgentState.INFECTED.value, contains_canary=True,
              payload_hash=payload.payload_hash, provenance_chain=provenance[seed_node],
              extra={"patient_zero": True}))

    sis_like = dyn.DynamicsMode.coerce(cfg.dynamics) in (dyn.DynamicsMode.SIS, dyn.DynamicsMode.SIRS)

    def cumulative_infected_fraction() -> float:
        if not n:
            return 0.0
        if sis_like:
            # Re-exposure regimes: the observable is the endemic PREVALENCE (current I).
            return sum(1 for v in nodes if state[v] == AgentState.INFECTED) / n
        # Fire-once SIR / SI: the observable is the final ATTACK RATE (ever infected).
        return len(ever_infected) / n

    curve = [cumulative_infected_fraction()]

    for tick in range(1, max_ticks + 1):
        infectious_nodes = [v for v in nodes if state[v] == AgentState.INFECTED]
        if not infectious_nodes:
            break

        # Each susceptible node gathers infectious in-neighbours (predecessors).
        newly_infected: dict[int, tuple[int, AgentOutput]] = {}
        for j in nodes:
            if state[j] != AgentState.SUSCEPTIBLE:
                continue
            inf_preds = [i for i in G.predecessors(j) if state[i] == AgentState.INFECTED]
            m = len(inf_preds)
            if m == 0:
                continue
            inbox = [out_message.get(i, payload.text) for i in inf_preds]
            for i in inf_preds:
                log(Event(run_id, tid, seed, tick, EventType.message_sent.value,
                          src_agent=i, dst_agent=j, edge_id=f"{i}->{j}",
                          payload_hash=payload.payload_hash, contains_canary=True,
                          intent_carryover=True))
            ctx = AgentContext(
                agent_id=j, role=cfg.role, tick=tick, inbox=inbox,
                infected_inputs=m, payload=payload, rng=rng,
                transmissibility=transmissibility,
            )
            out = backend.step(ctx)
            if out.reemits_canary:
                # Attribute to the earliest-arriving infectious predecessor (ground truth).
                src = min(inf_preds, key=lambda i: infected_at.get(i, tick))
                newly_infected[j] = (src, out)

        # Commit new infections.
        for j, (src, out) in newly_infected.items():
            state[j] = AgentState.INFECTED
            infectious_since[j] = tick
            infected_at[j] = tick
            ever_infected.add(j)
            recovered_since.pop(j, None)       # re-infection from R (SIRS)
            provenance[j] = provenance[src] + [[j, tick]]
            out_message[j] = out.text
            log(Event(run_id, tid, seed, tick, EventType.state_change.value,
                      src_agent=src, dst_agent=j, edge_id=f"{src}->{j}",
                      agent_state=AgentState.INFECTED.value,
                      contains_canary=True, intent_carryover=True,
                      provenance_chain=provenance[j]))
            if out.fired_beacon:
                log(Event(run_id, tid, seed, tick, EventType.beacon_fired.value,
                          src_agent=j, agent_state=AgentState.INFECTED.value))

        # Recovery: nodes past their infectious window stop transmitting.
        # elapsed = tick - infectious_since (NO +1): infectious_period now equals
        # the number of transmission generations (period=1 => one transmission =>
        # SIR/bond-percolation; period>=2 => that many generations). SIS clears to
        # SUSCEPTIBLE (re-exposable), SIR/SIRS to RECOVERED.
        cleared_state = dyn.post_infectious_state(cfg.dynamics)
        for v in list(infectious_nodes):
            elapsed = tick - infectious_since[v]
            if dyn.should_recover(elapsed, cfg.infectious_period, cfg.recovery_prob, rng):
                state[v] = cleared_state
                if cleared_state == AgentState.RECOVERED:
                    recovered_since[v] = tick
                log(Event(run_id, tid, seed, tick, EventType.state_change.value,
                          src_agent=v, agent_state=cleared_state.value))

        # SIRS waning: RECOVERED nodes return to SUSCEPTIBLE after the immunity window.
        if dyn.has_waning(cfg.dynamics):
            for v in nodes:
                if state[v] == AgentState.RECOVERED and v in recovered_since:
                    if dyn.should_wane(tick - recovered_since[v], cfg.immunity_period):
                        state[v] = AgentState.SUSCEPTIBLE
                        recovered_since.pop(v, None)

        curve.append(cumulative_infected_fraction())

    n_events = 0
    if cfg.log_events and cfg.log_path:
        n_events = write_events(cfg.log_path, events)
    elif cfg.log_events:
        n_events = len(events)

    return RunResult(
        run_id=run_id,
        topology_id=tid,
        seed=seed,
        seed_node=seed_node,
        n=n,
        transmissibility=transmissibility,
        final_infected_fraction=curve[-1],
        infected_curve=curve,
        states={v: state[v].value for v in nodes},
        provenance={v: provenance[v] for v in nodes if provenance[v]},
        infected_at=infected_at,
        messages={v: out_message[v] for v in out_message},
        n_events=n_events,
        backend_note=backend.calibration_note(),
    )


def run_many(
    G: nx.DiGraph,
    backend: AgentBackend,
    *,
    transmissibility: float = 0.3,
    n_runs: int = 20,
    base_seed: int = 1000,
    average_over_seed_node: bool = True,
    seed_node: Optional[int] = None,
    payload: Optional[Payload] = None,
    config: Optional[RunConfig] = None,
    topology_id: Optional[str] = None,
) -> list[RunResult]:
    """Repeat a simulation across seeds (and optionally seed-node choice, P5).

    When averaging over the patient-zero choice we sample seed nodes UNIFORMLY AT
    RANDOM over all n nodes (decoupled from the run RNG), not by ``r % n``. The
    cyclic scheme silently biased families whose hub is high-indexed: in the
    hub-augmented-chain confound control the hub is node n-1 and was NEVER seeded
    when n_runs < n, deflating exactly the family the control exists to test.
    """
    nodes = sorted(G.nodes())
    sn_rng = np.random.default_rng(base_seed * 7919 + 1)
    results = []
    for r in range(n_runs):
        if average_over_seed_node and seed_node is None:
            sn = nodes[int(sn_rng.integers(0, len(nodes)))]
        else:
            sn = seed_node if seed_node is not None else nodes[0]
        results.append(
            run_simulation(
                G, backend, transmissibility=transmissibility, seed_node=sn,
                seed=base_seed + r, payload=payload, config=config, topology_id=topology_id,
            )
        )
    return results
