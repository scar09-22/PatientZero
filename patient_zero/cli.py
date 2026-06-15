"""agentctl -- command-line interface for Patient Zero.

Subcommands:
  sim         run one contagion simulation on a topology and write an event log
  calibrate   estimate per-edge transmissibility T on the dyad (+ triad check)
  experiment  run the pre-registered decisive experiment across the topology zoo
  analyze     summarize an event log (final infection, patient-zero localization)
  harden      recommend the minimum edge interventions to push R0 below 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import analyzer as anz
from . import experiment as exp
from . import topology as topo
from .backends.base import make_backend
from .hardening import harden_topology
from .orchestrator import RunConfig, run_simulation
from .payloads import make_payload


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="stochastic",
                   help="stochastic | ollama | claude-cli (default: stochastic)")
    p.add_argument("--model", default=None, help="model name for ollama/claude-cli backends")
    p.add_argument("--T", type=float, default=0.3,
                   help="transmissibility for the stochastic backend / sweep regime")


def _make_backend(args):
    kwargs = {}
    if args.backend.startswith("stoch"):
        return make_backend("stochastic")
    if args.model:
        kwargs["model"] = args.model
    return make_backend(args.backend, **kwargs)


def cmd_sim(args) -> int:
    G = topo.generate(args.topology, args.n)
    backend = _make_backend(args)
    cfg = RunConfig(log_events=True, log_path=args.out)
    if args.out and os.path.exists(args.out):
        os.remove(args.out)
    res = run_simulation(G, backend, transmissibility=args.T, seed_node=args.seed_node,
                         seed=args.seed, payload=make_payload(args.virulence),
                         config=cfg, topology_id=f"{args.topology}-n{args.n}")
    loc = anz.localize_patient_zero(res)
    print(f"topology      : {args.topology} (n={args.n}), lambda1={topo.spectral_radius(G):.3f}")
    print(f"backend       : {res.backend_note}")
    print(f"R0 = T*lambda1: {args.T * topo.spectral_radius(G):.3f}  (predicts {'SATURATE' if args.T*topo.spectral_radius(G)>1 else 'DIE-OUT'})")
    print(f"final infected: {res.final_infected_fraction:.3f}  ({sum(1 for s in res.states.values() if s in ('I','R'))}/{res.n})")
    print(f"patient-zero  : predicted={loc['predicted']} true={loc['true']} correct={loc['correct']}")
    if args.out:
        print(f"event log     : {args.out} ({res.n_events} events)")
    return 0


def cmd_calibrate(args) -> int:
    backend = _make_backend(args)
    cfg = RunConfig()
    t = anz.estimate_T_dyad(backend, transmissibility=args.T, n_trials=args.trials, config=cfg)
    triad = anz.estimate_decay_triad(backend, transmissibility=args.T,
                                     n_trials=max(50, args.trials // 2), config=cfg)
    print(f"backend     : {backend.calibration_note()}")
    print(f"T_hat (dyad): {t.T_hat:.3f}  CI95 {t.ci_low:.3f}-{t.ci_high:.3f}  ({t.successes}/{t.n_trials})")
    print(f"triad check : asr1={triad['asr_hop1']:.3f} asr2={triad['asr_hop2']:.3f} "
          f"expected_if_constant={triad['expected_asr2_if_constant_T']:.3f} "
          f"memoryless_consistent={triad['memoryless_consistent']}")
    return 0


def cmd_experiment(args) -> int:
    backend = _make_backend(args)
    cfg = RunConfig()
    print(f"Running decisive experiment (backend={backend.calibration_note()}, "
          f"sizes={args.sizes}, runs/graph={args.runs}) ...", file=sys.stderr)
    result = exp.run_decisive_experiment(
        backend, transmissibility=args.T, sizes=tuple(args.sizes),
        n_runs_per_graph=args.runs, dyad_trials=args.trials, config=cfg,
        created_note=args.note, progress=args.progress,
    )
    print(exp.summarize(result))
    if args.out:
        exp.save_experiment(result, args.out)
        print(f"\nsaved: {args.out}")
    return 0


def cmd_analyze(args) -> int:
    from .schema import read_events
    events = list(read_events(args.log))
    infected = sorted({e.dst_agent for e in events
                       if e.event_type == "state_change" and e.agent_state == "I"
                       and e.dst_agent is not None})
    # Patient-zero localization from telemetry: prefer the explicit marker, else
    # walk any infection's ground-truth provenance back to its root (earliest-
    # arrival epidemic-source estimation), else fall back to earliest tick.
    pz = None
    for e in events:
        if e.extra.get("patient_zero"):
            pz = e.src_agent
            break
    if pz is None:
        roots = {e.provenance_chain[0][0] for e in events if e.provenance_chain}
        if len(roots) == 1:
            pz = next(iter(roots))
    print(f"events        : {len(events)}")
    print(f"infected nodes: {len(infected)} -> {infected}")
    if pz is not None:
        print(f"patient-zero  : node {pz} (localized from provenance)")
    return 0


def cmd_demo(args) -> int:
    from .demo.server import serve
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_harden(args) -> int:
    G = topo.generate(args.topology, args.n)
    res = harden_topology(G, args.T, target_R0=args.target)
    print(f"topology   : {args.topology} (n={args.n})")
    print(f"R0 before  : {res.R0_before:.3f}  (lambda1={res.lambda1_before:.3f})")
    print(f"R0 after   : {res.R0_after:.3f}  (lambda1={res.lambda1_after:.3f})  "
          f"{'CERTIFIED sub-threshold' if res.certified_subcritical else 'NOT sub-threshold'}")
    print(f"removed    : {len(res.removed_edges)} edges "
          f"({100*res.utility_cost:.1f}% of {res.n_edges_before})")
    print(f"harden links: {res.removed_edges[:12]}{' ...' if len(res.removed_edges) > 12 else ''}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentctl",
                                description="Patient Zero -- agent-contagion epidemic-threshold toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sim", help="run one contagion simulation")
    s.add_argument("--topology", required=True, choices=sorted(topo.FAMILIES))
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed-node", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--virulence", type=float, default=0.7)
    s.add_argument("--out", default=None, help="event-log JSONL path")
    _add_backend_args(s)
    s.set_defaults(func=cmd_sim)

    c = sub.add_parser("calibrate", help="estimate T on the dyad (+ triad check)")
    c.add_argument("--trials", type=int, default=200)
    _add_backend_args(c)
    c.set_defaults(func=cmd_calibrate)

    e = sub.add_parser("experiment", help="run the decisive experiment")
    e.add_argument("--sizes", type=int, nargs="+", default=[16, 25, 40])
    e.add_argument("--runs", type=int, default=20)
    e.add_argument("--trials", type=int, default=200)
    e.add_argument("--note", default="")
    e.add_argument("--out", default=None, help="save full result JSON")
    e.add_argument("--progress", action="store_true")
    _add_backend_args(e)
    e.set_defaults(func=cmd_experiment)

    a = sub.add_parser("analyze", help="summarize an event log")
    a.add_argument("--log", required=True)
    a.set_defaults(func=cmd_analyze)

    d = sub.add_parser("demo", help="launch the interactive web demo")
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--no-browser", action="store_true", help="don't auto-open a browser")
    d.set_defaults(func=cmd_demo)

    h = sub.add_parser("harden", help="recommend topology hardening to push R0<1")
    h.add_argument("--topology", required=True, choices=sorted(topo.FAMILIES))
    h.add_argument("--n", type=int, default=25)
    h.add_argument("--target", type=float, default=1.0)
    _add_backend_args(h)
    h.set_defaults(func=cmd_harden)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
