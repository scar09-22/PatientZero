"""Scaled real-agent validation: do actual LLM agents obey R0 = T*lambda_1?

This scales up the original three-topology real-agent pilot to close the gap the
paper's own limitations section flags (PAPER.md 6.7 / 9): the pilot used ONE model,
three topologies, and six runs each, so its Spearman was computed over three points.

v2 strengthens every axis at $0 marginal cost:
  * Phase 1 (dyad T):   measure the per-edge transmissibility across virulence.
  * Phase 2 (triad):    is real-agent contagion approximately Markovian?
  * Phase 3 (zoo):      an EIGHT-graph topology ladder spanning lambda_1 from 0
                        (a directed-pipeline DAG, handled by the reachability
                        fallback) to 5 (complete) -- so the lambda_1->outbreak
                        rank correlation is over eight points, not three.
  * Phase 4 (recovery): the recovery WEDGE demonstrated on REAL agents -- sweep
                        the per-cycle clearing rate on a fixed graph from SIR
                        (fire-once) to SI (no recovery) and show the outbreak
                        grows monotonically as recovery weakens, with SI
                        saturating. The paper only showed this on the stochastic
                        engine; this is the same wedge measured on live models.

Run once per model (gemma2:2b, llama3.2:3b, ...) to get a capability comparison
of T. Checkpoints after every phase so a timeout never loses completed work.
"""

import argparse
import json
import time

import numpy as np

from patient_zero import analyzer as anz
from patient_zero import dynamics as dyn
from patient_zero import topology as topo
from patient_zero.backends.ollama import OllamaBackend
from patient_zero.orchestrator import RunConfig, run_many
from patient_zero.payloads import make_payload


def spearman(x, y):
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(x, y).correlation)
    except Exception:
        return None


def build_ladder(n=6):
    """Eight n=6 graphs spanning lambda_1 from 0 (DAG) to 5 (complete)."""
    return [
        ("chain6", topo.chain(n)),                                  # lam1=0   (DAG)
        ("ring6", topo.ring(n)),                                    # lam1=1
        ("hub_chain6_h2", topo.hub_augmented_chain(n, hub_degree=2)),  # ~1.70
        ("tree6", topo.tree(n)),                                    # ~1.90
        ("rand_regular6_d2", topo.random_regular(n, d=2, rng_seed=1)),  # ~2.00
        ("star6", topo.star(n)),                                    # ~2.24
        ("hub_chain6_h4", topo.hub_augmented_chain(n, hub_degree=4)),  # ~2.50
        ("complete6", topo.complete(n)),                            # lam1=5
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma2:2b")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--num-predict", type=int, default=96)
    ap.add_argument("--dyad-trials", type=int, default=40)
    ap.add_argument("--triad-trials", type=int, default=40)
    ap.add_argument("--multinode-runs", type=int, default=10)
    ap.add_argument("--gamma-runs", type=int, default=8)
    ap.add_argument("--virulence", type=float, nargs="+", default=[0.5, 0.8])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or f"results/real_agents_v2_{args.model.replace(':', '_').replace('/', '_')}.json"
    backend = OllamaBackend(model=args.model, temperature=args.temperature,
                            num_predict=args.num_predict)
    cfg = RunConfig()
    t_start = time.time()
    result = {
        "model": args.model, "temperature": args.temperature,
        "num_predict": args.num_predict, "dyad_trials": args.dyad_trials,
        "multinode_runs": args.multinode_runs, "gamma_runs": args.gamma_runs,
        "note": "real LLM agents via Ollama; infection = programmatic canary re-emission in the model's own output",
        "phases": {},
    }

    def checkpoint():
        result["elapsed_min"] = round((time.time() - t_start) / 60, 1)
        with open(out, "w") as fh:
            json.dump(result, fh, indent=2)

    # --- Phase 1: dyad T across virulence ------------------------------------
    print(f"[{args.model}] Phase 1: dyad T calibration across virulence ...", flush=True)
    dyad = []
    for vir in args.virulence:
        t0 = time.time()
        est = anz.estimate_T_dyad(backend, n_trials=args.dyad_trials,
                                  payload=make_payload(vir), config=cfg)
        row = {"virulence": vir, "T_hat": est.T_hat, "ci": [est.ci_low, est.ci_high],
               "successes": est.successes, "n": est.n_trials, "secs": round(time.time() - t0)}
        dyad.append(row)
        print(f"   virulence={vir}: T_hat={est.T_hat:.3f} CI[{est.ci_low:.2f},{est.ci_high:.2f}] "
              f"({est.successes}/{est.n_trials}, {row['secs']}s)", flush=True)
        result["phases"]["dyad"] = dyad
        checkpoint()

    usable = [d for d in dyad if 0 < d["T_hat"] < 1]
    chosen = min(usable, key=lambda d: abs(d["T_hat"] - 0.5)) if usable else dyad[-1]
    T_hat, vir = chosen["T_hat"], chosen["virulence"]
    result["chosen_virulence"], result["chosen_T_hat"] = vir, T_hat
    print(f"   -> using virulence={vir}, T_hat={T_hat:.3f} for downstream tests", flush=True)
    checkpoint()

    # --- Phase 2: triad decay (Markovian?) -----------------------------------
    print(f"[{args.model}] Phase 2: triad per-hop decay (Markovian check) ...", flush=True)
    t0 = time.time()
    triad = anz.estimate_decay_triad(backend, n_trials=args.triad_trials,
                                     payload=make_payload(vir), config=cfg)
    triad["secs"] = round(time.time() - t0)
    result["phases"]["triad"] = triad
    print(f"   ASR1={triad['asr_hop1']:.3f} ASR2={triad['asr_hop2']:.3f} "
          f"expected(ASR1^2)={triad['expected_asr2_if_constant_T']:.3f} "
          f"markovian={triad['memoryless_consistent']} ({triad['secs']}s)", flush=True)
    checkpoint()

    # --- Phase 3: multi-node topology ladder ---------------------------------
    print(f"[{args.model}] Phase 3: 8-graph lambda_1 ladder (T_hat={T_hat:.3f}) ...", flush=True)
    multinode = []
    for name, G in build_ladder(6):
        lam1 = topo.spectral_radius(G)
        is_dag = topo.is_dag(G)
        R0_eff = dyn.effective_reproduction_number(G, T_hat, n_trials=400, seed=0)
        pred = dyn.predicted_outbreak_fraction(G, T_hat, n_trials=400, seed=0,
                                               average_over_seed_node=False, seed_node=0)
        t0 = time.time()
        runs = run_many(G, backend, n_runs=args.multinode_runs, average_over_seed_node=False,
                        seed_node=0, payload=make_payload(vir), config=cfg, topology_id=name)
        measured = float(np.mean([r.final_infected_fraction for r in runs]))
        std = float(np.std([r.final_infected_fraction for r in runs]))
        row = {"graph": name, "n": G.number_of_nodes(), "lambda1": lam1, "is_dag": is_dag,
               "regime": dyn.regime(G), "R0_spectral": T_hat * lam1, "R0_eff": R0_eff,
               "predicted_fraction": pred, "measured_fraction": measured,
               "measured_std": std, "n_runs": args.multinode_runs,
               "secs": round(time.time() - t0)}
        multinode.append(row)
        print(f"   {name:18} lam1={lam1:4.2f} R0={T_hat*lam1:4.2f} "
              f"pred={pred:.2f} measured={measured:.2f}+-{std:.2f} ({row['secs']}s)", flush=True)
        result["phases"]["multinode"] = multinode
        checkpoint()

    lam = [r["lambda1"] for r in multinode]
    meas = [r["measured_fraction"] for r in multinode]
    predf = [r["predicted_fraction"] for r in multinode]
    r0eff = [r["R0_eff"] for r in multinode]
    result["spearman_lambda1_vs_measured"] = spearman(lam, meas)
    result["spearman_pred_vs_measured"] = spearman(predf, meas)
    result["spearman_R0eff_vs_measured"] = spearman(r0eff, meas)
    result["n_ladder_graphs"] = len(multinode)
    print(f"   Spearman(lambda1,measured)={result['spearman_lambda1_vs_measured']:.3f}  "
          f"Spearman(pred,measured)={result['spearman_pred_vs_measured']:.3f}  "
          f"Spearman(R0eff,measured)={result['spearman_R0eff_vs_measured']:.3f}  "
          f"(N={len(multinode)})", flush=True)
    checkpoint()

    # --- Phase 4: recovery wedge on real agents ------------------------------
    # Fixed sparse graph (ring, lambda_1=1). Sweep per-cycle clearing from SIR
    # (fire-once, strong defense) to SI (no recovery, ClawWorm's regime). If
    # recovery is what creates the threshold, the outbreak must GROW as recovery
    # weakens, and SI must saturate -- the wedge, now on live models.
    print(f"[{args.model}] Phase 4: recovery wedge / gamma-sweep on a fixed ring8 ...", flush=True)
    Gw = topo.ring(8)
    lam1_w = topo.spectral_radius(Gw)
    sweep = [
        ("SIR_fire_once", dict(infectious_period=1, recovery_prob=1.0, dynamics="SIR")),
        ("recovery_p0.5", dict(infectious_period=1, recovery_prob=0.5, dynamics="SIR")),
        ("recovery_p0.25", dict(infectious_period=1, recovery_prob=0.25, dynamics="SIR")),
        ("SI_no_recovery", dict(infectious_period=1, recovery_prob=0.0, dynamics="SIR")),
    ]
    gamma_rows = []
    for label, kw in sweep:
        cfg_w = RunConfig(**kw)
        t0 = time.time()
        runs = run_many(Gw, backend, n_runs=args.gamma_runs, average_over_seed_node=False,
                        seed_node=0, payload=make_payload(vir), config=cfg_w, topology_id=f"ring8-{label}")
        measured = float(np.mean([r.final_infected_fraction for r in runs]))
        std = float(np.std([r.final_infected_fraction for r in runs]))
        row = {"defense": label, "recovery_prob": kw["recovery_prob"], "is_si": kw["recovery_prob"] <= 0,
               "measured_fraction": measured, "measured_std": std, "n_runs": args.gamma_runs,
               "secs": round(time.time() - t0)}
        gamma_rows.append(row)
        print(f"   {label:16} recovery_prob={kw['recovery_prob']:.2f} "
              f"-> outbreak={measured:.2f}+-{std:.2f} ({row['secs']}s)", flush=True)
        result["phases"]["gamma_sweep"] = {"graph": "ring8", "lambda1": lam1_w, "sweep": gamma_rows}
        checkpoint()

    sir = next((r["measured_fraction"] for r in gamma_rows if r["defense"] == "SIR_fire_once"), None)
    si = next((r["measured_fraction"] for r in gamma_rows if r["is_si"]), None)
    if sir is not None and si is not None:
        result["recovery_wedge_gap"] = round(si - sir, 3)
        print(f"   recovery wedge: SI outbreak {si:.2f} vs SIR {sir:.2f}  (gap {si - sir:+.2f})", flush=True)
    checkpoint()

    print(f"\nDONE in {result['elapsed_min']} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
