"""Reproduce the full evidence bundle with one command (SRS section 10 / NFR-3).

    python scripts/run_decisive_experiment.py            # stochastic, fast, no model
    python scripts/run_decisive_experiment.py --backend ollama --model llama3.2:3b

Runs FOUR experiments and saves results/ + (optionally) figures:
  1. decisive          -- R0=T*lambda_1 predicts saturate/die-out on a held-out zoo
                          (T-aware baselines, DeLong, graph-clustered CI).
  2. spectral-isolation-- fixed <k>/|E|, swept lambda_1: isolates the spectral radius.
  3. recovery-contrast -- SI (no recovery) saturates sub-threshold graphs; SIR does
                          not: recovery is what creates the threshold (the ClawWorm gap).
  4. gamma-sweep       -- raising the defense gamma flips saturate->die-out at a
                          FIXED graph, tracking R0_eff across 1.
"""

import argparse
import json
import os

from patient_zero import experiment as exp
from patient_zero.backends.base import make_backend
from patient_zero.orchestrator import RunConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="stochastic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--levels", type=float, nargs="+", default=None)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 25, 40])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figures", action="store_true", help="render PNG figures after the run")
    ap.add_argument("--quick", action="store_true", help="skip the controlled side-experiments")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    kwargs = {}
    if args.model and not args.backend.startswith("stoch"):
        kwargs["model"] = args.model
    backend = make_backend(args.backend, **kwargs)

    # 1. The decisive experiment.
    result = exp.run_decisive_experiment(
        backend, levels=args.levels, sizes=tuple(args.sizes),
        n_runs_per_graph=args.runs, dyad_trials=args.trials,
        config=RunConfig(), progress=True,
    )
    print(exp.summarize(result))
    tag = args.backend.replace("-", "_")
    main_path = os.path.join(args.outdir, f"decisive_{tag}.json")
    exp.save_experiment(result, main_path)
    print(f"\nsaved: {main_path}")

    if not args.quick:
        # 2-4. Controlled experiments that isolate the spectral radius and the
        # recovery/defense mechanism (stochastic engine; fast, model-free).
        print("\n--- controlled experiments ---")
        iso = exp.run_spectral_isolation_experiment(n=60, mean_degree=4.0, steps=9, T=0.3, n_runs=60)
        print(f"spectral isolation : Spearman(lambda1, outbreak)={iso['spearman_lambda1_vs_outbreak']:.3f} "
              f"at fixed <k> (spread {iso['mean_degree_spread']:.0e}) / |E| (spread {iso['edge_count_spread']}); "
              f"isolated={iso['spectral_isolated']}")
        rc = exp.run_recovery_contrast(sizes=(25, 40), T=0.22, n_runs_per_graph=30)
        print(f"recovery contrast  : sub-critical saturate-rate  SI={rc['SI']['subcritical_saturate_rate']:.2f} "
              f"vs SIR={rc['SIR']['subcritical_saturate_rate']:.2f}; "
              f"recovery_creates_threshold={rc['recovery_creates_threshold']}")
        gs = exp.run_gamma_sweep(n=30, T=0.6, n_runs=50)
        print(f"gamma defense sweep: predicted gamma_c={gs['predicted_critical_gamma']:.2f}, "
              f"empirical flip at gamma={gs['empirical_flip_gamma']}")
        bundle = {"spectral_isolation": iso, "recovery_contrast": rc, "gamma_sweep": gs}
        side_path = os.path.join(args.outdir, f"controlled_{tag}.json")
        with open(side_path, "w") as fh:
            json.dump(bundle, fh, indent=2)
        print(f"saved: {side_path}")

    if args.figures:
        try:
            from patient_zero import plotting
            figdir = os.path.join(args.outdir, "figures")
            plotting.render_all(result.to_dict(), figdir)
            print(f"figures: {figdir}/")
        except Exception as exc:  # pragma: no cover
            print(f"(figures skipped: {exc})")


if __name__ == "__main__":
    main()
