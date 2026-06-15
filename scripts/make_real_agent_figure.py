"""Render the real-agent figure from one or more run_real_agents_v2 result files.

    python scripts/make_real_agent_figure.py                       # auto-discovers results/real_agents_v2_*.json

Two panels:
    (A) measured outbreak vs lambda_1 across the 8-graph ladder, per model, with the
        dyad-calibrated percolation prediction overlaid -- the Spearman(lambda_1, measured)
        result on REAL agents.
    (B) the recovery wedge: outbreak on a fixed sub-threshold ring as per-cycle recovery
        is removed (SIR -> SI), showing recovery is what suppresses the outbreak.

Writes results/figures/real_agents.png. Needs the [viz] extra (matplotlib).
"""

import argparse
import glob
import json
import os

from patient_zero import plotting

plotting.set_headless()
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#c1121f", "#1d4ed8", "#0f7b6c", "#7c3aed"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=None,
                    help="result JSONs; default = results/real_agents_v2_*.json")
    ap.add_argument("--out", default="results/figures/real_agents.png")
    args = ap.parse_args()

    paths = args.inputs or sorted(glob.glob("results/real_agents_v2_*.json"))
    runs = []
    for p in paths:
        try:
            with open(p) as fh:
                d = json.load(fh)
            if "multinode" in d.get("phases", {}):
                runs.append(d)
        except Exception:
            continue
    if not runs:
        print("no usable real-agent result files found")
        return 1

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.3))

    # ---- Panel A: measured vs lambda_1 (+ prediction) -----------------------
    for i, d in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        rows = sorted(d["phases"]["multinode"], key=lambda r: r["lambda1"])
        lam = [r["lambda1"] for r in rows]
        meas = [r["measured_fraction"] for r in rows]
        err = [r.get("measured_std", 0) for r in rows]
        pred = [r["predicted_fraction"] for r in rows]
        sp = d.get("spearman_lambda1_vs_measured")
        label = f"{d['model']}  (T̂={d.get('chosen_T_hat',0):.2f}, ρ={sp:.2f})"
        axL.errorbar(lam, meas, yerr=err, fmt="o-", color=c, capsize=3, lw=2,
                     ms=7, label=label, zorder=3)
        axL.plot(lam, pred, "x--", color=c, alpha=0.55, lw=1.3, ms=6, zorder=2)
    axL.set_xlabel("spectral radius  $\\lambda_1(A)$")
    axL.set_ylabel("outbreak fraction")
    axL.set_title("Real agents follow $R_0 = T\\cdot\\lambda_1$\n(solid = measured, dashed × = percolation prediction)",
                  fontsize=10.5)
    axL.set_ylim(0, 1.02)
    axL.grid(alpha=0.25)
    axL.legend(fontsize=8.2, loc="lower right", framealpha=0.9)
    axL.annotate("directed pipeline\n($\\lambda_1{=}0$, DAG reachability)", xy=(0, 0.53),
                 xytext=(0.55, 0.18), fontsize=7.6, color="#555",
                 arrowprops=dict(arrowstyle="->", color="#999", lw=0.9))

    # ---- Panel B: recovery wedge -------------------------------------------
    width = 0.8 / max(1, len(runs))
    labels = ["SIR\n(fire-once)", "recov\np=0.5", "recov\np=0.25", "SI\n(no recovery)"]
    xref = list(range(len(labels)))
    for i, d in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        gs = d.get("phases", {}).get("gamma_sweep")
        if not gs:
            continue
        sweep = gs["sweep"]
        vals = [s["measured_fraction"] for s in sweep]
        errs = [s.get("measured_std", 0) for s in sweep]
        xs = [x + (i - (len(runs) - 1) / 2) * width for x in xref]
        bars = axR.bar(xs, vals, width=width * 0.92, color=c, alpha=0.85,
                       yerr=errs, capsize=3, label=d["model"], zorder=3)
        # mark the SI vs SIR endpoints
        for b, s in zip(bars, sweep):
            if s.get("is_si"):
                b.set_hatch("//"); b.set_edgecolor("white")
    axR.set_xticks(xref)
    axR.set_xticklabels(labels, fontsize=8.4)
    axR.set_ylabel("outbreak fraction (fixed ring, $\\lambda_1{=}1$)")
    axR.set_title("The recovery wedge, on live agents\nremoving recovery (SI) saturates a sub-threshold graph",
                  fontsize=10.5)
    axR.set_ylim(0, 1.02)
    axR.grid(alpha=0.25, axis="y")
    axR.legend(fontsize=8.2, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}  ({len(runs)} model(s): {', '.join(d['model'] for d in runs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
