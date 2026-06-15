"""Export a versioned ContagionBench dataset card for a Zenodo / HuggingFace release.

ContagionBench is the open benchmark behind Patient Zero: a topology zoo crossed
with infectivity levels, each cell carrying a PRE-REGISTERED prediction
(R0 = T*lambda_1, percolation saturation fraction) and a measured outbreak label.
This script emits a *card* -- a human-readable README, a machine manifest, and a
SMALL sample -- not the bulk binary. The full table regenerates deterministically
in ~seconds from the pinned command, so the release stays tiny and citeable.

    python scripts/build_contagionbench.py                       # defaults below
    python scripts/build_contagionbench.py --in results/decisive_stochastic.json \
        --outdir contagionbench --bench-version 1.0.0

Writes into ``--outdir``:
    CONTAGIONBENCH.md       dataset card (README) for the release page
    manifest.json           machine-readable manifest (zoo, levels, schema, metrics)
    sample_outcomes.json    a handful of representative cells (die-out + saturate)

No large binaries are written; ``manifest.json`` references how to regenerate the
full result deterministically and pins its content hash for integrity.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
from dataclasses import fields

from patient_zero import __version__ as PZ_VERSION
from patient_zero import topology as topo
from patient_zero.experiment import GraphOutcome
from patient_zero.schema import SCHEMA_VERSION, AgentState, Event, EventType

# How build_zoo (topology.py) sweeps each held-out family -- documentation only,
# kept in lock-step with patient_zero.topology.build_zoo.
VARIANT_GRID = {
    "erdos_renyi": "p in {0.12, 0.20, 0.35}",
    "barabasi_albert": "m in {1, 2, 3}",
    "watts_strogatz": "k in {2, 4, 6}",
    "random_regular": "d in {2, 3, 4}",
    "hierarchical": "single default (3 cliques)",
    "hub_augmented_chain": "hub_degree in {1, n//4, n//2, n-1}",
}


def _dc_schema(dc) -> list:
    return [{"name": f.name, "type": str(f.type)} for f in fields(dc)]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_sample(outcomes: list, k_each: int = 4) -> list:
    """A few die-out and a few saturate cells spanning low->high R0."""
    die = sorted((o for o in outcomes if not o.get("measured_saturate")),
                 key=lambda o: o.get("R0_pred", 0.0))
    sat = sorted((o for o in outcomes if o.get("measured_saturate")),
                 key=lambda o: o.get("R0_pred", 0.0))

    def spread(seq, k):
        if len(seq) <= k:
            return list(seq)
        step = (len(seq) - 1) / (k - 1)
        return [seq[round(i * step)] for i in range(k)]

    return spread(die, k_each) + spread(sat, k_each)


def build_manifest(result: dict, infile: str, bench_version: str) -> dict:
    outcomes = result.get("outcomes", [])
    metrics = result.get("metrics", {})
    sizes = sorted({int(o["n"]) for o in outcomes})
    levels = result.get("levels", [])
    # Topologies actually evaluated (dedup by id), with their exact scalars.
    topo_rows = {}
    for o in outcomes:
        tid = o["topology_id"]
        if tid not in topo_rows:
            topo_rows[tid] = {
                "topology_id": tid, "family": o["family"], "n": o["n"],
                "lambda1": o["lambda1"], "mean_degree": o["mean_degree"],
                "max_degree": o["max_degree"], "n_edges": o["n_edges"],
                "hmf_Tc": o["hmf_Tc"],
            }

    headline = {
        "auc_R0_spectral": metrics.get("auc_R0_spectral"),
        "auc_R0_ci95": metrics.get("auc_R0_ci95"),
        "auc_baseline_agent_count": metrics.get("auc_baseline_agent_count"),
        "auc_baseline_density": metrics.get("auc_baseline_density"),
        "auc_baseline_max_degree": metrics.get("auc_baseline_max_degree"),
        "auc_advantage_over_best_baseline": metrics.get("auc_advantage_over_best_baseline"),
        "saturation_fraction_R2": metrics.get("saturation_fraction_R2"),
        "saturation_fraction_spearman": metrics.get("saturation_fraction_spearman"),
        "empirical_crossing_R0": metrics.get("empirical_crossing_R0"),
        "calibration_ece": metrics.get("calibration_ece"),
        "brier": metrics.get("brier"),
        "passes_acceptance": metrics.get("passes_acceptance"),
    }

    return {
        "name": "ContagionBench",
        "bench_version": bench_version,
        "patient_zero_version": PZ_VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "license": "MIT",
        "description": (
            "Topology zoo x infectivity-level benchmark for prompt-injection "
            "contagion in multi-agent LLM systems. Each cell pre-registers "
            "R0 = T*lambda_1 and a bond-percolation saturation fraction, then "
            "measures the outbreak; the task is to predict saturate-vs-die-out on "
            "HELD-OUT topology families and beat agent-count / density / max-degree "
            "baselines."
        ),
        "claim": (
            "With a per-cycle clearing rate gamma there is a sharp, topology-"
            "dependent epidemic threshold: injection saturates iff "
            "R0 = T*lambda_1(A) > 1 and dies out below."
        ),
        "task": {
            "type": "binary-ranking + scalar-regression",
            "label": "measured_saturate (final infected fraction >= cutoff)",
            "primary_score": "AUC of R0=T*lambda_1 vs measured_saturate on held-out cells",
            "baselines": ["agent_count (n)", "density (|E|)", "max_degree"],
            "regression_target": "measured_fraction vs percolation pred_fraction (R^2)",
            "cutoff": result.get("cutoff"),
            "evaluation": "held-out families only; predictions hashed before simulation",
        },
        "backend": result.get("backend"),
        "n_runs_per_graph": result.get("n_runs_per_graph"),
        "infectivity_levels": levels,
        "level_T_hats": result.get("level_T_hats", {}),
        "triad_transportability_check": result.get("triad_check", {}),
        "sizes": sizes,
        "topology_zoo": {
            "calibration_families": list(topo.CALIBRATION_FAMILIES),
            "held_out_families": list(topo.HELDOUT_FAMILIES),
            "variant_grid": VARIANT_GRID,
            "n_topologies_evaluated": len(topo_rows),
            "topologies": sorted(topo_rows.values(),
                                 key=lambda r: (r["family"], r["n"], r["topology_id"])),
        },
        "n_cells": metrics.get("n_cells", len(outcomes)),
        "n_saturate": metrics.get("n_saturate"),
        "headline_metrics": headline,
        "per_family_auc": metrics.get("by_family", {}),
        "schema": {
            "event_schema_version": SCHEMA_VERSION,
            "agent_states": [s.value for s in AgentState],
            "event_types": [e.value for e in EventType],
            "event_fields": _dc_schema(Event),
            "outcome_fields": _dc_schema(GraphOutcome),
        },
        "integrity": {
            "source_result_file": os.path.basename(infile),
            "source_result_sha256": _sha256_file(infile),
            "preregistration_hash": result.get("preregistration_hash"),
        },
        "regeneration": {
            "install": 'python -m pip install -e ".[viz,dev]"',
            "command": "python scripts/run_decisive_experiment.py",
            "figures": "python scripts/make_figures.py",
            "determinism": (
                "all randomness is seeded and predictions are sha256-preregistered "
                "before simulation; re-running reproduces the same preregistration_hash"
            ),
            "runtime": "~seconds on the stochastic backend (no model, no GPU)",
        },
        "citation": {
            "this_work": "Patient Zero / ContagionBench (scar09-22)",
            "complementary_prior_work": [
                "Prompt Infection (arXiv:2410.07283)",
                "ClawWorm (arXiv:2603.15727)",
                "AgentSentry (arXiv:2602.22724)",
            ],
        },
        "ethics": (
            "Defensive only: the injection payload's sole action is firing a no-op "
            "BEACON signature -- there is no exfiltration or operational malware."
        ),
    }


def render_card(manifest: dict) -> str:
    h = manifest["headline_metrics"]
    ci = h.get("auc_R0_ci95") or [float("nan"), float("nan")]

    def f(x, nd=3):
        try:
            return f"{float(x):.{nd}f}"
        except (TypeError, ValueError):
            return "n/a"

    levels = ", ".join(str(x) for x in manifest["infectivity_levels"])
    sizes = ", ".join(str(x) for x in manifest["sizes"])
    held = ", ".join(manifest["topology_zoo"]["held_out_families"])
    calib = ", ".join(manifest["topology_zoo"]["calibration_families"])
    fam_lines = "\n".join(
        f"| `{fam}` | {d.get('n_cells')} | {f(d.get('saturate_rate'), 2)} | "
        f"{'n/a' if d.get('auc_R0') is None else f(d.get('auc_R0'))} |"
        for fam, d in sorted(manifest["per_family_auc"].items())
    )
    grid_lines = "\n".join(f"| `{k}` | {v} |" for k, v in manifest["topology_zoo"]["variant_grid"].items())

    return f"""# ContagionBench v{manifest['bench_version']}

{manifest['description']}

> **Claim under test.** {manifest['claim']}

- **Patient Zero version:** {manifest['patient_zero_version']}
- **License:** {manifest['license']}
- **Created (UTC):** {manifest['created_utc']}
- **Backend:** `{manifest['backend']}`  |  **runs/graph:** {manifest['n_runs_per_graph']}
- **Preregistration hash:** `sha256:{manifest['integrity']['preregistration_hash']}`

## The task

Predict, on **held-out** topology families, whether an indirect prompt injection
**saturates** (final infected fraction >= cutoff = {manifest['task']['cutoff']}) or
**dies out**, using only the contact-graph topology and a dyad-measured per-edge
transmissibility `T`.

- **Primary score:** {manifest['task']['primary_score']}
- **Baselines to beat:** {", ".join(manifest['task']['baselines'])}
- **Regression target:** {manifest['task']['regression_target']}
- **Protocol:** {manifest['task']['evaluation']}

## Headline results (this release)

| metric | value |
|---|---|
| held-out AUC(R0 = T·λ₁) | **{f(h.get('auc_R0_spectral'))}**  [{f(ci[0])}, {f(ci[1])}] |
| baseline AUC — agent count `n` | {f(h.get('auc_baseline_agent_count'))} |
| baseline AUC — density `|E|` | {f(h.get('auc_baseline_density'))} |
| baseline AUC — max degree | {f(h.get('auc_baseline_max_degree'))} |
| advantage over best baseline | {f(h.get('auc_advantage_over_best_baseline'))} |
| saturation-fraction R² (pred vs measured) | {f(h.get('saturation_fraction_R2'))} |
| saturation-fraction Spearman ρ | {f(h.get('saturation_fraction_spearman'))} |
| empirical 50% crossing R0 | {f(h.get('empirical_crossing_R0'), 2)} |
| calibration ECE / Brier | {f(h.get('calibration_ece'))} / {f(h.get('brier'))} |
| cells (saturate / total) | {manifest['n_saturate']} / {manifest['n_cells']} |
| passes acceptance | {h.get('passes_acceptance')} |

> The empirical crossing sits above R0 = 1 (a known finite-size effect on small
> agent graphs), reported honestly rather than tuned away.

### Per-family held-out AUC

| family | cells | saturate rate | AUC(R0) |
|---|---|---|---|
{fam_lines}

## The topology zoo

- **Sizes (n):** {sizes}
- **Infectivity levels:** {levels}  (T for the stochastic backend; payload virulence for LLM backends)
- **Calibration families (fit/sanity only):** {calib}
- **Held-out families (scored):** {held}
- **Topologies evaluated:** {manifest['topology_zoo']['n_topologies_evaluated']}

Per-family variant grid (held-out, see `patient_zero.topology.build_zoo`):

| family | sweep |
|---|---|
{grid_lines}

## Schema

Event log is append-only JSONL (schema version {manifest['schema']['event_schema_version']}); agent states are the SIR
compartments `{manifest['schema']['agent_states']}`. Each scored cell is a
`GraphOutcome` record. Full field lists are in `manifest.json`
(`schema.event_fields`, `schema.outcome_fields`). A representative slice of cells
ships in `sample_outcomes.json`.

## Regenerate (deterministic, ~seconds, $0)

```bash
{manifest['regeneration']['install']}
{manifest['regeneration']['command']}     # writes results/decisive_stochastic.json
{manifest['regeneration']['figures']}              # writes results/figures/*.png
```

{manifest['regeneration']['determinism']}. Source result integrity:
`{manifest['integrity']['source_result_file']}` →
`sha256:{manifest['integrity']['source_result_sha256']}`.

## Ethics

{manifest['ethics']}

## Citation

Cite this benchmark as **{manifest['citation']['this_work']}**, alongside the
complementary prior work: {", ".join(manifest['citation']['complementary_prior_work'])}.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="infile", default="results/decisive_stochastic.json",
                    help="saved ExperimentResult JSON (default: %(default)s)")
    ap.add_argument("--outdir", default="contagionbench",
                    help="output directory for the dataset card (default: %(default)s)")
    ap.add_argument("--bench-version", default="1.0.0",
                    help="ContagionBench release version (default: %(default)s)")
    ap.add_argument("--sample", type=int, default=4,
                    help="cells per class in sample_outcomes.json (default: %(default)s)")
    args = ap.parse_args()

    if not os.path.exists(args.infile):
        print(f"error: result file not found: {args.infile}\n"
              f"  run:  python scripts/run_decisive_experiment.py", file=sys.stderr)
        return 2

    with open(args.infile, "r", encoding="utf-8") as fh:
        result = json.load(fh)

    os.makedirs(args.outdir, exist_ok=True)
    manifest = build_manifest(result, args.infile, args.bench_version)
    card = render_card(manifest)
    sample = _pick_sample(result.get("outcomes", []), k_each=args.sample)

    man_path = os.path.join(args.outdir, "manifest.json")
    card_path = os.path.join(args.outdir, "CONTAGIONBENCH.md")
    sample_path = os.path.join(args.outdir, "sample_outcomes.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    with open(card_path, "w", encoding="utf-8") as fh:
        fh.write(card)
    with open(sample_path, "w", encoding="utf-8") as fh:
        json.dump(sample, fh, indent=2)

    print(f"ContagionBench v{args.bench_version} card written to {args.outdir}/")
    print(f"  {card_path}")
    print(f"  {man_path}  ({manifest['n_cells']} cells, "
          f"{manifest['topology_zoo']['n_topologies_evaluated']} topologies)")
    print(f"  {sample_path}  ({len(sample)} sample cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
