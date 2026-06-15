"""Render the paper figures from a saved decisive-experiment result.

    python scripts/make_figures.py                                  # defaults below
    python scripts/make_figures.py --in results/decisive_stochastic.json \
                                   --outdir results/figures --ext png

Loads ``results/decisive_<backend>.json`` (exactly ``ExperimentResult.to_dict()``)
and writes the four headline panels into ``results/figures/``:

    phase_boundary.<ext>          measured fraction vs R0 = T*lambda_1 (THE figure)
    predicted_vs_measured.<ext>   percolation-predicted vs measured, y=x + R^2
    family_auc.<ext>              per-family held-out AUC(R0) bars
    hub_augmented_chain.<ext>     confound control: fraction vs lambda_1 at fixed n

Needs the [viz] extra (matplotlib). Forces the Agg backend, so it runs headless.
"""

import argparse
import json
import os
import sys

# Force a non-interactive backend BEFORE pyplot is ever imported.
from patient_zero import plotting

plotting.set_headless()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="infile", default="results/decisive_stochastic.json",
                    help="saved ExperimentResult JSON (default: %(default)s)")
    ap.add_argument("--outdir", default="results/figures",
                    help="directory for the PNGs (default: %(default)s)")
    ap.add_argument("--ext", default="png", choices=["png", "pdf", "svg"],
                    help="figure file format (default: %(default)s)")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    if not os.path.exists(args.infile):
        print(f"error: result file not found: {args.infile}\n"
              f"  run:  python scripts/run_decisive_experiment.py", file=sys.stderr)
        return 2

    with open(args.infile, "r", encoding="utf-8") as fh:
        result = json.load(fh)

    written = plotting.render_all(result, args.outdir, headless=True,
                                  ext=args.ext, dpi=args.dpi)
    if not written:
        print("error: no figures were rendered (empty/incompatible result?)",
              file=sys.stderr)
        return 1
    print(f"wrote {len(written)} figures to {args.outdir}/")
    for name, path in written.items():
        print(f"  {name:<24} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
