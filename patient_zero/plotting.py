"""Publication figures for the Patient Zero decisive experiment.

These functions render the four headline panels from an ``ExperimentResult``
(``patient_zero.experiment.ExperimentResult``) or, equivalently, from its saved
JSON dict (``results/decisive_<backend>.json`` -- exactly ``result.to_dict()``):

  1. ``plot_phase_boundary``   -- THE figure: measured final infected fraction
                                  vs R0 = T*lambda_1, with the R0=1 threshold line,
                                  points coloured saturate vs die-out.
  2. ``plot_predicted_vs_measured`` -- percolation-predicted vs measured saturation
                                  fraction, with the y=x line and the R^2 annotation.
  3. ``plot_family_auc``       -- per-family held-out AUC(R0) bar chart.
  4. ``plot_hub_augmented_chain`` -- the confound-control panel: measured fraction
                                  vs lambda_1 at FIXED node count n (agent-count is
                                  constant here by construction, so only lambda_1
                                  can explain the die-out -> saturate flip).

matplotlib is imported LAZILY (never at module import), so importing this module
needs only the core deps (numpy/networkx/scipy). Install the plotting extra with
``pip install -e ".[viz]"``. Call :func:`set_headless` before plotting in a
non-interactive / CI context to force the Agg backend.

Every plotting function accepts an optional ``ax`` (to compose subplots) and an
optional ``save_path`` (PNG/PDF/SVG -- inferred from the extension); each returns
the matplotlib ``Figure`` it drew into.
"""

from __future__ import annotations

from typing import Any

# Colour conventions shared across every panel (saturate = hot, die-out = cool).
COLOR_SAT = "#c0392b"      # crimson  -> saturate (R0 > 1)
COLOR_DIE = "#2c7fb8"      # steel    -> die-out  (R0 < 1)
COLOR_THRESH = "#222222"   # R0 = 1 reference line
COLOR_FIT = "#2c7fb8"      # y = x reference line


# --------------------------------------------------------------------------
# matplotlib plumbing (lazy, guarded)
# --------------------------------------------------------------------------


def set_headless() -> None:
    """Force the non-interactive Agg backend (call BEFORE any plotting).

    Safe to call repeatedly; used by ``scripts/make_figures.py`` and the smoke
    test so figures render with no display attached.
    """
    try:
        import matplotlib
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "matplotlib is required for plotting; install with "
            'pip install -e ".[viz]"'
        ) from exc
    matplotlib.use("Agg", force=True)


def _plt():
    """Return ``matplotlib.pyplot`` or raise a friendly install hint."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "matplotlib is required for plotting; install with "
            'pip install -e ".[viz]"'
        ) from exc
    return plt


def _ensure_ax(ax, figsize):
    """Return ``(fig, ax)``; create a new figure when ``ax`` is None."""
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _finish(fig, save_path, dpi: int):
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
# Input coercion (accept the dataclass OR its saved JSON dict)
# --------------------------------------------------------------------------


def _as_result_dict(result: Any) -> dict:
    """Coerce an ExperimentResult (or already-a-dict) to the JSON dict shape."""
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if isinstance(result, dict):
        return result
    raise TypeError(
        "expected an ExperimentResult or its to_dict() dict, got "
        f"{type(result).__name__}"
    )


def _outcomes(d: dict) -> list[dict]:
    outs = d.get("outcomes", [])
    if not outs:
        raise ValueError("result has no outcomes to plot")
    return outs


# --------------------------------------------------------------------------
# (1) THE phase-boundary figure
# --------------------------------------------------------------------------


def plot_phase_boundary(
    result: Any,
    *,
    ax=None,
    save_path: str | None = None,
    logx: bool = True,
    dpi: int = 150,
    figsize: tuple[float, float] = (6.4, 4.6),
):
    """Measured final infected fraction vs R0 = T*lambda_1 (the headline figure).

    A vertical dashed line marks the theoretical threshold R0 = 1; points are
    coloured by the measured saturate/die-out label, and the horizontal dotted
    line is the saturation cutoff. If the metrics carry an empirical 50% crossing
    it is drawn as a thin reference (an honest finite-size offset from R0 = 1).
    """
    d = _as_result_dict(result)
    outs = _outcomes(d)
    cutoff = float(d.get("cutoff", 0.5))
    metrics = d.get("metrics", {})

    R0 = [float(o["R0_pred"]) for o in outs]
    frac = [float(o["measured_fraction"]) for o in outs]
    sat = [int(o["measured_saturate"]) for o in outs]

    fig, ax = _ensure_ax(ax, figsize)
    die = [i for i, s in enumerate(sat) if s == 0]
    hit = [i for i, s in enumerate(sat) if s == 1]
    ax.scatter([R0[i] for i in die], [frac[i] for i in die], s=28, alpha=0.78,
               c=COLOR_DIE, edgecolors="none", label=f"die-out  (n={len(die)})")
    ax.scatter([R0[i] for i in hit], [frac[i] for i in hit], s=28, alpha=0.82,
               c=COLOR_SAT, edgecolors="none", label=f"saturate (n={len(hit)})")

    ax.axvline(1.0, color=COLOR_THRESH, ls="--", lw=1.4,
               label=r"$R_0 = 1$ (threshold)")
    ax.axhline(cutoff, color="0.6", ls=":", lw=1.0)

    crossing = metrics.get("empirical_crossing_R0")
    if crossing:
        ax.axvline(float(crossing), color=COLOR_SAT, ls="-.", lw=1.0, alpha=0.65,
                   label=f"empirical 50% crossing $R_0$={float(crossing):.2f}")

    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(r"$R_0 = T \cdot \lambda_1(A)$  (predicted, pre-registered)")
    ax.set_ylabel("measured final infected fraction")
    ax.set_ylim(-0.03, 1.03)

    auc = metrics.get("auc_R0_spectral")
    ci = metrics.get("auc_R0_ci95")
    title = "Topology-dependent epidemic threshold for prompt-injection contagion"
    if auc is not None:
        sub = f"held-out AUC$(R_0)$ = {float(auc):.3f}"
        if ci and len(ci) == 2:
            sub += f"  [{float(ci[0]):.3f}, {float(ci[1]):.3f}]"
        title += f"\n{sub}"
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    return _finish(fig, save_path, dpi)


# --------------------------------------------------------------------------
# (2) predicted-vs-measured saturation fraction
# --------------------------------------------------------------------------


def plot_predicted_vs_measured(
    result: Any,
    *,
    ax=None,
    save_path: str | None = None,
    dpi: int = 150,
    figsize: tuple[float, float] = (5.4, 5.2),
):
    """Percolation-predicted vs measured saturation fraction with the y=x line.

    Annotates R^2 and Spearman rho from the experiment metrics (recomputing a
    fallback R^2 if they are absent). Points coloured by measured label.
    """
    d = _as_result_dict(result)
    outs = _outcomes(d)
    metrics = d.get("metrics", {})

    pred = [float(o["pred_fraction"]) for o in outs]
    meas = [float(o["measured_fraction"]) for o in outs]
    sat = [int(o["measured_saturate"]) for o in outs]

    fig, ax = _ensure_ax(ax, figsize)
    die = [i for i, s in enumerate(sat) if s == 0]
    hit = [i for i, s in enumerate(sat) if s == 1]
    ax.scatter([pred[i] for i in die], [meas[i] for i in die], s=26, alpha=0.75,
               c=COLOR_DIE, edgecolors="none", label="die-out")
    ax.scatter([pred[i] for i in hit], [meas[i] for i in hit], s=26, alpha=0.8,
               c=COLOR_SAT, edgecolors="none", label="saturate")

    ax.plot([0, 1], [0, 1], color=COLOR_THRESH, ls="--", lw=1.2, label="$y = x$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("predicted saturation fraction (bond percolation)")
    ax.set_ylabel("measured final infected fraction")

    r2 = metrics.get("saturation_fraction_R2")
    if r2 is None:
        r2 = _r_squared(meas, pred)
    rho = metrics.get("saturation_fraction_spearman")
    txt = f"$R^2$ = {float(r2):.3f}"
    if rho is not None and rho == rho:  # not NaN
        txt += f"\nSpearman $\\rho$ = {float(rho):.3f}"
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.set_title("Percolation theory predicts the measured outbreak size", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    return _finish(fig, save_path, dpi)


def _r_squared(y_true, y_pred) -> float:
    import numpy as np
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


# --------------------------------------------------------------------------
# (3) per-family held-out AUC bar chart
# --------------------------------------------------------------------------


def plot_family_auc(
    result: Any,
    *,
    ax=None,
    save_path: str | None = None,
    dpi: int = 150,
    figsize: tuple[float, float] = (6.6, 4.2),
):
    """Per-family held-out AUC(R0) bar chart with the overall AUC and chance lines.

    Families with an undefined AUC (only one outcome class) are shown as an empty
    hatched bar at 0.5 and labelled ``n/a``.
    """
    d = _as_result_dict(result)
    metrics = d.get("metrics", {})
    by_family = metrics.get("by_family", {})
    if not by_family:
        raise ValueError("result metrics have no by_family AUC breakdown")

    items = sorted(by_family.items(), key=lambda kv: (
        kv[1].get("auc_R0") is None, -(kv[1].get("auc_R0") or 0.0)))
    fams = [k for k, _ in items]
    aucs = [v.get("auc_R0") for _, v in items]
    cells = [int(v.get("n_cells", 0)) for _, v in items]

    fig, ax = _ensure_ax(ax, figsize)
    ypos = list(range(len(fams)))
    for y, a in zip(ypos, aucs):
        if a is None:
            ax.barh(y, 0.5, color="white", edgecolor="0.5", hatch="//", height=0.66)
        else:
            ax.barh(y, float(a), color=COLOR_SAT if a >= 0.85 else "#e8a33d",
                    edgecolor="0.3", height=0.66)
    for y, a, c in zip(ypos, aucs, cells):
        label = "n/a" if a is None else f"{float(a):.3f}"
        xtext = 0.5 if a is None else float(a)
        ax.text(min(xtext + 0.01, 0.99), y, f"{label}  ({c} cells)",
                va="center", ha="left", fontsize=8)

    ax.axvline(0.5, color="0.5", ls=":", lw=1.0, label="chance (0.5)")
    overall = metrics.get("auc_R0_spectral")
    if overall is not None:
        ax.axvline(float(overall), color=COLOR_THRESH, ls="--", lw=1.3,
                   label=f"overall AUC = {float(overall):.3f}")
    ax.axvline(0.85, color="0.7", ls="-.", lw=0.9, label="acceptance (0.85)")

    ax.set_yticks(ypos)
    ax.set_yticklabels(fams, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel(r"held-out AUC$(R_0 = T\cdot\lambda_1)$ within family")
    ax.set_title("R0 ranks saturation within every held-out topology family", fontsize=10)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.grid(True, axis="x", ls=":", alpha=0.35)
    fig.tight_layout()
    return _finish(fig, save_path, dpi)


# --------------------------------------------------------------------------
# (4) hub-augmented-chain confound control
# --------------------------------------------------------------------------


def plot_hub_augmented_chain(
    result: Any,
    *,
    n: int | None = None,
    ax=None,
    save_path: str | None = None,
    dpi: int = 150,
    figsize: tuple[float, float] = (6.4, 4.6),
):
    """Measured fraction vs lambda_1 at FIXED n for the hub-augmented chain.

    This is the cleanest confound control (SRS P1): node count is held constant,
    so the agent-count baseline is at chance by construction and only the spectral
    radius lambda_1 can explain the die-out -> saturate flip. One line per
    infectivity level; the saturation cutoff is the dotted horizontal line, and
    (where T_used is known) the lambda_1 = 1/T threshold is a faint vertical tick.

    ``n`` selects the fixed node count; when None the n with the most hub points
    is used.
    """
    d = _as_result_dict(result)
    outs = _outcomes(d)
    cutoff = float(d.get("cutoff", 0.5))

    hub = [o for o in outs if o.get("family") == "hub_augmented_chain"]
    if not hub:
        raise ValueError("result has no hub_augmented_chain outcomes to plot")

    if n is None:
        counts: dict[int, int] = {}
        for o in hub:
            counts[int(o["n"])] = counts.get(int(o["n"]), 0) + 1
        n = max(counts, key=counts.get)
    rows = [o for o in hub if int(o["n"]) == int(n)]
    if not rows:
        raise ValueError(f"no hub_augmented_chain outcomes at n={n}")

    fig, ax = _ensure_ax(ax, figsize)
    levels = sorted({float(o["level"]) for o in rows})
    cmap = _plt().get_cmap("viridis")
    for li, lv in enumerate(levels):
        series = sorted((o for o in rows if float(o["level"]) == lv),
                        key=lambda o: float(o["lambda1"]))
        xs = [float(o["lambda1"]) for o in series]
        ys = [float(o["measured_fraction"]) for o in series]
        color = cmap(0.12 + 0.76 * (li / max(1, len(levels) - 1)))
        t_used = series[0].get("T_used")
        lbl = f"level T={float(t_used):.2f}" if t_used else f"level {lv:g}"
        ax.plot(xs, ys, "-o", color=color, ms=5, lw=1.6, label=lbl)
        # lambda_1 at which R0 = 1 for this level's transmissibility.
        if t_used and float(t_used) > 0:
            ax.axvline(1.0 / float(t_used), color=color, ls=":", lw=0.9, alpha=0.5)

    ax.axhline(cutoff, color="0.6", ls=":", lw=1.0, label=f"saturation cutoff {cutoff:g}")
    ax.set_xlabel(r"$\lambda_1(A)$  (swept by hub degree at fixed $n=%d$)" % int(n))
    ax.set_ylabel("measured final infected fraction")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(
        f"Hub-augmented chain (n={int(n)} fixed): only $\\lambda_1$ explains the flip",
        fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    return _finish(fig, save_path, dpi)


# --------------------------------------------------------------------------
# Render-all convenience (used by scripts/make_figures.py)
# --------------------------------------------------------------------------

#: filename stem -> plotting function, in paper order.
FIGURES = {
    "phase_boundary": plot_phase_boundary,
    "predicted_vs_measured": plot_predicted_vs_measured,
    "family_auc": plot_family_auc,
    "hub_augmented_chain": plot_hub_augmented_chain,
}


def render_all(
    result: Any,
    outdir: str,
    *,
    headless: bool = True,
    ext: str = "png",
    dpi: int = 150,
) -> dict[str, str]:
    """Render every panel to ``outdir`` and return ``{name: path}``.

    Closes each figure after saving to keep memory flat. With ``headless=True``
    the Agg backend is forced first so this is safe with no display attached.
    """
    import os

    if headless:
        set_headless()
    plt = _plt()
    os.makedirs(outdir, exist_ok=True)
    written: dict[str, str] = {}
    for name, fn in FIGURES.items():
        path = os.path.join(outdir, f"{name}.{ext}")
        try:
            fig = fn(result, save_path=path, dpi=dpi)
        except ValueError as exc:
            # A panel may be inapplicable (e.g. no hub family in a tiny result);
            # skip it rather than abort the whole render.
            print(f"  [skip] {name}: {exc}")
            continue
        written[name] = path
        plt.close(fig)
    return written
