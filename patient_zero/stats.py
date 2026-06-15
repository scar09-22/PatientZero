"""Referee-proof inferential statistics for the decisive experiment (SRS FR-A5).

The base analyzer reports a bootstrap AUC CI and a hard-coded sigmoid calibration.
A skeptical reviewer will push on three things, and this module answers each:

  1. "Non-overlapping bootstrap CIs is not a test." -> ``delong_test`` gives the
     proper DeLong (1988) test for two CORRELATED ROC-AUCs (same cases scored two
     ways), returning the AUC difference, its variance, a z-statistic and a
     two-sided p-value, so we can claim "R0 significantly beats density".

  2. "Your cells are not independent -- four T-levels share one graph." ->
     ``cluster_bootstrap_auc_ci`` resamples whole GRAPHS (clusters), not cells,
     widening the CI to honestly reflect the number of independent topologies.

  3. "Your empirical crossing is 1.64, not 1.0 -- the law is broken." ->
     ``finite_size_crossing`` estimates the 50%-crossing R0 separately per graph
     size n and extrapolates n->infinity (a 1/n finite-size scaling), showing the
     offset shrinks toward 1.0 -- a finite-size effect, not a broken law.

  4. "You hard-coded the calibration centre at R0=1." -> ``fit_calibration`` FITS
     P(saturate) on R0 (logistic or isotonic; centre is estimated, not assumed)
     and reports ECE/Brier on the fitted probabilities (in-sample and k-fold
     out-of-fold).

Pure numpy + stdlib (no scipy/networkx/sklearn needed); every return value is a
native float/int/bool/list/dict so it round-trips through ``json.dump``.
"""

from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------
# Small dependency-free helpers (kept local so this module needs only numpy)
# --------------------------------------------------------------------------


def _normal_sf(z: float) -> float:
    """Upper-tail standard-normal survival function via erfc (no scipy)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _rankdata(x) -> np.ndarray:
    """Average ('fractional') ranks, 1-based, with ties shared."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.empty(0)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    for val in np.unique(x):
        idx = np.where(x == val)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return ranks


def _roc_auc(scores, labels) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (tie-aware). Mirrors analyzer.roc_auc."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(scores)
    sum_ranks_pos = float(ranks[labels == 1].sum())
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _spearman(a, b) -> float:
    a = _rankdata(a)
    b = _rankdata(b)
    if len(a) < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a ** 2).sum()) * float((b ** 2).sum()))
    if denom <= 1e-12:
        return float("nan")
    return float((a * b).sum() / denom)


def _ece(probs, labels, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width bins). Mirrors analyzer.expected_calibration_error."""
    probs = np.asarray(probs, float)
    labels = np.asarray(labels, int)
    if len(probs) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (probs >= edges[b]) & (probs < edges[b + 1])
        else:
            mask = (probs >= edges[b]) & (probs <= edges[b + 1])
        if mask.sum() == 0:
            continue
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        ece += (mask.sum() / len(probs)) * abs(conf - acc)
    return float(ece)


def _brier(probs, labels) -> float:
    probs = np.asarray(probs, float)
    labels = np.asarray(labels, float)
    if len(probs) == 0:
        return float("nan")
    return float(np.mean((probs - labels) ** 2))


def _isotonic_increasing(y, w=None) -> np.ndarray:
    """Non-decreasing isotonic fit of ``y`` (already ordered by x) via PAVA."""
    y = np.asarray(y, float)
    n = len(y)
    if n == 0:
        return np.empty(0)
    if w is None:
        w = np.ones(n)
    else:
        w = np.asarray(w, float)
    vals: list[float] = []
    wts: list[float] = []
    cnts: list[int] = []
    for i in range(n):
        vals.append(float(y[i]))
        wts.append(float(w[i]))
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-1] + wts[-2]
            v2 = (vals[-1] * wts[-1] + vals[-2] * wts[-2]) / w2
            c2 = cnts[-1] + cnts[-2]
            vals[-2:] = [v2]
            wts[-2:] = [w2]
            cnts[-2:] = [c2]
    out = np.empty(n, float)
    pos = 0
    for v, c in zip(vals, cnts):
        out[pos:pos + c] = v
        pos += c
    return out


def _crossing_from_curve(x_sorted, y_curve, cutoff: float):
    """First x at which a (sorted-x) non-decreasing curve reaches ``cutoff``.

    Linearly interpolates between the bracketing points; returns ``None`` if the
    curve never reaches the cutoff, and x[0] if it is already above at the start.
    """
    x_sorted = np.asarray(x_sorted, float)
    y_curve = np.asarray(y_curve, float)
    above = np.where(y_curve >= cutoff)[0]
    if len(above) == 0:
        return None
    j = int(above[0])
    if j == 0:
        return float(x_sorted[0])
    x0, x1 = float(x_sorted[j - 1]), float(x_sorted[j])
    y0, y1 = float(y_curve[j - 1]), float(y_curve[j])
    if y1 == y0:
        return float(x1)
    t = (cutoff - y0) / (y1 - y0)
    return float(x0 + t * (x1 - x0))


# --------------------------------------------------------------------------
# (1) DeLong's test for two correlated ROC-AUCs
# --------------------------------------------------------------------------


def _delong_components(scores, labels):
    """Return (auc, V10, V01, m, n): structural components (DeLong 1988)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos = s[y == 1]
    neg = s[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return float("nan"), np.empty(0), np.empty(0), m, n
    diff = pos[:, None] - neg[None, :]
    psi = (diff > 0).astype(float) + 0.5 * (diff == 0)
    v10 = psi.mean(axis=1)   # per-positive placement value
    v01 = psi.mean(axis=0)   # per-negative placement value
    return float(psi.mean()), v10, v01, m, n


def delong_test(scores_a, scores_b, labels) -> dict:
    """DeLong test comparing two CORRELATED ROC-AUCs on the SAME labelled cases.

    ``scores_a`` is the predictor of interest (e.g. R0 = T*lambda_1) and
    ``scores_b`` a baseline (e.g. edge count). Both are scored over the same
    cases with the same ``labels`` so the two AUCs are correlated; DeLong gives
    the variance of their difference from the placement-value (structural)
    covariance, hence a real significance test rather than CI overlap.

    Returns a dict with ``auc_a``, ``auc_b``, ``auc_diff = auc_a - auc_b``,
    ``var_diff``, ``z`` and two-sided ``p_value`` (``auc_a`` higher and p small
    => a beats b). Native python floats throughout.
    """
    y = np.asarray(labels, int)
    auc_a, v10a, v01a, m, n = _delong_components(scores_a, y)
    auc_b, v10b, v01b, _, _ = _delong_components(scores_b, y)
    base = {"auc_a": auc_a, "auc_b": auc_b,
            "auc_diff": (auc_a - auc_b) if not (math.isnan(auc_a) or math.isnan(auc_b)) else float("nan"),
            "n_pos": int(m), "n_neg": int(n)}
    if m < 2 or n < 2:
        base.update({"var_diff": float("nan"), "z": float("nan"), "p_value": float("nan")})
        return base

    V10 = np.vstack([v10a, v10b])            # (2, m)
    V01 = np.vstack([v01a, v01b])            # (2, n)
    S10 = np.cov(V10)                        # 2x2, ddof=1 -> divides by (m-1)
    S01 = np.cov(V01)
    S = S10 / m + S01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    diff = float(auc_a - auc_b)

    if var_diff > 1e-18:
        z = diff / math.sqrt(var_diff)
        p = 2.0 * _normal_sf(abs(z))
        p = float(min(1.0, max(0.0, p)))
    else:
        # Degenerate (e.g. identical predictors, or one predictor perfectly
        # separates and the other shares its components): no spread in the
        # difference. Either an exact tie (p=1) or a deterministic gap (p=0).
        if abs(diff) < 1e-12:
            z, p = 0.0, 1.0
        else:
            z = math.copysign(float("inf"), diff)
            p = 0.0
        var_diff = max(var_diff, 0.0)

    base.update({"var_diff": var_diff, "z": float(z), "p_value": float(p)})
    return base


def delong_vs_baselines(r0_scores, labels, baselines: dict) -> dict:
    """Run ``delong_test`` of R0 against each named baseline score vector.

    ``baselines`` maps name -> score list (e.g. {"density": [...], ...}).
    Returns {name: delong_test(...)} for every baseline.
    """
    return {name: delong_test(r0_scores, scores, labels) for name, scores in baselines.items()}


# --------------------------------------------------------------------------
# (2) Cluster / graph-aware bootstrap AUC CI
# --------------------------------------------------------------------------


def cluster_bootstrap_auc_ci(
    scores, labels, cluster_ids, *, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
) -> dict:
    """Bootstrap AUC CI that resamples whole CLUSTERS, respecting non-independence.

    Cells that share a graph (same ``cluster_id``) are correlated, so the naive
    cell-level bootstrap understates uncertainty. Here each replicate draws
    ``G`` clusters with replacement (G = number of distinct clusters) and pools
    all of their cells, so the effective sample size is the number of
    independent GRAPHS, not cells. When every cell is its own cluster this
    reduces exactly to the ordinary bootstrap.

    Returns a dict with the point ``auc``, ``ci_low``/``ci_high`` (percentile),
    ``width``, ``n_clusters``, ``n_cells`` and the effective bootstrap count.
    """
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    groups: dict = {}
    for i, c in enumerate(cluster_ids):
        groups.setdefault(c, []).append(i)
    keys = list(groups.keys())
    index_lists = [np.asarray(groups[k], int) for k in keys]
    G = len(keys)
    point = _roc_auc(scores, labels)
    rng = np.random.default_rng(seed)

    aucs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, G, G)
        idx = np.concatenate([index_lists[c] for c in chosen]) if G else np.empty(0, int)
        a = _roc_auc(scores[idx], labels[idx])
        if not math.isnan(a):
            aucs.append(a)

    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)
    if len(aucs) >= 2:
        lo = float(np.percentile(aucs, lo_pct))
        hi = float(np.percentile(aucs, hi_pct))
    else:
        lo = hi = float("nan")
    return {
        "auc": point,
        "ci_low": lo,
        "ci_high": hi,
        "width": (hi - lo) if not (math.isnan(lo) or math.isnan(hi)) else float("nan"),
        "n_clusters": int(G),
        "n_cells": int(len(scores)),
        "n_boot_effective": int(len(aucs)),
        "alpha": float(alpha),
    }


# --------------------------------------------------------------------------
# (3) Finite-size analysis of the empirical 50%-crossing R0
# --------------------------------------------------------------------------


def _crossing_for_cells(r0, frac, cutoff):
    """Isotonic-smoothed 50%-crossing R0 for a set of (R0, fraction) cells."""
    r0 = np.asarray(r0, float)
    frac = np.asarray(frac, float)
    if len(r0) < 2:
        return None
    order = np.argsort(r0, kind="mergesort")
    xs = r0[order]
    ys = _isotonic_increasing(frac[order])
    return _crossing_from_curve(xs, ys, cutoff)


def finite_size_crossing(
    r0, measured_fraction, n, *, cutoff: float = 0.5,
) -> dict:
    """Empirical 50%-crossing R0 per graph size n, plus a 1/n finite-size trend.

    For each distinct size the (R0, measured_fraction) cells are isotonically
    smoothed and the R0 at which the fraction first reaches ``cutoff`` is read
    off. A finite outbreak needs R0 a bit above 1 to saturate on a small graph,
    so the crossing sits above 1 and should fall toward 1 as n grows. We fit
    ``crossing(n) = a + b*(1/n)`` by least squares; the intercept ``a`` is the
    n->infinity extrapolated crossing (~1.0 supports the law as a finite-size
    effect, F2's escape hatch only if it were topology-dependent instead).

    Returns ``per_size`` (list of {n, n_cells, crossing_R0}), the global pooled
    crossing, the trend slope/intercept vs 1/n, the Spearman correlation between
    n and crossing, and a ``converges_toward_one`` flag.
    """
    r0 = np.asarray(r0, float)
    frac = np.asarray(measured_fraction, float)
    n = np.asarray(n, int)

    per_size = []
    for size in sorted(set(int(v) for v in n)):
        mask = n == size
        cross = _crossing_for_cells(r0[mask], frac[mask], cutoff)
        per_size.append({
            "n": int(size),
            "n_cells": int(mask.sum()),
            "crossing_R0": (float(cross) if cross is not None else None),
        })

    global_crossing = _crossing_for_cells(r0, frac, cutoff)

    valid = [(p["n"], p["crossing_R0"]) for p in per_size if p["crossing_R0"] is not None]
    slope = intercept = extrapolated = float("nan")
    spear = float("nan")
    converges = False
    if len(valid) >= 2:
        sizes_v = np.array([v[0] for v in valid], float)
        cross_v = np.array([v[1] for v in valid], float)
        inv_n = 1.0 / sizes_v
        # crossing = intercept + slope*(1/n); intercept = n->inf limit.
        slope, intercept = np.polyfit(inv_n, cross_v, 1)
        slope = float(slope)
        intercept = float(intercept)
        extrapolated = intercept
        spear = _spearman(sizes_v, cross_v)
        converges = bool(0.7 <= extrapolated <= 1.4 and slope > 0.0)

    return {
        "cutoff": float(cutoff),
        "per_size": per_size,
        "global_crossing_R0": (float(global_crossing) if global_crossing is not None else None),
        "trend_slope_vs_inv_n": slope,
        "extrapolated_crossing_R0": extrapolated,
        "spearman_n_vs_crossing": spear,
        "converges_toward_one": converges,
    }


# --------------------------------------------------------------------------
# (4) Fitted calibration of P(saturate) on R0 (centre estimated, not assumed)
# --------------------------------------------------------------------------


def _fit_logistic(x, y, *, ridge: float = 1e-3, max_iter: int = 200, tol: float = 1e-9):
    """Ridge-regularised logistic regression (IRLS) on a single feature x.

    The mild ridge keeps the slope finite under (near-)perfect separation, which
    is common here because R0 separates saturate/die-out cleanly. Returns
    (intercept, slope).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])          # (N, 2)
    beta = np.zeros(2)
    reg = ridge * np.array([0.0, 1.0])                  # penalise slope only
    H_reg = ridge * np.diag([0.0, 1.0])
    for _ in range(max_iter):
        eta = X @ beta
        eta = np.clip(eta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-9, None)
        g = X.T @ (p - y) + reg * beta
        Hess = (X * w[:, None]).T @ X + H_reg
        try:
            step = np.linalg.solve(Hess, g)
        except np.linalg.LinAlgError:
            break
        beta_new = beta - step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return float(beta[0]), float(beta[1])


def _logistic_predict(intercept, slope, x):
    eta = np.clip(intercept + slope * np.asarray(x, float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-eta))


def _isotonic_calibrate_fit(x_train, y_train):
    """Fit isotonic calibration; return (x_unique_sorted, prob_curve)."""
    x_train = np.asarray(x_train, float)
    y_train = np.asarray(y_train, float)
    order = np.argsort(x_train, kind="mergesort")
    xs = x_train[order]
    ys = _isotonic_increasing(y_train[order])
    # collapse duplicate x to keep the interpolation grid strictly increasing
    ux, inv = np.unique(xs, return_inverse=True)
    curve = np.array([ys[inv == k].mean() for k in range(len(ux))], float)
    curve = _isotonic_increasing(curve)  # re-impose monotonicity after averaging
    return ux, curve


def _isotonic_calibrate_predict(ux, curve, x_eval):
    if len(ux) == 0:
        return np.full(len(np.atleast_1d(x_eval)), float("nan"))
    return np.interp(np.asarray(x_eval, float), ux, curve, left=curve[0], right=curve[-1])


def _kfold_indices(n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n), k)


def fit_calibration(
    r0, labels, *, method: str = "logistic", n_bins: int = 10,
    cv_folds: int = 5, seed: int = 0, ridge: float = 1e-3,
) -> dict:
    """Fit P(saturate) on R0 and report ECE/Brier on the fitted probabilities.

    The centre of the calibration is ESTIMATED, not pinned at R0=1: ``logistic``
    fits sigmoid(a + b*log R0) (so the implied crossing exp(-a/b) is reported and
    can be compared to 1.0), and ``isotonic`` fits a monotone step calibration.

    Reports in-sample ``ece``/``brier`` and, when feasible, k-fold out-of-fold
    ``ece_cv``/``brier_cv`` (the honest, non-optimistic numbers a referee wants).
    """
    r0 = np.asarray(r0, float)
    y = np.asarray(labels, int)
    n = len(r0)
    x = np.log(np.clip(r0, 1e-6, None))   # log so R0=1 maps to feature 0

    intercept = slope = fitted_crossing = float("nan")
    if method == "logistic":
        intercept, slope = _fit_logistic(x, y, ridge=ridge)
        probs = _logistic_predict(intercept, slope, x)
        if abs(slope) > 1e-9:
            fitted_crossing = float(math.exp(-intercept / slope))
    elif method == "isotonic":
        ux, curve = _isotonic_calibrate_fit(r0, y)
        probs = _isotonic_calibrate_predict(ux, curve, r0)
        c = _crossing_from_curve(ux, curve, 0.5)
        fitted_crossing = float(c) if c is not None else float("nan")
    else:
        raise ValueError(f"unknown calibration method {method!r}; use 'logistic' or 'isotonic'")

    ece = _ece(probs, y, n_bins=n_bins)
    brier = _brier(probs, y)

    # k-fold out-of-fold calibration (only if both classes present & enough data)
    ece_cv = brier_cv = float("nan")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    k = min(cv_folds, n_pos, n_neg)
    if k >= 2 and n >= 2 * k:
        oof = np.full(n, np.nan)
        ok = True
        for fold in _kfold_indices(n, k, seed):
            train = np.setdiff1d(np.arange(n), fold)
            if len(np.unique(y[train])) < 2:
                ok = False
                break
            if method == "logistic":
                a, b = _fit_logistic(x[train], y[train], ridge=ridge)
                oof[fold] = _logistic_predict(a, b, x[fold])
            else:
                ux, curve = _isotonic_calibrate_fit(r0[train], y[train])
                oof[fold] = _isotonic_calibrate_predict(ux, curve, r0[fold])
        if ok and not np.any(np.isnan(oof)):
            ece_cv = _ece(oof, y, n_bins=n_bins)
            brier_cv = _brier(oof, y)

    return {
        "method": method,
        "intercept": (float(intercept) if not math.isnan(intercept) else None),
        "slope": (float(slope) if not math.isnan(slope) else None),
        "fitted_crossing_R0": (float(fitted_crossing) if not math.isnan(fitted_crossing) else None),
        "ece": ece,
        "brier": brier,
        "ece_cv": (float(ece_cv) if not math.isnan(ece_cv) else None),
        "brier_cv": (float(brier_cv) if not math.isnan(brier_cv) else None),
        "n": int(n),
        "n_saturate": n_pos,
    }


# --------------------------------------------------------------------------
# One-call bundle for experiment._score (keeps the integration a single line)
# --------------------------------------------------------------------------


def referee_proof_metrics(
    r0_scores, labels, measured_fraction, sizes, cluster_ids, baselines: dict,
    *, cutoff: float = 0.5, n_boot: int = 2000, seed: int = 0,
    calibration_method: str = "logistic", alpha: float = 0.05,
) -> dict:
    """Bundle all four referee-proof analyses for the experiment summary/JSON.

    Returns NEW metric keys only (no collision with existing analyzer keys):
    ``delong_vs_baselines``, ``significantly_beats_all_baselines``,
    ``auc_R0_cluster_ci95``, ``auc_R0_cluster_bootstrap``,
    ``finite_size_crossing`` and ``calibration_fit``.
    """
    delong = delong_vs_baselines(r0_scores, labels, baselines)
    sig = bool(delong) and all(
        (not math.isnan(d["p_value"])) and d["p_value"] < 0.05 and d["auc_diff"] > 0.0
        for d in delong.values()
    )
    cluster = cluster_bootstrap_auc_ci(
        r0_scores, labels, cluster_ids, n_boot=n_boot, seed=seed, alpha=alpha,
    )
    fss = finite_size_crossing(r0_scores, measured_fraction, sizes, cutoff=cutoff)
    calib = fit_calibration(r0_scores, labels, method=calibration_method, seed=seed)
    return {
        "delong_vs_baselines": delong,
        "significantly_beats_all_baselines": sig,
        "auc_R0_cluster_ci95": [cluster["ci_low"], cluster["ci_high"]],
        "auc_R0_cluster_bootstrap": cluster,
        "finite_size_crossing": fss,
        "calibration_fit": calib,
    }
