"""
estimation_utils.py
===================
Small, dependency-light helpers shared by the estimation scripts
(3_estimate.py, 4_sensitivity.py, 6_triple_diff.py).

Purpose: factor out functions that were previously copy-pasted across
multiple estimation scripts. Keep this module to a few small numeric and
LaTeX helpers — anything heavier (loading panels, running pyfixest) belongs
in the scripts themselves.

Imported as:
    from estimation_utils import stars, shannon, n_common, berger_parker

Each script's directory (Code/) is on sys.path when the script runs, so
no path setup is required as long as this file lives next to the callers.
"""

import numpy as np
import pandas as pd


def cluster_jackknife_se(panel, formula, cluster_col, params, main_fit=None,
                          fixef_rm="singleton", verbose=False):
    """Literal cluster-jackknife (CR3J) variance for PPML.

    NOTE
    ----
    This is the *literal* leave-one-cluster-out jackknife. It differs from
    the `clubSandwich::vcov = "CR3"` estimator in R, which uses an
    approximate jackknife via a hat-matrix correction (I - H_gg)^{-1}. In
    high-leverage settings (top-cluster share >> 1/G), the literal jackknife
    is much more conservative than the approximate one because it measures
    the actual coefficient swing when the leverage-dominant cluster is
    dropped. MacKinnon-Nielsen-Webb (2023) call this CR3J.

    The project's primary CR3 row in main-text tables is produced via an R
    script (cluster_cr3.R) that uses clubSandwich's approximate CR3 with
    Satterthwaite/naive-t df. This helper is kept for independent audit and
    robustness only -- not used in the main pipeline.

    Procedure: refit the model G times, each time dropping one cluster. For
    each parameter in `params`, collect the leave-one-out coefficients
    beta_{(-g)} and compute

        V_CR3 = ((G-1)/G) * sum_g (beta_{(-g)} - mean(beta_{(-g)}))^2,
        SE   = sqrt(V_CR3),
        t    = beta_main / SE,
        p    = 2 * (1 - P(T_{G-1} <= |t|)).

    Notes
    -----
    - `vcov="iid"` is used for the refits because we only need the coefficient,
      not its SE. This is faster than re-clustering inside each leave-one-out.
    - Refits that fail (separation, collinearity after cluster removal) are
      silently skipped; `G` below refers to the count of successful refits.
    - Uses the t_{G-1} reference distribution (MacKinnon-Nielsen-Webb 2023
      recommend this over the normal for small G).

    Parameters
    ----------
    panel : pd.DataFrame
    formula : str           pyfixest formula string (including "| FE1 + FE2")
    cluster_col : str       name of the cluster variable
    params : list of str    coefficient names to return
    main_fit : optional     pre-fitted model; if None, this function fits one.
    fixef_rm : str          passed to pyfixest.fepois for the refits
    verbose : bool          print progress

    Returns
    -------
    dict mapping param -> {"se", "t", "pval", "df", "beta_main", "n_draws"}
    """
    import pyfixest as pf
    from scipy.stats import t as tdist

    if main_fit is None:
        main_fit = pf.fepois(formula, data=panel, vcov="iid",
                             fixef_rm=fixef_rm)
    coefnames = list(main_fit._coefnames)
    beta_main = {p: main_fit.coef().values[coefnames.index(p)]
                 for p in params if p in coefnames}

    clusters = sorted(panel[cluster_col].dropna().unique())
    if verbose:
        print(f"    [jackknife] {len(clusters)} clusters")

    draws = {p: [] for p in params}
    for g in clusters:
        sub = panel[panel[cluster_col] != g]
        try:
            fit_g = pf.fepois(formula, data=sub, vcov="iid",
                              fixef_rm=fixef_rm)
        except Exception as e:
            if verbose:
                print(f"    [jackknife] skip {g}: {type(e).__name__}")
            continue
        names_g = list(fit_g._coefnames)
        for p in params:
            if p in names_g:
                draws[p].append(fit_g.coef().values[names_g.index(p)])

    out = {}
    for p in params:
        d = np.array(draws[p])
        if len(d) < 2 or p not in beta_main:
            out[p] = {"se": np.nan, "t": np.nan, "pval": np.nan,
                      "df": 0, "beta_main": beta_main.get(p, np.nan),
                      "n_draws": len(d)}
            continue
        G = len(d)
        V = (G - 1) / G * float(np.sum((d - d.mean()) ** 2))
        se = float(np.sqrt(V))
        b = beta_main[p]
        tstat = b / se if se > 0 else np.nan
        df = G - 1
        pval = float(2 * (1 - tdist.cdf(abs(tstat), df))) if np.isfinite(tstat) else np.nan
        out[p] = {"se": se, "t": tstat, "pval": pval, "df": df,
                  "beta_main": b, "n_draws": G}
    return out


def stars(p):
    """LaTeX significance stars at conventional thresholds.

    Returns the empty string for NaN p (which can happen when a coefficient
    is dropped by collinearity), so the table cell renders cleanly.
    """
    if pd.isna(p):
        return ""
    if p < 0.01:
        return r"\sym{***}"
    if p < 0.05:
        return r"\sym{**}"
    if p < 0.10:
        return r"\sym{*}"
    return ""


def shannon(group, col="occurence"):
    """Shannon entropy H' = -sum(p log p) of `col` within `group`.

    Convention: returns NaN if the total is 0 (so downstream merges keep
    the cell flagged as "no data" rather than as a 0-diversity cell). The
    p > 0 mask handles the 0*log(0) = 0 edge case.
    """
    c = group[col].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    p = c / t
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def n_common(group, threshold=0.05, col="occurence"):
    """Number of species in `group` whose share of total `col` >= `threshold`.

    Default threshold of 5% matches the project convention for "common
    species" in the composition decomposition (Section 5.1).
    """
    c = group[col].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    return int(((c / t) >= threshold).sum())


def berger_parker(group, col="occurence"):
    """Berger-Parker dominance = max share of any single species in `group`.

    Bounded in [0, 1]. Conventional dominance index — close to 1 means one
    species dominates; close to 0 means even distribution.
    """
    c = group[col].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    return float(c.max() / t)
