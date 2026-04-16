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
