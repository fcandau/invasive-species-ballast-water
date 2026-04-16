"""
referee2_replicate_main.py
Independent Python replication of the merged sqrt(BWE) specification.
Referee 2 cross-language replication — does NOT import the author's code.

Reads: Data/Processed/D1_unified_segment_data.csv (author's processed panel)
Writes: Code/replication/referee2_results_python.csv

Companion to:
  - referee2_replicate_main.R (R via fixest)
  - referee2_replicate_main.do (Stata via ppmlhdfe/reghdfe)
"""

import pandas as pd
import numpy as np
import pyfixest as pf
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "Data" / "Processed" / "D1_unified_segment_data.csv"
OUT = ROOT / "Code" / "replication" / "referee2_results_python.csv"

print("=" * 72)
print("  Referee 2 — Python replication (pyfixest)")
print("=" * 72)
print(f"  Input: {DATA}")

# ---------------------------------------------------------------------------
# Load panel (independent of author code)
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA)
for c in ["occurence", "bwe_drift", "mean_sst"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["segment_id"] = df["segment_id"].astype(str)
df["species"] = df["species"].astype(str)

# Construct sqrt BWE + era interactions (mirrors 4_estimate.py recipe)
df["sqrt_bwe"] = np.sqrt(df["bwe_drift"])
df["exchange_era"] = ((df["year"] >= 2012) & (df["year"] <= 2015)).astype(int)
df["treatment_era"] = (df["year"] >= 2016).astype(int)
df["exchange_x_sqrt"] = df["exchange_era"] * df["sqrt_bwe"]
df["treatment_x_sqrt"] = df["treatment_era"] * df["sqrt_bwe"]

print(f"  Rows: {len(df):,}")
print(f"  Segments: {df['segment_id'].nunique()}")
print(f"  Countries: {df['iso3'].nunique()}")
print(f"  Species: {df['species'].nunique()}")

# ---------------------------------------------------------------------------
# Segment-year indicators
# ---------------------------------------------------------------------------

# Shannon with persistence filter (species observed in >=2 years)
n_yrs = df.groupby(["segment_id", "species"])["year"].transform("nunique")
persistent = df[n_yrs >= 2].copy()

def _shannon(g):
    c = g["occurence"].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    p = c / t
    p = p[p > 0]
    return -(p * np.log(p)).sum()

sy_sha = persistent.groupby(["segment_id", "year"]).apply(
    _shannon, include_groups=False).reset_index(name="shannon")

# Richness
sy_rich = df.groupby(["segment_id", "year"])["species"].nunique().reset_index(
    name="richness")

# Total abundance
sy_abund = df.groupby(["segment_id", "year"])["occurence"].sum().reset_index(
    name="total_abundance")

# N common (share >= 5%)
def _ncom(g):
    c = g["occurence"].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    return int(((c / t) >= 0.05).sum())

sy_ncom = df.groupby(["segment_id", "year"]).apply(
    _ncom, include_groups=False).reset_index(name="n_common")

# Berger-Parker = max(p_i)
def _bp(g):
    c = g["occurence"].values.astype(float)
    t = c.sum()
    if t == 0:
        return np.nan
    return c.max() / t

sy_bp = df.groupby(["segment_id", "year"]).apply(
    _bp, include_groups=False).reset_index(name="berger_parker")

# Build segment-year panel
sy = df.groupby(["segment_id", "year"]).agg(
    sqrt_bwe=("sqrt_bwe", "first"),
    mean_sst=("mean_sst", "mean"),
    iso3=("iso3", "first"),
    exchange_x_sqrt=("exchange_x_sqrt", "first"),
    treatment_x_sqrt=("treatment_x_sqrt", "first"),
).reset_index()
sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_rich, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_abund, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_ncom, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_bp, on=["segment_id", "year"], how="left")

# ---------------------------------------------------------------------------
# Regressions (mirror 4_estimate.py)
# ---------------------------------------------------------------------------
xvars = ["exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe", "mean_sst"]

specs = [
    ("Occurrence",   df,                                  "occurence",       "segment_id + year + species", pf.fepois),
    ("Abundance",    sy.dropna(subset=["total_abundance"]),"total_abundance", "segment_id + year",           pf.fepois),
    ("Shannon",      sy.dropna(subset=["shannon"]),        "shannon",         "segment_id + year",           pf.fepois),
    ("Richness",     sy.dropna(subset=["richness"]),       "richness",        "segment_id + year",           pf.fepois),
    ("NCommon",      sy.dropna(subset=["n_common"]),       "n_common",        "segment_id + year",           pf.fepois),
    ("BergerParker", sy.dropna(subset=["berger_parker"]),  "berger_parker",   "segment_id + year",           pf.feols),
]

rows = []
for name, data, dv, fe, fn in specs:
    formula = f"{dv} ~ " + " + ".join(xvars) + f" | {fe}"
    fit = fn(formula, data=data.dropna(subset=xvars + [dv]),
             vcov={"CRV1": "iso3"}, fixef_rm="singleton")
    rows.append({
        "spec": name,
        "exch_b": fit.coef()["exchange_x_sqrt"],
        "exch_se": fit.se()["exchange_x_sqrt"],
        "exch_p": fit.pvalue()["exchange_x_sqrt"],
        "treat_b": fit.coef()["treatment_x_sqrt"],
        "treat_se": fit.se()["treatment_x_sqrt"],
        "treat_p": fit.pvalue()["treatment_x_sqrt"],
        "nobs": int(fit._N),
    })

py = pd.DataFrame(rows)
py.to_csv(OUT, index=False)
print("\n" + py.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x)
))
print(f"\n  Saved: {OUT}")
