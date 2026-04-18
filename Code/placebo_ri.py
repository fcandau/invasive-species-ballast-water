"""
placebo_ri.py
=============
Randomization-inference (Fisher permutation) placebo for the headline
continuous-DiD coefficients of Table 1 (Occurrence / Abundance / Shannon).

For each of B = 1,000 draws, permutes the observed sqrt(BWE_drift) values
across segments **within each year** (holding yearly totals fixed) and
re-estimates Equation 1. The distribution of permuted era-interaction
coefficients is the Fisher null; the p-value is the fraction of permuted
coefficients whose magnitude equals or exceeds the observed coefficient.

What this tests: whether the segment-specific spatial pattern of drift
exposure carries signal beyond what yearly aggregate volume plus
segment/year fixed effects can explain. If it does, the paper's
Lagrangian identification rests on genuine cross-segment variation,
not on aggregate volume.

Reference: Young (2019) QJE, "Channeling Fisher: Randomization Tests
and the Statistical Insignificance of Seemingly Significant
Experimental Results."

Reads : Data/Processed/D1_unified_segment_data.csv
Writes: Output/Appendix/placebo_ri_macros.tex
        console printout of permutation p-values

Runtime: ~15-30 min (1000 draws x 3 outcomes).
Usage:
    python Code/placebo_ri.py
    python Code/placebo_ri.py --draws 200    # fast preview
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

from estimation_utils import shannon

warnings.filterwarnings("ignore", message=".*singleton.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX  = ROOT / "Output" / "Appendix"
APPENDIX.mkdir(parents=True, exist_ok=True)

CLUSTER = "country_basin"
SEED    = 42

parser = argparse.ArgumentParser()
parser.add_argument("--draws", type=int, default=1000,
                    help="Number of permutation draws (default: 1000).")
args = parser.parse_args()
B = args.draws

# ==============================================================================
# Load the unified panel and build the same segment-year aggregates as Table 1
# ==============================================================================
print("=" * 70)
print(f"  placebo_ri.py — randomization inference, B = {B:,} draws")
print("=" * 70)

df = pd.read_csv(PROCESSED / "D1_unified_segment_data.csv")
for c in ("occurence", "bwe_drift", "mean_sst"):
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["segment_id"] = df["segment_id"].astype(str)
df["species"]    = df["species"].astype(str)
df = df.dropna(subset=["year", "occurence", "bwe_drift"])

df["sqrt_bwe"]         = np.sqrt(df["bwe_drift"].clip(lower=0))
df["exchange_era"]     = ((df["year"] >= 2012) & (df["year"] <= 2015)).astype(int)
df["treatment_era"]    = (df["year"] >= 2016).astype(int)
df["exchange_x_sqrt"]  = df["exchange_era"]  * df["sqrt_bwe"]
df["treatment_x_sqrt"] = df["treatment_era"] * df["sqrt_bwe"]

# Segment-year aggregates for abundance and Shannon
sy_sha = df.groupby(["segment_id", "year"]).apply(
    shannon, include_groups=False).reset_index(name="shannon")
sy_ab = df.groupby(["segment_id", "year"])["occurence"].sum().reset_index(
    name="total_abundance")

sy = df.groupby(["segment_id", "year"]).agg(
    sqrt_bwe=("sqrt_bwe", "first"),
    mean_sst=("mean_sst", "mean"),
    country_basin=(CLUSTER, "first"),
).reset_index()
sy = sy.merge(sy_ab, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")
# Era interactions at the segment-year level
sy["exchange_x_sqrt"]  = sy["sqrt_bwe"] * (
    (sy["year"] >= 2012) & (sy["year"] <= 2015)).astype(int)
sy["treatment_x_sqrt"] = sy["sqrt_bwe"] * (sy["year"] >= 2016).astype(int)

print(f"  species-level rows: {len(df):,}  segment-years: {len(sy):,}")


# ==============================================================================
# Helpers: fit PPML and return the two era-interaction coefficients
# ==============================================================================
def fit_occurrence(data):
    """Return (beta_exch, beta_treat) from the occurrence PPML.

    vcov="iid" is used here and in fit_segment_year because the Fisher
    permutation p-value depends only on point estimates, not on the
    analytical variance estimator. Point estimates with vcov="iid" are
    identical to the CRV1 country_basin spec in 3_estimate.py; only SEs
    differ, and SEs are not used by randomization inference. This saves
    a factor of 3-4 per fit across 1,000 draws.
    """
    try:
        f = pf.fepois(
            "occurence ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst "
            "| segment_id + species + year",
            data=data, vcov="iid", fixef_rm="singleton",
        )
        names = list(f._coefnames)
        vals = f.coef().values
        be = vals[names.index("exchange_x_sqrt")]
        bt = vals[names.index("treatment_x_sqrt")]
        return be, bt
    except Exception:
        return np.nan, np.nan

def fit_segment_year(data, outcome):
    try:
        f = pf.fepois(
            f"{outcome} ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst "
            f"| segment_id + year",
            data=data, vcov="iid", fixef_rm="singleton",
        )
        names = list(f._coefnames)
        vals = f.coef().values
        be = vals[names.index("exchange_x_sqrt")]
        bt = vals[names.index("treatment_x_sqrt")]
        return be, bt
    except Exception:
        return np.nan, np.nan


# ==============================================================================
# Observed coefficients
# ==============================================================================
print("\n--- Observed coefficients ---")
df_occ = df.dropna(subset=["occurence", "sqrt_bwe", "mean_sst", CLUSTER])
ac = sy.dropna(subset=["total_abundance", "sqrt_bwe", "mean_sst", CLUSTER])
sc = sy.dropna(subset=["shannon", "sqrt_bwe", "mean_sst", CLUSTER])

occ_obs   = fit_occurrence(df_occ)
abund_obs = fit_segment_year(ac, "total_abundance")
sha_obs   = fit_segment_year(sc, "shannon")

print(f"  Occurrence: exch={occ_obs[0]:+.4f}  treat={occ_obs[1]:+.4f}")
print(f"  Abundance:  exch={abund_obs[0]:+.4f}  treat={abund_obs[1]:+.4f}")
print(f"  Shannon:    exch={sha_obs[0]:+.4f}  treat={sha_obs[1]:+.4f}")


# ==============================================================================
# Permutation loop
# ==============================================================================
# Strategy: within each year, permute sqrt_bwe across segments on the
# species-level panel for occurrence, and on the segment-year panel for
# abundance/Shannon. The permutation respects year totals (all drift values
# observed in year t are redistributed across the year-t segments) so the
# null under which we reject is "assignment of drift to segments is
# uninformative given yearly totals and FE structure."
# ==============================================================================
print(f"\n--- Permutation loop (B = {B:,}) ---")
rng = np.random.default_rng(SEED)
t0 = time.time()

draws = {"occ": [], "abund": [], "sha": []}

# Build segment-year-level sqrt_bwe key; species-level panel inherits by merge.
# We permute at the segment-year level to preserve the mapping sqrt_bwe ←→
# (segment, year) that the species-level panel replicates.

for b in range(1, B + 1):
    # Permute sqrt_bwe within each year across segments in the segment-year key
    sy_perm = sy.copy()
    for yr, idx in sy.groupby("year").groups.items():
        perm = rng.permutation(sy.loc[idx, "sqrt_bwe"].values)
        sy_perm.loc[idx, "sqrt_bwe"] = perm
    sy_perm["exchange_x_sqrt"]  = sy_perm["sqrt_bwe"] * (
        (sy_perm["year"] >= 2012) & (sy_perm["year"] <= 2015)).astype(int)
    sy_perm["treatment_x_sqrt"] = sy_perm["sqrt_bwe"] * (
        sy_perm["year"] >= 2016).astype(int)

    # Species-level panel: merge the permuted sqrt_bwe back
    key = sy_perm[["segment_id", "year", "sqrt_bwe",
                   "exchange_x_sqrt", "treatment_x_sqrt"]].rename(columns={
        "sqrt_bwe": "sqrt_bwe_p",
        "exchange_x_sqrt": "exchange_x_sqrt_p",
        "treatment_x_sqrt": "treatment_x_sqrt_p",
    })
    df_perm = df.merge(key, on=["segment_id", "year"], how="left")
    df_perm = df_perm.rename(columns={
        "sqrt_bwe": "sqrt_bwe_orig",
        "exchange_x_sqrt": "exchange_x_sqrt_orig",
        "treatment_x_sqrt": "treatment_x_sqrt_orig",
    }).rename(columns={
        "sqrt_bwe_p": "sqrt_bwe",
        "exchange_x_sqrt_p": "exchange_x_sqrt",
        "treatment_x_sqrt_p": "treatment_x_sqrt",
    })
    df_perm_occ = df_perm.dropna(subset=["occurence", "sqrt_bwe", "mean_sst"])

    ac_perm = sy_perm.dropna(subset=["total_abundance", "sqrt_bwe", "mean_sst"])
    sc_perm = sy_perm.dropna(subset=["shannon", "sqrt_bwe", "mean_sst"])

    draws["occ"].append(fit_occurrence(df_perm_occ))
    draws["abund"].append(fit_segment_year(ac_perm, "total_abundance"))
    draws["sha"].append(fit_segment_year(sc_perm, "shannon"))

    if b % 50 == 0:
        el = (time.time() - t0) / 60
        eta = el * (B - b) / b
        print(f"    draw {b:>4}/{B}  elapsed {el:.1f} min  ETA {eta:.1f} min")


# ==============================================================================
# Fisher p-values
# ==============================================================================
def fisher_p(observed, draws_list, idx):
    arr = np.array([d[idx] for d in draws_list])
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or not np.isfinite(observed):
        return np.nan, 0
    p = float((np.abs(arr) >= abs(observed)).mean())
    return p, len(arr)

print("\n--- Fisher permutation p-values ---")
results = {}
for label, obs, key in [
    ("Occ",   occ_obs,   "occ"),
    ("Abund", abund_obs, "abund"),
    ("Sha",   sha_obs,   "sha"),
]:
    p_exch,  n_exch  = fisher_p(obs[0], draws[key], 0)
    p_treat, n_treat = fisher_p(obs[1], draws[key], 1)
    results[label] = {
        "obs_exch": obs[0], "p_exch": p_exch,
        "obs_treat": obs[1], "p_treat": p_treat,
        "n_valid": n_exch,
    }
    print(f"  {label}: exch b={obs[0]:+.4f} (RI p={p_exch:.3f}), "
          f"treat b={obs[1]:+.4f} (RI p={p_treat:.3f}), "
          f"valid draws={n_exch}/{B}")


# ==============================================================================
# Write macros
# ==============================================================================
def fmt_p(p):
    if np.isnan(p):
        return "--"
    # Lower bound given B draws: p cannot be reported below 1/B
    return f"{max(p, 1.0 / B):0.3f}"

lines = [
    "% Auto-generated by Code/placebo_ri.py",
    f"% Randomization-inference Fisher p-values, B = {B} permutations",
]
for label, nm in [("Occ", "Occ"), ("Abund", "Abund"), ("Sha", "Shannon")]:
    r = results[label]
    lines.append(f"\\renewcommand{{\\riP{nm}Exch}}{{{fmt_p(r['p_exch'])}}}")
    lines.append(f"\\renewcommand{{\\riP{nm}Treat}}{{{fmt_p(r['p_treat'])}}}")
lines.append(f"\\renewcommand{{\\riDraws}}{{{B}}}")

(APPENDIX / "placebo_ri_macros.tex").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")
print(f"\n  Saved: {APPENDIX / 'placebo_ri_macros.tex'}")
el = (time.time() - t0) / 60
print(f"  Total runtime: {el:.1f} min")
