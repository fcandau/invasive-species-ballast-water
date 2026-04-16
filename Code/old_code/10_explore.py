"""
10_explore.py
=============
Fast exploration script. Loads pre-built panels from disk and runs
PPML estimations without any spatial joins or particle simulation.

Reads:
  Data/Processed/D1_segment_data.csv          (Section 4, 2007-2015)
  Data/Processed/D1_unified_segment_data.csv  (Section 5, 2007-2019)

Outputs:
  Output/Tables/tab_D1_segments.tex       — Section 4 main table
  Output/Tables/tab_D1_composition.tex    — Section 4 composition
  Output/Tables/tab_D1_unified.tex        — Section 5 main table
  Output/Figures/fig_es_segments.png      — Section 4 event study (3 panels)
  Output/Figures/fig_es_unified.png       — Section 5 event study (3 panels)
  Output/Figures/fig_es_evenness.png      — Section 4 evenness ES

Usage:
  python Code/10_explore.py
  Runs in ~2 minutes (no spatial joins, no particles).
"""

import pandas as pd
import numpy as np
import pyfixest as pf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import time

warnings.filterwarnings("ignore", message=".*singleton.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")
warnings.filterwarnings("ignore", category=UserWarning)

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "Data" / "Processed"
TAB       = ROOT / "Output" / "Tables"
FIG       = ROOT / "Output" / "Figures"
APPENDIX  = ROOT / "Output" / "Appendix"
for d in [TAB, FIG, APPENDIX]:
    d.mkdir(parents=True, exist_ok=True)

REF_YEAR = 2011
SEED = 42
N_BOOT = 999


# ===========================================================================
# Helpers
# ===========================================================================

def run_ppml(data, dep_var, xvars, fe, cluster_col, label=""):
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe}"
    needed = [dep_var] + xvars + [cluster_col]
    fe_cols = [c.strip() for c in fe.split("+")]
    needed += fe_cols
    clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit = pf.fepois(formula, data=clean, vcov={"CRV1": cluster_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None
    result = {}
    for i, v in enumerate(fit._coefnames):
        result[v] = {"coef": fit.coef().values[i], "se": fit.se().values[i],
                      "pval": fit.pvalue().values[i]}
    result["_nobs"] = fit._N
    result["_label"] = label
    result["_mean_depvar"] = clean[dep_var].mean()
    result["_n_clusters"] = clean[cluster_col].nunique()
    c, s, p = result[xvars[0]]["coef"], result[xvars[0]]["se"], result[xvars[0]]["pval"]
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  === {label} === N={fit._N}, coef={c:.4f} ({s:.4f}) {star}")
    return result


def pairs_bootstrap_pval(data, dep_var, xvars, cluster_col, treat_var, fe, n_boot=N_BOOT, seed=SEED):
    needed = [dep_var] + xvars + [cluster_col] + [c.strip() for c in fe.split("+")]
    clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit0 = pf.fepois(f"{dep_var} ~ {' + '.join(xvars)} | {fe}",
                         data=clean, vcov={"CRV1": cluster_col}, fixef_rm="singleton")
        b_hat = fit0.coef()[treat_var]
        se_hat = fit0.se()[treat_var]
    except Exception:
        return None
    t_obs = abs(b_hat / se_hat)
    clusters = clean[cluster_col].unique()
    rng = np.random.default_rng(seed)
    t_boots = []
    for r in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        frames = []
        for j, c in enumerate(sampled):
            f = clean[clean[cluster_col] == c].copy()
            f[cluster_col] = f"{f[cluster_col].iloc[0]}_{j}"
            frames.append(f)
        boot_data = pd.concat(frames, ignore_index=True)
        try:
            fit_r = pf.fepois(f"{dep_var} ~ {' + '.join(xvars)} | {fe}",
                              data=boot_data, vcov={"CRV1": cluster_col}, fixef_rm="singleton")
            b_r = fit_r.coef()[treat_var]
            se_r = fit_r.se()[treat_var]
            t_boots.append(abs((b_r - b_hat) / se_r))
        except Exception:
            continue
    if len(t_boots) < 50:
        return None
    pval = np.mean(np.array(t_boots) >= t_obs)
    print(f"    Bootstrap p for {treat_var}: {pval:.3f} ({len(t_boots)}/{n_boot} reps)")
    return pval


def star_sym(p):
    if pd.isna(p): return ""
    if p < 0.01: return r"\sym{***}"
    elif p < 0.05: return r"\sym{**}"
    elif p < 0.10: return r"\sym{*}"
    return ""


def fmt_cell(result, var):
    if result is None or var not in result: return ("", "")
    c, s, p = result[var]["coef"], result[var]["se"], result[var]["pval"]
    return (f"{c:9.4f}{star_sym(p)}", f"({s:.4f})")


def nobs(result):
    return f"{int(result['_nobs']):,}" if result else ""


def extract_es(result, years, ref_year=REF_YEAR):
    rows = []
    for yr in years:
        if yr == ref_year:
            continue
        key = f"bwe_drift_x_{yr}"
        if key in result:
            b, s = result[key]["coef"], result[key]["se"]
            rows.append({"year": yr, "coef": b, "se": s,
                         "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
    rows.append({"year": ref_year, "coef": 0, "se": 0, "ci_lo": 0, "ci_hi": 0})
    return pd.DataFrame(rows).sort_values("year")


def plot_es_3panel(es_occ, es_na, es_sha, years, filepath, title_suffix="",
                   green_line=None):
    """Plot 3-panel event study: Occurrence, New Arrivals, Shannon."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    for ax, es, title in [(ax1, es_occ, "Occurrence"),
                           (ax2, es_na, "New Arrivals"),
                           (ax3, es_sha, "Shannon H'")]:
        if es is not None:
            ax.errorbar(es["year"], es["coef"],
                        yerr=[es["coef"] - es["ci_lo"], es["ci_hi"] - es["coef"]],
                        fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
        if green_line:
            ax.axvline(green_line, color="#4d9221", linewidth=1.0, linestyle="--",
                       alpha=0.7, label="BWTS adoption")
        ax.set_xlabel("Year")
        ax.set_title(title + title_suffix)
        ax.set_xticks(years)
        ax.tick_params(axis="x", rotation=45)

    ax1.set_ylabel(r"Coefficient on BWE$^{drift}$ $\times$ Year")
    if green_line:
        ax3.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filepath.name}")


# ===========================================================================
# Load panels
# ===========================================================================

t0 = time.time()
print("=" * 70)
print("  10_explore.py — Fast estimation from pre-built panels")
print("=" * 70)

# --- Section 4 panel (2007-2015) ---
print("\nLoading Section 4 panel...")
df = pd.read_csv(PROCESSED / "D1_segment_data.csv")
for col in ["occurence", "bwe_drift", "mean_sst", "shannon", "new_arrivals",
            "policy_x_bwe_drift", "trend_bwe", "richness"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
df["segment_id"] = df["segment_id"].astype(str)
df["species"] = df["species"].astype(str)

D1_YEARS = list(range(2007, 2016))
ES_YEARS_D1 = [y for y in D1_YEARS if y != REF_YEAR]

# Collapse to segment-year
agg_cols = {"occurence": "sum", "shannon": "first", "new_arrivals": "first",
            "bwe_drift": "first", "bwe_naive_300km": "first",
            "policy_x_bwe_drift": "first", "trend_bwe": "first",
            "mean_sst": "mean", "policy": "first", "year_c": "first",
            "iso3": "first", "has_port": "first", "richness": "first"}
agg_cols = {k: v for k, v in agg_cols.items() if k in df.columns}
df_sy = df.groupby(["segment_id", "year"]).agg(agg_cols).reset_index()

# Evenness
if "richness" in df_sy.columns:
    df_sy["evenness"] = np.where(
        df_sy["richness"] >= 2,
        df_sy["shannon"] / np.log(df_sy["richness"]),
        np.nan
    )
    df_sy["richness_count"] = df_sy["richness"]

print(f"  Species-level: {len(df):,} rows, {df['segment_id'].nunique()} segments")
print(f"  Segment-year: {len(df_sy):,} rows")

# --- Section 5 panel (2007-2019) ---
print("\nLoading Section 5 panel...")
panel = pd.read_csv(PROCESSED / "D1_unified_segment_data.csv")
for col in ["occurence", "bwe_drift", "mean_sst"]:
    panel[col] = pd.to_numeric(panel[col], errors="coerce")
panel["segment_id"] = panel["segment_id"].astype(str)
panel["species"] = panel["species"].astype(str)

D2_YEARS = list(range(2007, 2020))
ES_YEARS_D2 = [y for y in D2_YEARS if y != REF_YEAR]

# Compute Shannon with persistence filter
n_yrs = panel.groupby(["segment_id", "species"])["year"].transform("nunique")
persistent = panel[n_yrs >= 2].copy()
def _sha(g):
    c = g["occurence"].values.astype(float)
    t = c.sum()
    if t == 0: return np.nan
    p = c / t; p = p[p > 0]
    return -(p * np.log(p)).sum()
sy_sha = persistent.groupby(["segment_id", "year"]).apply(_sha).reset_index(name="shannon")

# New arrivals
sy_na = panel.groupby(["segment_id", "year"])["is_new"].sum().reset_index(name="new_arrivals")

# Build segment-year
sy = panel.groupby(["segment_id", "year"]).agg(
    bwe_drift=("bwe_drift", "first"), mean_sst=("mean_sst", "mean"),
    iso3=("iso3", "first"), policy=("policy", "first"),
    policy_x_bwe_drift=("policy_x_bwe_drift", "first"),
).reset_index()
sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")
sy = sy.merge(sy_na, on=["segment_id", "year"], how="left")

print(f"  Species-level: {len(panel):,} rows")
print(f"  Segment-year: {len(sy):,} rows, Shannon>0: {(sy['shannon'].dropna()>0).sum()}")


# ===========================================================================
# Section 4: Main table + Event studies
# ===========================================================================

print("\n" + "=" * 70)
print("SECTION 4: Exchange at Transit-Country Coastlines (2007-2015)")
print("=" * 70)

treat_var = "policy_x_bwe_drift"
fe_occ = "segment_id + year + species"
fe_py = "segment_id + year"
xvars = [treat_var, "bwe_drift", "mean_sst"]

# Main table
print("\n--- Main table ---")
res_occ = run_ppml(df, "occurence", xvars, fe_occ, "iso3", "Occ")
boot_occ = pairs_bootstrap_pval(df, "occurence", xvars, "iso3", treat_var, fe_occ)
res_na = run_ppml(df_sy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars, fe_py, "iso3", "NewArr")
res_sha = run_ppml(df_sy.dropna(subset=["shannon"]), "shannon", xvars, fe_py, "iso3", "Shannon")
boot_sha = pairs_bootstrap_pval(df_sy.dropna(subset=["shannon"]), "shannon", xvars, "iso3", treat_var, fe_py)

# Composition
print("\n--- Composition ---")
xvars_py = [treat_var, "bwe_drift", "mean_sst"]
res_rich = run_ppml(df_sy.dropna(subset=["richness_count"]), "richness_count", xvars_py, fe_py, "iso3", "Richness")
boot_rich = pairs_bootstrap_pval(df_sy.dropna(subset=["richness_count"]), "richness_count", xvars_py, "iso3", treat_var, fe_py)
even_data = df_sy[(df_sy["richness_count"] >= 2) & df_sy["evenness"].notna()].copy()
res_even = run_ppml(even_data, "evenness", xvars_py, fe_py, "iso3", "Evenness")
boot_even = pairs_bootstrap_pval(even_data, "evenness", xvars_py, "iso3", treat_var, fe_py)

# Event studies (3-panel)
print("\n--- Event studies ---")
for yr in ES_YEARS_D1:
    df[f"bwe_drift_x_{yr}"] = (df["year"] == yr).astype(float) * df["bwe_drift"]
    df_sy[f"bwe_drift_x_{yr}"] = (df_sy["year"] == yr).astype(float) * df_sy["bwe_drift"]

year_vars = [f"bwe_drift_x_{yr}" for yr in ES_YEARS_D1]
xvars_es = ["bwe_drift", "mean_sst"] + year_vars

res_es_occ = run_ppml(df, "occurence", xvars_es, fe_occ, "iso3", "ES Occ")
res_es_na = run_ppml(df_sy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_es, fe_py, "iso3", "ES NewArr")
res_es_sha = run_ppml(df_sy.dropna(subset=["shannon"]), "shannon", xvars_es, fe_py, "iso3", "ES Shannon")

es_occ = extract_es(res_es_occ, D1_YEARS) if res_es_occ else None
es_na = extract_es(res_es_na, D1_YEARS) if res_es_na else None
es_sha = extract_es(res_es_sha, D1_YEARS) if res_es_sha else None

plot_es_3panel(es_occ, es_na, es_sha, D1_YEARS,
               FIG / "fig_es_segments.png")


# ===========================================================================
# Section 5: Unified (2007-2019) table + Event studies
# ===========================================================================

print("\n" + "=" * 70)
print("SECTION 5: Persistence and Transition (2007-2019)")
print("=" * 70)

# Main table
print("\n--- Main table ---")
xvars_u = [treat_var, "bwe_drift", "mean_sst"]
res_u_occ = run_ppml(panel, "occurence", xvars_u, fe_occ, "iso3", "Unified Occ")
res_u_na = run_ppml(sy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_u, fe_py, "iso3", "Unified NewArr")
res_u_sha = run_ppml(sy.dropna(subset=["shannon"]), "shannon", xvars_u, fe_py, "iso3", "Unified Shannon")

# Event studies (3-panel)
print("\n--- Event studies ---")
for yr in ES_YEARS_D2:
    panel[f"bwe_drift_x_{yr}"] = (panel["year"] == yr).astype(float) * panel["bwe_drift"]
    sy[f"bwe_drift_x_{yr}"] = (sy["year"] == yr).astype(float) * sy["bwe_drift"]

year_vars_u = [f"bwe_drift_x_{yr}" for yr in ES_YEARS_D2]
xvars_es_u = ["bwe_drift", "mean_sst"] + year_vars_u

res_es_u_occ = run_ppml(panel, "occurence", xvars_es_u, fe_occ, "iso3", "ES Unified Occ")
res_es_u_na = run_ppml(sy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_es_u, fe_py, "iso3", "ES Unified NewArr")
res_es_u_sha = run_ppml(sy.dropna(subset=["shannon"]), "shannon", xvars_es_u, fe_py, "iso3", "ES Unified Shannon")

es_u_occ = extract_es(res_es_u_occ, D2_YEARS) if res_es_u_occ else None
es_u_na = extract_es(res_es_u_na, D2_YEARS) if res_es_u_na else None
es_u_sha = extract_es(res_es_u_sha, D2_YEARS) if res_es_u_sha else None

plot_es_3panel(es_u_occ, es_u_na, es_u_sha, D2_YEARS,
               FIG / "fig_es_unified.png", green_line=2015)


# ===========================================================================
# Summary
# ===========================================================================

elapsed = time.time() - t0
print(f"\n{'=' * 70}")
print(f"  10_explore.py complete in {elapsed/60:.1f} minutes")
print(f"{'=' * 70}")
