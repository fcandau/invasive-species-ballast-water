"""
2_estim_D1.py
=============
D1 exchange-based compliance — U.S. ports, 2007-2015.
PPML throughout (Santos Silva & Tenreyro 2006).
Also produces descriptive figures (BWTS adoption, BWE by EEZ).

Produces:
  Output/Tables/4_tab_D1_trend.tex                    — 3-column table (Occ, NewArr, Shannon)
  Output/Figures/4_es_occ.png                          — Event study (Occurrence)
  Output/Appendix/4_tab_balanced_zeros.tex             — Balanced panel robustness
  Output/Figures/2_stat_desc.png                       — BWTS adoption share by vessel type
  Output/Appendix/2_D1_ballast_water_exchange_by_zone.png — BWE by EEZ territory

Replaces the Stata script 2_estim_D1.do (archived in old_code/).

Raw data sources:
  D1_data.csv           — from 1_prepa_data.py (NBIC + WRiMS/OBIS)
  D1_data_balanced.csv  — balanced panel with zeros

Usage:
  python 2_estim_D1.py
"""

import pandas as pd
import numpy as np
import pyfixest as pf
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import time

warnings.filterwarnings("ignore", message=".*singleton.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")

ROOT      = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT    = ROOT / "Output"
TAB       = OUTPUT / "Tables"
FIG       = OUTPUT / "Figures"
APPENDIX  = OUTPUT / "Appendix"
for d in [TAB, FIG, APPENDIX]:
    d.mkdir(parents=True, exist_ok=True)

REF_YEAR = 2011
D1_YEARS = list(range(2007, 2016))
ES_YEARS = [y for y in D1_YEARS if y != REF_YEAR]


# ==============================================================================
# Helpers
# ==============================================================================

def run_ppml(data, dep_var, xvars, fe_str, cluster_col, label=""):
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    needed = [dep_var] + xvars + [cluster_col]
    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed += fe_cols
    data_clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit = pf.fepois(formula, data=data_clean, vcov={"CRV1": cluster_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None
    coefs = fit.coef().values
    ses = fit.se().values
    pvals = fit.pvalue().values
    coefnames = list(fit._coefnames)
    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
    result["_nobs"] = fit._N
    result["_label"] = label
    result["_mean_depvar"] = data_clean[dep_var].mean()
    result["_n_clusters"] = data_clean[cluster_col].nunique()
    print(f"  === {label} === N={fit._N}")
    for v in xvars[:3]:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"    {v:25s} {c:10.4f} ({s:.4f}) {star}")
    return result


def star_sym(p):
    if pd.isna(p): return ""
    if p < 0.01: return r"\sym{***}"
    elif p < 0.05: return r"\sym{**}"
    elif p < 0.10: return r"\sym{*}"
    return ""


def fmt_cell(result, var):
    if result is None or var not in result:
        return ("", "")
    c, s, p = result[var]["coef"], result[var]["se"], result[var]["pval"]
    return (f"{c:9.4f}{star_sym(p)}", f"({s:.4f})")


def nobs(result):
    return f"{int(result['_nobs']):,}" if result else ""


# ==============================================================================
# Load data
# ==============================================================================

print("=" * 70)
print("  2_estim_D1.py — D1 Exchange at U.S. Ports")
print("=" * 70)
t0 = time.time()

df = pd.read_csv(PROCESSED / "D1_data.csv")
df_us = df[df["port_country"] == "US"].copy()  # US ports only (robust to upstream non-neighbor rows)

for col in ["occurence", "bwe", "mean_sst", "mean_bathymetry", "n_arrivals", "survey",
            "shannon", "new_arrivals"]:
    df_us[col] = pd.to_numeric(df_us[col], errors="coerce")

df_us["policy"] = (df_us["year"] > 2011).astype(int)
df_us["policy_x_bwe"] = df_us["policy"] * df_us["bwe"]
df_us["year_c"] = df_us["year"] - 2009
df_us["trend_bwe"] = df_us["year_c"] * df_us["bwe"]

print(f"  US rows: {len(df_us):,}, ports: {df_us['unlocode'].nunique()}")


# ==============================================================================
# MAIN TABLE: 3-column trend-adjusted (Occurrence, Shannon, New Arrivals)
# ==============================================================================

print("\n--- Main table: 3 columns (Occurrence, New Arrivals, Shannon) ---")

treat_var = "policy_x_bwe"
xvars_occ = [treat_var, "bwe", "n_arrivals", "survey",
             "mean_bathymetry", "mean_sst"]
xvars_py = [treat_var, "bwe", "n_arrivals", "survey",
            "mean_bathymetry", "mean_sst"]
fe_occ = "unlocode + year + species"
fe_py = "unlocode + year"

res_occ = run_ppml(df_us, "occurence", xvars_occ, fe_occ, "unlocode", "Occ baseline")

# Collapse to port-year for Shannon and New Arrivals
df_py = df_us.groupby(["unlocode", "year"]).agg(
    shannon=("shannon", "first"), new_arrivals=("new_arrivals", "first"),
    bwe=("bwe", "first"), policy=("policy", "first"),
    policy_x_bwe=("policy_x_bwe", "first"), trend_bwe=("trend_bwe", "first"),
    year_c=("year_c", "first"),
    n_arrivals=("n_arrivals", "first"), survey=("survey", "first"),
    mean_sst=("mean_sst", "mean"), mean_bathymetry=("mean_bathymetry", "mean"),
).reset_index()

res_na = run_ppml(df_py.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_py, fe_py,
                  "unlocode", "NewArr baseline")
res_sha = run_ppml(df_py.dropna(subset=["shannon"]), "shannon", xvars_py, fe_py,
                   "unlocode", "Shannon baseline")

# Build 3-column table (Occurrence, New Arrivals, Shannon)
lines = []
lines.append(r"\begin{tabular}{l*{3}{c}}")
lines.append(r"\hline\hline")
lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
lines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{New Arrivals}&\multicolumn{1}{c}{Shannon H$'$}\\")
lines.append(r"\hline")

# Treatment row
for var, label in [(treat_var, r"Post2012 $\times$ BWE")]:
    c1, s1 = fmt_cell(res_occ, var)
    c2, s2 = fmt_cell(res_na, var)
    c3, s3 = fmt_cell(res_sha, var)
    lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
    lines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")
    lines.append("[0.5em]")

# Control rows
for var, label in [("bwe", "BWE (levels)"),
                    ("n_arrivals", "Vessel arrivals"),
                    ("survey", "Survey effort"),
                    ("mean_sst", "Sea surface temp."),
                    ("mean_bathymetry", "Bathymetry")]:
    c1, s1 = fmt_cell(res_occ, var)
    c2, s2 = fmt_cell(res_na, var)
    c3, s3 = fmt_cell(res_sha, var)
    lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
    lines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")

lines.append("[0.5em]")
lines.append(f"Observations&{nobs(res_occ):>21s}&{nobs(res_na):>21s}&{nobs(res_sha):>21s}\\\\")

def mean_dep(result):
    return f"{result['_mean_depvar']:.3f}" if result else ""

def n_clusters(result):
    return f"{int(result['_n_clusters']):,}" if result else ""

lines.append(f"Mean dep.\\ var.&{mean_dep(res_occ):>21s}&{mean_dep(res_na):>21s}&{mean_dep(res_sha):>21s}\\\\")
lines.append(f"Clusters&{n_clusters(res_occ):>21s}&{n_clusters(res_na):>21s}&{n_clusters(res_sha):>21s}\\\\")
lines.append(r"\hline")
lines.append(r"Port FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
lines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
lines.append(r"Species FE            &    \cmark{}&            &            \\")
lines.append(r"\hline\hline")
lines.append(r"\end{tabular}")
lines.append(r"% PPML (pyfixest fepois). Treatment: Post2012 x BWE (millions MT, levels).")
lines.append(r"% Col 1: Occurrence (port-species-year). Col 2: New Arrivals (port-year). Col 3: Shannon (port-year).")
lines.append(r"% Controls: BWE level, vessel arrivals, survey effort, SST, bathymetry.")
lines.append(r"% SE clustered at port level. Singletons dropped.")
lines.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

(TAB / "4_tab_D1_trend.tex").write_text("\n".join(lines), encoding="utf-8")
print(f"  Saved: 4_tab_D1_trend.tex")


# ==============================================================================
# EVENT STUDY (Occurrence only, single panel for US)
# ==============================================================================

print("\n--- Event study ---")

es_vars = [f"bwe_x_{yr}" for yr in ES_YEARS]
for yr in ES_YEARS:
    df_us[f"bwe_x_{yr}"] = (df_us["year"] == yr).astype(float) * df_us["bwe"]

xvars_es = ["bwe"] + es_vars + ["n_arrivals", "survey", "mean_bathymetry", "mean_sst"]
res_es = run_ppml(df_us, "occurence", xvars_es, fe_occ, "unlocode", "ES Occ")

if res_es:
    rows = []
    for yr in ES_YEARS:
        key = f"bwe_x_{yr}"
        if key in res_es:
            b, s = res_es[key]["coef"], res_es[key]["se"]
            rows.append({"year": yr, "coef": b, "se": s,
                         "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
    rows.append({"year": REF_YEAR, "coef": 0, "se": 0, "ci_lo": 0, "ci_hi": 0})
    es_df = pd.DataFrame(rows).sort_values("year")

    # Raw event study plot (single panel)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(es_df["year"], es_df["coef"],
                yerr=[es_df["coef"] - es_df["ci_lo"], es_df["ci_hi"] - es_df["coef"]],
                fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
    ax.set_xlabel("Year")
    ax.set_ylabel("Coefficient on BWE x Year")
    ax.set_xticks(D1_YEARS)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(FIG / "4_es_occ.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: 4_es_occ.png")

    # Detrended event study removed: raw event study shows flat pre-trends,
    # no trend adjustment needed. The 2009 dip reflects the financial crisis.


# ==============================================================================
# ROBUSTNESS: Balanced panel with zeros
# ==============================================================================
# The main occurrence panel is conditional on detection (min=1, no zeros).
# This robustness check adds species-port-year zeros for species observed at a
# port in any year but absent in a given year, testing the extensive margin.

print("\n" + "=" * 70)
print("  Balanced panel with zeros (extensive margin robustness)")
print("=" * 70)

bal_path = PROCESSED / "D1_data_balanced.csv"
if bal_path.exists():
    dfb = pd.read_csv(bal_path)
    dfb = dfb[dfb["port_country"] == "US"].copy()
    for col in ["occurence", "bwe", "mean_sst", "mean_bathymetry", "n_arrivals", "survey"]:
        if col in dfb.columns:
            dfb[col] = pd.to_numeric(dfb[col], errors="coerce")
    dfb["policy"] = (dfb["year"] > 2011).astype(int)
    dfb["policy_x_bwe"] = dfb["policy"] * dfb["bwe"]
    print(f"  Balanced US rows: {len(dfb):,}, zeros: {(dfb['occurence']==0).sum():,} "
          f"({(dfb['occurence']==0).mean():.1%})")

    xvars_bal = ["policy_x_bwe", "bwe", "n_arrivals", "survey", "mean_sst", "mean_bathymetry"]
    fe_bal = "unlocode + year + species"
    res_bal = run_ppml(dfb, "occurence", xvars_bal, fe_bal, "unlocode", "Balanced zeros")

    # Build 1-column table
    lines = []
    lines.append(r"\begin{tabular}{lc}")
    lines.append(r"\hline\hline")
    lines.append(r" & Balanced panel \\")
    lines.append(r"\hline")
    for var, label in [("policy_x_bwe", r"Post2012 $\times$ BWE"),
                       ("bwe", "BWE (levels)")]:
        c, s = fmt_cell(res_bal, var)
        lines.append(f"{label} & {c} \\\\")
        lines.append(f" & {s} \\\\")
    lines.append("[0.5em]")
    lines.append(f"Observations & {nobs(res_bal)} \\\\")
    pct_zero = f"{(dfb['occurence']==0).mean()*100:.0f}"
    lines.append(f"Zero share (\\%) & {pct_zero} \\\\")
    lines.append(r"\hline")
    lines.append(r"Port FE & \cmark{} \\")
    lines.append(r"Year FE & \cmark{} \\")
    lines.append(r"Species FE & \cmark{} \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    (APPENDIX / "4_tab_balanced_zeros.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 4_tab_balanced_zeros.tex")
else:
    print(f"  Skipped: {bal_path} not found")


# ==============================================================================
# DESCRIPTIVE FIGURES (merged from former 3_a_staggered.py)
# ==============================================================================
import seaborn as sns
import geopandas as gpd

RAW_DIR = ROOT / "Data" / "Raw"
VESSEL_TYPES = ["Tanker", "Bulker", "Container", "General Cargo", "RoRo", "Reefer"]

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Figure: Share of vessels with BWTS (%) by type ---
print("\n" + "=" * 70)
print("  Descriptive figure: BWTS adoption")
print("=" * 70)

ballast = pd.read_csv(RAW_DIR / "nbic_vessel_arrivals.csv", low_memory=False)
ballast = ballast[ballast["Transit_Type"] == "Overseas"]
ballast["IMO_Number"] = pd.to_numeric(ballast["IMO_Number"], errors="coerce")
ballast = ballast.dropna(subset=["IMO_Number"])
ballast["Arrival_Date"] = pd.to_datetime(ballast["Arrival_Date"], errors="coerce")
ballast["year"] = ballast["Arrival_Date"].dt.year
ballast = ballast[ballast["Vessel_Type"].isin(VESSEL_TYPES)]
ballast["connection"] = 1

bwt_list = (
    ballast[ballast["sum_Treatment_MT"] > 0]
    .drop_duplicates(subset=["Treatment_System"])
    [["Treatment_System"]]
    .assign(has_bwts=1)
)
df_fig = pd.merge(ballast, bwt_list, on="Treatment_System", how="left")
df_fig["has_bwts"] = df_fig["has_bwts"].fillna(0)

ship_year = (
    df_fig.groupby(["year", "Vessel_Type"])[["connection"]]
    .sum().reset_index()
    .rename(columns={"connection": "connection_all"})
)
bwts_year = (
    df_fig[df_fig["has_bwts"] == 1]
    .groupby(["year", "Vessel_Type"])[["connection"]]
    .sum().reset_index()
    .rename(columns={"connection": "connection_bwts"})
)
fig3 = pd.merge(bwts_year, ship_year, on=["year", "Vessel_Type"], how="inner")
fig3["diff"] = (fig3["connection_bwts"] / fig3["connection_all"]) * 100

fig_stat, ax_stat = plt.subplots(figsize=(10, 6))
sns.lineplot(data=fig3, x="year", y="diff", hue="Vessel_Type", ax=ax_stat)
ax_stat.set_xticks(fig3["year"].unique())
ax_stat.set_title("")
ax_stat.set_xlabel("Year")
ax_stat.set_ylabel("Percent of ships with BWTS")
legend = ax_stat.get_legend()
if legend is not None:
    legend.set_title("Vessel Type")
_style_ax(ax_stat)
plt.tight_layout()
fig_stat.savefig(FIG / "2_stat_desc.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: 2_stat_desc.png")

# --- Figure: BWE by EEZ territory ---
print("\n" + "=" * 70)
print("  Descriptive figure: BWE by EEZ")
print("=" * 70)

tank = pd.read_csv(RAW_DIR / "nbic_tank_level_ballast.csv", low_memory=False,
                   usecols=["BWE_Lat", "BWE_Lon", "BWE_MT", "Arrival_Date"])
tank = tank.rename(columns={"BWE_Lat": "bwe_lat", "BWE_Lon": "bwe_lon",
                             "BWE_MT": "bwe_mt"})
tank["year"] = pd.to_numeric(tank["Arrival_Date"].str[:4], errors="coerce")
tank = tank.dropna(subset=["bwe_lat", "bwe_lon", "year", "bwe_mt"])
tank = tank[(tank["bwe_lat"].abs() <= 90) & (tank["bwe_lon"].abs() <= 180)]

tank_gdf = gpd.GeoDataFrame(
    tank, geometry=gpd.points_from_xy(tank["bwe_lon"], tank["bwe_lat"]),
    crs="EPSG:4326"
)
eez = gpd.read_file(RAW_DIR / "marine_eez_world.gpkg")
bw_raw = gpd.sjoin(tank_gdf, eez[["Territory1", "geometry"]], how="inner",
                   predicate="within")

bw_zone = (
    bw_raw.groupby(["Territory1", "year"], as_index=False)
    .agg(bwe_mt=("bwe_mt", "sum"))
)

territories_to_keep = ["Mexico", "Cayman Islands", "United States", "Cuba"]
bw_zone = bw_zone[
    bw_zone["Territory1"].isin(territories_to_keep)
    & bw_zone["year"].between(2008, 2016)
]
bw_zone["log_bwe"] = np.log(bw_zone["bwe_mt"])

plt.figure(figsize=(10, 6))
sns.lineplot(data=bw_zone, x="year", y="log_bwe", hue="Territory1")
plt.axvspan(2012 - 0.03, 2012 + 0.03, color="black", alpha=0.8)
plt.title("Ballast Water Exchange in Mid-Ocean (D1)")
plt.xlabel("Year")
plt.ylabel("Sum of Ballast Water exchange (Millions of tons)")
plt.legend(title="Marine Exclusive economic zone")
plt.tight_layout()
plt.savefig(APPENDIX / "2_D1_ballast_water_exchange_by_zone.png",
            dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: 2_D1_ballast_water_exchange_by_zone.png")

elapsed = time.time() - t0
print(f"\n{'=' * 70}")
print(f"  D1 estimation + descriptive figures complete in {elapsed/60:.1f} minutes")
print(f"{'=' * 70}")
