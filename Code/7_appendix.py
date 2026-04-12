"""
7_appendix.py

Appendix script. Three parts:

PART 1 — Descriptive statistics, distribution plots
  Outputs:
    Output/Appendix/6_stat_desc_all.tex   (combined D1+D2, no D2 Neighbors)
    Output/Figures/3_occ_distribution.png

PART 2 — D2 persistence-filtered robustness (Partner ports), PPML only
  Output: Output/Appendix/6b_tab_persist_D2.tex

PART 3 — Searoute × EEZ map (transit countries)
  Output: Output/Appendix/9_fig_searoute_eez.png

Runs LAST in master.py because the segment-level descriptive panel reads
D1_segment_data.csv produced by 4_particle_tracking.py.
Inputs: Data/Processed/{D1_data, D2_US_data, D2_noUS_data, D1_segment_data}.csv
"""

import warnings
warnings.filterwarnings("ignore", message=".*singleton.*")

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import geopandas as gpd
from shapely.geometry import LineString
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import searoute as sr
import urllib.request
import pyfixest as pf
# =============================================================================
#   Paths
# =============================================================================
ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT    = ROOT / "Output"
APPENDIX  = OUTPUT / "Appendix"
FIG       = OUTPUT / "Figures"
APPENDIX.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# =============================================================================
#   Shared pyfixest helpers (used by PART 2)
# =============================================================================


def _pack(fit, xvars, label):
    """Pack a pyfixest fit into a standardised result dict."""
    coefs  = fit.coef().values
    ses    = fit.se().values
    pvals  = fit.pvalue().values
    names  = list(fit._coefnames)
    result = {n: {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
              for i, n in enumerate(names)}
    result["_nobs"]  = fit._N
    result["_label"] = label
    print(f"\n=== {label} === N={fit._N}")
    for v in xvars:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            st = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  {v:35s}  {c:10.4f}  ({s:.4f})  {st}")
    return result


def run_ppml(data, dep_var, xvars, fe_str, port_col, label=""):
    """PPML (Poisson pseudo-ML) with absorbed FE, clustered at port."""
    formula    = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols    = [c.strip() for c in fe_str.split("+")]
    needed     = [dep_var] + xvars + [port_col] + fe_cols
    data_clean = data.dropna(subset=[c for c in needed if c in data.columns]
                             ).reset_index(drop=True)
    try:
        fit = pf.fepois(formula, data=data_clean, vcov={"CRV1": port_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None
    return _pack(fit, xvars, label)


def stars(pval):
    if pval < 0.01: return "^{***}"
    if pval < 0.05: return "^{**}"
    if pval < 0.10: return "^{*}"
    return ""


def fmt_coef(val, pval):
    return f"${val:.4f}{stars(pval)}$"


def fmt_se(val):
    return f"$({val:.4f})$"


# =============================================================================
#   Load data (shared by all three parts)
# =============================================================================
d1      = pd.read_csv(PROCESSED / "D1_data.csv")
d2_us   = pd.read_csv(PROCESSED / "D2_US_data.csv")
d2_noUS = pd.read_csv(PROCESSED / "D2_noUS_data.csv")

# Segment-level data for D1 transit countries (if available)
seg_path = PROCESSED / "D1_segment_data.csv"
d1_seg = pd.read_csv(seg_path) if seg_path.exists() else None
if d1_seg is not None:
    d1_seg = d1_seg[(d1_seg["year"] > 2006) & (d1_seg["year"] < 2016)].copy()
    if "policy_x_bwe_drift" not in d1_seg.columns and "bwe_drift" in d1_seg.columns:
        d1_seg["policy_x_bwe_drift"] = d1_seg.get("policy", 0) * d1_seg["bwe_drift"]

# --- Sample filters ---
d1      = d1[(d1["year"] > 2006) & (d1["year"] < 2016)].copy()
d1_us   = d1[d1["port_country"] == "US"].copy()
d1_nb   = d1[d1["keep_flag"] == 1].copy()

# Transit-country ISO3 set (39 countries, matching Lagrangian segment analysis)
neighbor_iso3 = {
    "ATG", "ABW", "BHS", "BRB", "BLZ", "VGB", "CYM", "COL", "CRI",
    "CUB", "DMA", "DOM", "GRD", "HTI", "HND", "JAM", "MEX", "MSR",
    "NIC", "PAN", "PRI", "LCA", "SXM", "KNA", "TTO", "TCA", "VIR", "VEN",
    "AIA", "BES", "BLM", "CUW", "GLP", "GTM", "MAF", "MTQ", "VCT",
    "SLV", "ECU",
}
d2_us       = d2_us[(d2_us["year"] >= 2015) & (d2_us["year"] <= 2019)].copy()
d2_noUS     = d2_noUS[(d2_noUS["year"] >= 2015) & (d2_noUS["year"] <= 2019)].copy()
d2_partners = d2_noUS.copy()
d1_us["policy_bwe"] = d1_us["policy"] * d1_us["bwe"]
d1_nb["policy_bwe"] = d1_nb["policy"] * d1_nb["bwe"]


# ##############################################################################
#   PART 1 — Descriptive statistics, distribution plots, diagnostics
# ##############################################################################

# =============================================================================
#   Helper: port-year collapse
# =============================================================================
def collapse_port_year(df, port_col, extra_cols=None):
    """Collapse to port-year, taking first of port-year-level vars."""
    agg = {
        "new_arrivals": "first",
        "richness": "first",
        "shannon": "first",
    }
    for c in ["bwe", "policy", "policy_bwe", "n_arrivals",
              "nb_bwts", "survey", "mean_bathymetry", "mean_sst",
              "bwe_drift", "policy_x_bwe_drift"]:
        if c in df.columns:
            agg[c] = "mean"
    if extra_cols:
        for c in extra_cols:
            if c in df.columns:
                agg[c] = "first"
    return df.groupby([port_col, "year"], as_index=False).agg(agg)


# =============================================================================
#   1.1 Descriptive statistics table (5 panels)
# =============================================================================
def desc_stats(series, name, total_n=None):
    s       = series.dropna()
    n_total = total_n if total_n is not None else len(series)
    n_miss  = n_total - len(s)
    return {
        "Variable": name,
        "N": int(len(s)),
        "Mean": s.mean(),
        "SD": s.std(),
        "Min": s.min(),
        "Median": s.median(),
        "Max": s.max(),
        "Zeros (\\%)": 100 * (s == 0).mean() if len(s) > 0 else np.nan,
        "Miss. (\\%)": 100 * n_miss / n_total if n_total > 0 else np.nan,
    }


def panel_stats(df, port_col, depvars_spec, treat_vars, control_vars, label):
    rows = []
    py   = collapse_port_year(df, port_col)
    for colname, dispname, level in depvars_spec:
        source = df if level == "obs" else py
        if colname in source.columns:
            rows.append(desc_stats(source[colname], dispname))
    for colname, dispname, level in treat_vars:
        source = df if level == "obs" else py
        if colname in source.columns:
            rows.append(desc_stats(source[colname], dispname))
    for colname, dispname, level in control_vars:
        source = df if level == "obs" else py
        if colname in source.columns:
            rows.append(desc_stats(source[colname], dispname))
    return pd.DataFrame(rows)


depvars_d1 = [
    ("occurence",    "Occurrence",       "obs"),
    ("shannon",      "Shannon H$'$",     "py"),
    ("new_arrivals", "New Arrivals",      "py"),
]
treat_d1 = [
    ("policy",      "Policy (post-2012)",    "py"),
    ("bwe",         "BWE (million MT)",      "py"),
    ("policy_bwe",  "Policy $\\times$ BWE",  "py"),
]
controls_d1 = [
    ("n_arrivals",     "Vessel Arrivals",            "py"),
    ("survey",         "Survey Effort", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
controls_d1_nb = [
    ("survey",         "Survey Effort", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
depvars_d2  = depvars_d1
treat_d2_us = [("bwe", "Share BW treated", "py")]
controls_d2_us = [
    ("n_arrivals",     "Vessel Arrivals",            "py"),
    ("survey",         "Survey Effort", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
treat_d2_noUS    = [("nb_bwts", "BWTS Vessels from US", "py")]
controls_d2_noUS = [
    ("survey",         "Survey Effort", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]

panels_d1 = [
    ("D1 US",       panel_stats(d1_us, "unlocode",
                                depvars_d1, treat_d1, controls_d1, "D1 US")),
    ("D1 Transit Countries (ports)",panel_stats(d1_nb, "unlocode",
                                depvars_d1, treat_d1, controls_d1_nb, "D1 NB")),
]
# Add segment-level panel if data exists
if d1_seg is not None:
    depvars_seg = [
        ("occurence",    "Occurrence",       "obs"),
        ("shannon",      "Shannon H$'$",     "py"),
        ("new_arrivals", "New Arrivals",      "py"),
    ]
    treat_seg = [
        ("policy_x_bwe_drift", "Post2012 $\\times$ BWE$^{drift}$", "py"),
        ("bwe_drift",          "BWE$^{drift}$ (000s MT)",          "py"),
    ]
    controls_seg = [
        ("mean_sst", "SST ($^\\circ$C)", "py"),
    ]
    panels_d1.append(
        ("D1 Transit Countries (segments)", panel_stats(
            d1_seg, "segment_id", depvars_seg, treat_seg, controls_seg, "D1 Seg"))
    )
panels_d2 = [
    ("D2 US",       panel_stats(d2_us, "unlocode",
                                depvars_d2, treat_d2_us, controls_d2_us, "D2 US")),
    ("D2 Partners", panel_stats(d2_partners, "unlocode",
                                depvars_d2, treat_d2_noUS, controls_d2_noUS, "D2 Partners")),
    # D2 Neighbors removed: neighbors are a subset of partners with no separate
    # identification rationale for treatment-based compliance.
]


def fmt_num(x, col):
    if pd.isna(x):    return ""
    if col == "N":    return f"{int(x):,}"
    if col in ("Zeros (\\%)", "Miss. (\\%)"): return f"{x:.1f}"
    if abs(x) >= 1000: return f"{x:,.1f}"
    if abs(x) >= 1:    return f"{x:.2f}"
    # Clip negative zeros (floating-point artifact, e.g. Shannon H' min)
    formatted = f"{x:.4f}"
    if formatted == "-0.0000":
        return "0.0000"
    return formatted


def write_stat_desc_tex(panels, filepath):
    cols  = ["N", "Mean", "SD", "Min", "Median", "Max",
             "Zeros (\\%)", "Miss. (\\%)"]
    # Display headers: split (%) onto second row
    cols_top = ["N", "Mean", "SD", "Min", "Median", "Max", "Zeros", "Miss."]
    cols_bot = ["", "", "", "", "", "", "(\\%)", "(\\%)"]
    ncols = len(cols) + 1
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n")
        f.write("\\hline\\hline\n")
        header1 = " & ".join(
            [""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols_top])
        f.write(header1 + " \\\\\n")
        header2 = " & ".join(
            [""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols_bot])
        f.write(header2 + " \\\\\n")
        f.write("\\hline\n")
        for i, (title, df_panel) in enumerate(panels):
            f.write(f"\\multicolumn{{{ncols}}}{{l}}"
                    f"{{\\textit{{{title}}}}} \\\\[0.3em]\n")
            for _, row in df_panel.iterrows():
                cells = [row["Variable"]]
                for c in cols:
                    cells.append(fmt_num(row[c], c))
                f.write(" & ".join(cells) + " \\\\\n")
            if i < len(panels) - 1:
                f.write("\\\\[0.8em]\n")
        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")
    print(f"  Written: {filepath}")


# Combined stat desc table (D1 + D2 stacked in one table)
write_stat_desc_tex(panels_d1 + panels_d2, APPENDIX / "6_stat_desc_all.tex")


# =============================================================================
#   1.2 Observations per country (neighbor and partner samples)
# =============================================================================
# =============================================================================
#   1.2 Subsample diagnostics
# =============================================================================
def diagnose_sample(df, port_col, treat_col, sample_label):
    n_obs     = len(df)
    n_ports   = df[port_col].nunique()
    n_years   = df["year"].nunique()
    py        = df.groupby([port_col, "year"]).ngroups
    n_species = df["species"].nunique() if "species" in df.columns else 0

    max_py        = n_ports * n_years
    panel_balance = py / max_py if max_py > 0 else np.nan

    port_years         = df.groupby(port_col)["year"].nunique()
    n_singleton_ports  = (port_years == 1).sum()
    year_ports         = df.groupby("year")[port_col].nunique()
    n_singleton_years  = (year_ports == 1).sum()

    py_df = collapse_port_year(df, port_col)
    if treat_col and treat_col in py_df.columns:
        treat          = py_df[treat_col].dropna()
        treat_zero_pct = 100 * (treat == 0).mean()
        treat_mean     = treat.mean()
    else:
        treat_zero_pct = np.nan
        treat_mean     = np.nan

    if "occurence" in df.columns:
        occ          = df["occurence"].dropna()
        occ_zero_pct = 100 * (occ == 0).mean()
        occ_var_mean = occ.var() / occ.mean() if occ.mean() > 0 else np.nan
    else:
        occ_zero_pct = np.nan
        occ_var_mean = np.nan

    if "new_arrivals" in py_df.columns:
        na_vals      = py_df["new_arrivals"].dropna()
        na_var_mean  = na_vals.var() / na_vals.mean() if na_vals.mean() > 0 else np.nan
    else:
        na_var_mean  = np.nan

    sha_zero = (100 * (py_df["shannon"] == 0).mean()
                if "shannon" in py_df.columns else np.nan)
    sha_nan  = (100 * py_df["shannon"].isna().mean()
                if "shannon" in py_df.columns else np.nan)

    fmt = lambda x, d=1: f"{x:.{d}f}" if not (isinstance(x, float) and np.isnan(x)) else ""
    return {
        "Sample":                   sample_label,
        "Obs (port-yr-sp)":         n_obs,
        "Clusters (ports)":         n_ports,
        "Years":                    n_years,
        "Port-Years":               py,
        "Species":                  n_species,
        "Panel balance (\\%)":      fmt(100 * panel_balance),
        "Singleton ports":          n_singleton_ports,
        "Singleton years":          n_singleton_years,
        "Treatment zeros (\\%)":    fmt(treat_zero_pct),
        "Treatment mean":           fmt(treat_mean, 3),
        "Occ. zeros (\\%)":         fmt(occ_zero_pct),
        "Occ. var/mean":            fmt(occ_var_mean),
        "New arr. var/mean":        fmt(na_var_mean),
        "Shannon = 0 (\\%)":        fmt(sha_zero),
        "Shannon miss. (\\%)":      fmt(sha_nan),
    }


diag_rows = [
    diagnose_sample(d1_us, "unlocode", "bwe", "D1 US"),
    diagnose_sample(d1_nb, "unlocode", "bwe", "D1 Transit"),
    diagnose_sample(d2_us, "unlocode", "share_bw_treated" if "share_bw_treated" in d2_us.columns else "bwe", "D2 US"),
    diagnose_sample(d2_partners, "unlocode", "nb_bwts", "D2 Partners"),
    # D2 Neighbors removed from paper
]
diag_df = pd.DataFrame(diag_rows)


def write_diag_tex(diag_df, filepath):
    metrics = [c for c in diag_df.columns if c != "Sample"]
    samples = diag_df["Sample"].tolist()
    with open(filepath, "w", encoding="utf-8") as f:
        ncols  = len(samples)
        f.write("\\begin{tabular}{l" + "r" * ncols + "}\n")
        f.write("\\hline\\hline\n")
        header = " & ".join(
            [""] + [f"\\multicolumn{{1}}{{c}}{{{s}}}" for s in samples])
        f.write(header + " \\\\\n")
        f.write("\\hline\n")
        for metric in metrics:
            vals = []
            for _, row in diag_df.iterrows():
                v = row[metric]
                vals.append(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
            f.write(metric + " & " + " & ".join(vals) + " \\\\\n")
        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")
    print(f"  Written: {filepath}")


# Diagnostics table removed from paper (key numbers in text).
# write_diag_tex(diag_df, APPENDIX / "6_subsample_diag.tex")


# =============================================================================
#   1.3 Occurrence distribution — PPML motivation figure (main text, Section 3)
#       Two panels:
#         (A) Histogram of raw occurrence (log x-axis) for D1 sample
#         (B) Variance-mean scatter across port-year cells (log-log) with
#             reference lines for Poisson (slope=1) and NegBin (slope=2)
#       Saved to Output/Figures/3_occ_distribution.png
# =============================================================================

plt.rcParams.update({
    "font.size": 10, "font.family": "serif",
    "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 150,
})

fig, (ax_hist, ax_mv) = plt.subplots(1, 2, figsize=(11, 4.5))

# ---- Panel A: histogram of raw occurrence (log x-axis) ----------------------
occ_us = d1_us["occurence"].dropna()
occ_nb = d1_nb["occurence"].dropna()

disp_us = occ_us.var() / occ_us.mean()
disp_nb = occ_nb.var() / occ_nb.mean()

# Use log1p-transformed values for binning; relabel ticks in raw counts
log_vals_us = np.log1p(occ_us)
log_vals_nb = np.log1p(occ_nb)

ax_hist.hist(log_vals_us, bins=60, density=True, alpha=0.55,
             color="#2166ac", edgecolor="none",
             label=f"US  (var/mean = {disp_us:,.0f})")
ax_hist.hist(log_vals_nb, bins=60, density=True, alpha=0.55,
             color="#b2182b", edgecolor="none",
             label=f"Transit countries  (var/mean = {disp_nb:,.0f})")

# Dashed vertical lines at medians
ax_hist.axvline(np.log1p(occ_us.median()), color="#2166ac",
                linestyle="--", linewidth=1.2, alpha=0.8)
ax_hist.axvline(np.log1p(occ_nb.median()), color="#b2182b",
                linestyle="--", linewidth=1.2, alpha=0.8)

# Relabel x-axis with raw count values
raw_ticks = [0, 1, 5, 20, 100, 500, 2000, 10000, 59606]
log_ticks = [np.log1p(v) for v in raw_ticks]
ax_hist.set_xticks(log_ticks)
ax_hist.set_xticklabels([str(v) for v in raw_ticks], rotation=35,
                         ha="right", fontsize=8)
ax_hist.set_xlabel("Occurrence (raw count)", fontsize=10)
ax_hist.set_ylabel("Density", fontsize=10)
ax_hist.set_title("(A) Distribution of occurrence", fontsize=11)
ax_hist.legend(fontsize=9, loc="upper right")

# ---- Panel B: log(variance) vs log(mean) across port-year cells -------------
# Compute mean and variance of occurrence across species within each port-year
mv_us = (d1_us.groupby(["unlocode", "year"])["occurence"]
               .agg(cell_mean="mean", cell_var="var")
               .dropna()
               .query("cell_mean > 0 and cell_var > 0"))
mv_nb = (d1_nb.groupby(["unlocode", "year"])["occurence"]
               .agg(cell_mean="mean", cell_var="var")
               .dropna()
               .query("cell_mean > 0 and cell_var > 0"))

lm_us = np.log(mv_us["cell_mean"].values)
lv_us = np.log(mv_us["cell_var"].values)
lm_nb = np.log(mv_nb["cell_mean"].values)
lv_nb = np.log(mv_nb["cell_var"].values)

ax_mv.scatter(lm_us, lv_us, alpha=0.25, s=12, color="#2166ac", label="D1 US")
ax_mv.scatter(lm_nb, lv_nb, alpha=0.25, s=12, color="#b2182b", label="D1 Transit countries")

# Fitted slope (np.polyfit) on pooled log(variance) vs log(mean)
all_x = np.concatenate([lm_us, lm_nb])
all_y = np.concatenate([lv_us, lv_nb])
slope, intercept = np.polyfit(all_x, all_y, 1)
x_line = np.linspace(all_x.min(), all_x.max(), 200)
ax_mv.plot(x_line, intercept + slope * x_line, "k-", linewidth=2,
           label=f"Fitted (slope = {slope:.2f})", zorder=5)

# Reference lines through the midpoint of x_line
x_mid = x_line.mean()
y_mid = intercept + slope * x_mid   # use fitted midpoint so lines share anchor
ax_mv.plot(x_line, y_mid + 1.0 * (x_line - x_mid), "g--",
           linewidth=1.4, alpha=0.8, label="Slope = 1 (Poisson)")
ax_mv.plot(x_line, y_mid + 2.0 * (x_line - x_mid), "m--",
           linewidth=1.4, alpha=0.8, label="Slope = 2 (NegBin)")

ax_mv.set_xlabel("log(conditional mean)", fontsize=10)
ax_mv.set_ylabel("log(conditional variance)", fontsize=10)
ax_mv.set_title("(B) Variance–mean relationship (port-year cells)", fontsize=11)
ax_mv.legend(fontsize=8, loc="upper left")

plt.tight_layout()
fig.savefig(FIG / "3_occ_distribution.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"  Written: {FIG / '3_occ_distribution.png'}")

# Port-year collapsed dataframes for treatment distribution plots
py_d1_us       = collapse_port_year(d1_us,       "unlocode")
py_d1_nb       = collapse_port_year(d1_nb,       "unlocode")
py_d2_us       = collapse_port_year(d2_us,       "unlocode")
py_d2_partners = collapse_port_year(d2_partners, "unlocode")


# Panel completeness heatmap removed from paper.

print("\n=== Part 1 (descriptive stats) complete ===")


# ##############################################################################
#   PART 2 — D2 persistence-filtered robustness (Partner ports)
# ##############################################################################

print("\n" + "=" * 70)
print("PART 2: D2 Persistence Filter (Partner ports)")
print("=" * 70)

# Work on a fresh copy; add numeric coercions defensively
df2 = d2_partners.copy()
for c in ["year", "occurence", "nb_bwts", "bartik", "mean_bathymetry", "mean_sst",
          "port_lat", "port_lon"]:
    if c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
for c in ["unlocode", "iso3", "species"]:
    if c in df2.columns:
        df2[c] = df2[c].astype(str)

# Build persistence-filtered outcome
df2 = df2.sort_values(["unlocode", "species", "year"]).reset_index(drop=True)
df2["appear_t"]    = (df2["occurence"] > 0).astype(float)
df2["lag_appear"]  = df2.groupby(["unlocode", "species"])["appear_t"].shift(1)
df2["occur_persist"] = df2["occurence"] * df2["lag_appear"].fillna(0)

df2_base = df2.copy()
df2_filt = df2[df2["lag_appear"].notna()].copy().reset_index(drop=True)

print(f"\nBase sample:     {len(df2_base):,} obs  "
      f"years: {sorted(df2_base['year'].unique())}")
print(f"Filtered sample: {len(df2_filt):,} obs  "
      f"years: {sorted(df2_filt['year'].unique())}")

xvars2   = ["bartik", "mean_bathymetry", "mean_sst"]
fe_str2  = "iso3 + year + species"
port2    = "unlocode"

# PPML-only (OLS removed — count data with extreme overdispersion makes
# OLS inconsistent, Santos Silva & Tenreyro 2006).
# Uses BARTIK shift-share (same as headline Table 5) for consistency.
r2_base = run_ppml(df2_base, "occurence",     xvars2, fe_str2, port2,
                   label="PPML Bartik baseline (2015-2019)")
r2_filt = run_ppml(df2_filt, "occur_persist", xvars2, fe_str2, port2,
                   label="PPML Bartik persist. filter (2016-2019)")

# Console summary
print("\n" + "=" * 70)
print("SUMMARY — Bartik shift-share coefficient (D2 Partners, PPML only)")
print("=" * 70)
for lab, res in [("(1) PPML baseline",        r2_base),
                 ("(2) PPML persist. filter",  r2_filt)]:
    if res is None:
        print(f"  {lab}: FAILED")
        continue
    v = "bartik"
    if v in res:
        c, s, p = res[v]["coef"], res[v]["se"], res[v]["pval"]
        st = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  {lab:35s}  coef={c:9.4f}  SE=({s:.4f})  {st}  N={res['_nobs']:,}")

# Build LaTeX table (2-column PPML, fragment for \input{} in main.tex)
def _cell(res, var, what):
    if res is None or var not in res: return None
    return res[var][what]

treat2 = "bartik"

def _fmt_cell(res):
    c = _cell(res, treat2, "coef")
    s = _cell(res, treat2, "se")
    p = _cell(res, treat2, "pval")
    n = res.get("_nobs") if res else None
    if c is None:
        return ("--", "", "--")
    return (fmt_coef(c, p), fmt_se(s), f"{int(n):,}")

c1, s1, n1 = _fmt_cell(r2_base)
c2, s2, n2 = _fmt_cell(r2_filt)

tex2 = []
tex2.append(r"\begin{tabular}{lcc}")
tex2.append(r"\hline\hline")
tex2.append(r" & (1) Baseline & (2) Persist.\ filter \\")
tex2.append(r" & PPML & PPML \\")
tex2.append(r"\hline")
tex2.append(r"\multicolumn{3}{l}{\textit{Panel A: Occurrence (Partner ports, PPML)}} \\[2pt]")
tex2.append(r"Shift-share & " + c1 + " & " + c2 + r" \\")
tex2.append(r"             & " + s1 + " & " + s2 + r" \\")
tex2.append(r"\hline")
tex2.append(r"Observations & " + n1 + " & " + n2 + r" \\")
tex2.append(r"Country FE   & \cmark & \cmark \\")
tex2.append(r"Year FE      & \cmark & \cmark \\")
tex2.append(r"Species FE   & \cmark & \cmark \\")
tex2.append(r"Sample years & 2015--2019 & 2016--2019 \\")
tex2.append(r"\hline\hline")
tex2.append(r"\end{tabular}")

out2 = APPENDIX / "6b_tab_persist_D2.tex"
out2.write_text("\n".join(tex2) + "\n", encoding="utf-8")
print(f"\nTable written to: {out2}")
print("=== Part 2 (D2 persistence filter) complete ===")


# ##############################################################################
#   PART 3 — Searoute × EEZ map (transit countries)
# ##############################################################################
# Maritime routes passing through EEZs of transit countries, generated using
# the Searoute algorithm. Projection: EPSG:5070 (NAD83/Albers Equal Area Conic).

print("\n" + "=" * 70)
print("  Part 3: Searoute × EEZ map (transit countries)")
print("=" * 70)

VESSEL_TYPES_KEEP = ["Bulk ship", "General Cargo Ship", "Container"]
DISPLAY_CRS = "EPSG:5070"  # NAD83 / Albers Equal Area Conic (North America)

# --- Step 1: Load Lloyd's, filter, build unique route table ---
print("\n[1/4] Loading Lloyd's vessel movements...")
lloyds_map = pd.read_csv(RAW / "lloyds_vessel_movements.csv", low_memory=False)
print(f"  Rows: {len(lloyds_map):,}")

in_progress = lloyds_map.dropna(subset=["latitude_i", "latitude_j", "imo"])
in_progress = in_progress[in_progress["error_date"] != 1]
in_progress = in_progress[in_progress["type_vessel"].isin(VESSEL_TYPES_KEEP)]
print(f"  After dropna + vessel filter: {len(in_progress):,}")

in_progress["routes_ij"] = in_progress.groupby(["porti", "portj"]).ngroup()
routes = in_progress.drop_duplicates(subset=["routes_ij"], keep="first")
routes = routes[["porti", "portj", "latitude_i", "latitude_j",
                 "longitude_i", "longitude_j", "routes_ij",
                 "iso3_i", "iso3_j"]].copy()
print(f"  Unique routes: {len(routes):,}")

# --- Step 2: Build searoute LineString for each route ---
print("\n[2/4] Computing searoute lines...")
routes_cache = PROCESSED / "9_searoute_lines.gpkg"
if routes_cache.exists():
    gdf_routes = gpd.read_file(routes_cache)
    print(f"  Cache found: {routes_cache.name} ({len(gdf_routes):,} routes)")
else:
    gdf_list = []
    n_ok = 0
    n_err = 0
    for idx, row in routes.iterrows():
        origin      = [row["longitude_i"], row["latitude_i"]]
        destination = [row["longitude_j"], row["latitude_j"]]
        try:
            route = sr.searoute(origin, destination, speed_knot=12.5, units="naut")
            coords = route["geometry"]["coordinates"]
            line = LineString(coords)
            gdf_list.append({"routes_ij": row["routes_ij"],
                             "iso3_i":    row["iso3_i"],
                             "iso3_j":    row["iso3_j"],
                             "geometry":  line})
            n_ok += 1
        except Exception:
            n_err += 1
        if (n_ok + n_err) % 500 == 0:
            print(f"  Processed {n_ok + n_err:,}/{len(routes):,} "
                  f"({n_ok:,} ok, {n_err:,} failed)")

    gdf_routes = gpd.GeoDataFrame(gdf_list, crs="EPSG:4326")
    print(f"  Routes built: {len(gdf_routes):,}")
    gdf_routes.to_file(routes_cache, driver="GPKG")
    print(f"  Saved cache: {routes_cache.name}")

# --- Step 3: Intersect routes with transit-country EEZs ---
print("\n[3/4] Loading EEZ and intersecting...")
eez_map = gpd.read_file(RAW / "marine_eez_world.gpkg")
eez_transit = eez_map[eez_map["ISO_Ter1"].isin(neighbor_iso3)].copy()
eez_transit = eez_transit.to_crs("EPSG:4326")
eez_transit["geometry"] = eez_transit.geometry.make_valid()
print(f"  Transit EEZ polygons: {len(eez_transit)}")

crossings_cache = PROCESSED / "9_searoute_eez_crossings.gpkg"
if crossings_cache.exists():
    crossings = gpd.read_file(crossings_cache)
    print(f"  Crossings cache found: {crossings_cache.name} "
          f"({len(crossings):,} segments)")
else:
    crossings = gpd.overlay(gdf_routes, eez_transit[["ISO_Ter1", "geometry"]],
                             how="intersection")
    print(f"  Route × EEZ crossings: {len(crossings):,}")
    crossings.to_file(crossings_cache, driver="GPKG")
    print(f"  Saved cache: {crossings_cache.name}")

crossing_route_ids = set(crossings["routes_ij"])
gdf_crossing_routes = gdf_routes[gdf_routes["routes_ij"].isin(crossing_route_ids)].copy()
print(f"  Unique routes crossing transit EEZs: {len(gdf_crossing_routes):,}")

# --- Step 4: Reproject and plot ---
print(f"\n[4/4] Reprojecting to {DISPLAY_CRS} and plotting...")
gdf_crossing_routes_5070 = gdf_crossing_routes.to_crs(DISPLAY_CRS)
eez_transit_5070         = eez_transit.to_crs(DISPLAY_CRS)
crossings_5070           = crossings.to_crs(DISPLAY_CRS)

NE_URL = "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_0_countries.zip"
ne_cache = RAW / "ne_50m_admin_0_countries.zip"
if not ne_cache.exists():
    print(f"  Downloading Natural Earth countries to {ne_cache.name}...")
    urllib.request.urlretrieve(NE_URL, ne_cache)

world = gpd.read_file(ne_cache).to_crs(DISPLAY_CRS)

fig, ax = plt.subplots(figsize=(12, 8))
world.plot(ax=ax, facecolor="#f5f5f0", edgecolor="#888888", linewidth=0.3)
eez_transit_5070.plot(ax=ax, facecolor="#fff5b8", edgecolor="#cc8800",
                       linewidth=0.5, alpha=0.6)
gdf_crossing_routes_5070.plot(ax=ax, color="#3b6ea5", linewidth=0.4, alpha=0.4)
crossings_5070.plot(ax=ax, color="#cc2222", linewidth=0.6, alpha=0.7)

xmin, ymin, xmax, ymax = eez_transit_5070.total_bounds
margin_x = (xmax - xmin) * 0.10
margin_y = (ymax - ymin) * 0.10
ax.set_xlim(xmin - margin_x, xmax + margin_x)
ax.set_ylim(ymin - margin_y, ymax + margin_y)

ax.set_title("Maritime routes passing through EEZs of transit countries\n"
             "(Searoute algorithm; projection: EPSG:5070)", fontsize=12)
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.set_aspect("equal")

legend_elems = [
    Patch(facecolor="#fff5b8", edgecolor="#cc8800", label="Transit EEZ"),
    Line2D([0], [0], color="#3b6ea5", linewidth=1.5, label="Searoute (full)"),
    Line2D([0], [0], color="#cc2222", linewidth=1.5, label="Crossing in EEZ"),
]
ax.legend(handles=legend_elems, loc="lower left", fontsize=9)

plt.tight_layout()
out_map = APPENDIX / "9_fig_searoute_eez.png"
plt.savefig(out_map, dpi=200, bbox_inches="tight")
plt.close()
print(f"  Saved: {out_map}")
print("=== Part 3 (Searoute × EEZ map) complete ===")


print("\n=== 7_appendix.py complete ===")
