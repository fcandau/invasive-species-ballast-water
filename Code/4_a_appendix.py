"""
4_a_appendix.py

Merged appendix script. Three independent parts:

PART 1 — Descriptive statistics, distribution plots, subsample diagnostics
  Outputs:
    Output/Appendix/6_stat_desc_D1.tex
    Output/Appendix/6_stat_desc_D2.tex
    Output/Appendix/6_stat_desc_all.tex   (combined D1+D2 stacked)
    Output/Appendix/6_subsample_neighbors.tex
    Output/Appendix/6_subsample_diag.tex
    Output/Figures/3_occ_distribution.png
    Output/Appendix/6_treatment_distributions.png

PART 2 — D2 persistence-filtered robustness (Partner ports), PPML only
  Output: Output/Appendix/6b_tab_persist_D2.tex  (2-column: baseline + filter)

PART 3 — D1 persistence-filtered robustness (U.S. ports)
  Output: Output/Appendix/6c_tab_persist_D1.tex

Run after 0_prepa_data.py (needs Data/Processed/*.csv).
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
import pyfixest as pf
# =============================================================================
#   Paths
# =============================================================================
ROOT      = Path(r"C:\Users\fcanda01\Desktop\Recherche\Invasive")
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT    = ROOT / "Output"
APPENDIX  = OUTPUT / "Appendix"
FIG       = OUTPUT / "Figures"
APPENDIX.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# =============================================================================
#   Shared pyfixest helpers (used by PART 2 and PART 3)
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

# --- Sample filters ---
d1      = d1[(d1["year"] > 2006) & (d1["year"] < 2016)].copy()
d1_us   = d1[d1["port_country"] == "US"].copy()
d1_nb   = d1[d1["keep_flag"] == 1].copy()

neighbor_iso3 = {
    "ABW", "ATG", "BHS", "BLZ", "BRB", "CRI", "CUB", "CYM",
    "DMA", "DOM", "GRD", "HND", "HTI", "JAM", "KNA", "LCA",
    "MAF", "MSR", "MEX", "NIC", "PAN", "PRI", "TCA", "TTO",
    "VEN", "VGB", "VIR",
    "COL", "GLP", "MTQ", "SXM", "GUF", "CUW", "BES", "AIA",
    "BLM", "VCT",
}
d2_us       = d2_us[(d2_us["year"] >= 2015) & (d2_us["year"] <= 2019)].copy()
d2_noUS     = d2_noUS[(d2_noUS["year"] >= 2015) & (d2_noUS["year"] <= 2019)].copy()
d2_partners = d2_noUS.copy()
d2_nb       = d2_noUS[d2_noUS["iso3"].isin(neighbor_iso3)].copy()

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
              "nb_bwts", "survey", "mean_bathymetry", "mean_sst"]:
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
    ("survey",         "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
controls_d1_nb = [
    ("survey",         "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
depvars_d2  = depvars_d1
treat_d2_us = [("bwe", "BWE (million MT)", "py")]
controls_d2_us = [
    ("n_arrivals",     "Vessel Arrivals",            "py"),
    ("survey",         "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]
treat_d2_noUS    = [("nb_bwts", "BWTS Vessels from US", "py")]
controls_d2_noUS = [
    ("survey",         "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry","Bathymetry (m)",             "py"),
    ("mean_sst",       "SST ($^\\circ$C)",           "py"),
]

panels_d1 = [
    ("D1 US",       panel_stats(d1_us, "arrival_port_official",
                                depvars_d1, treat_d1, controls_d1, "D1 US")),
    ("D1 Neighbors",panel_stats(d1_nb, "arrival_port_official",
                                depvars_d1, treat_d1, controls_d1_nb, "D1 NB")),
]
panels_d2 = [
    ("D2 US",       panel_stats(d2_us, "arrival_port_official",
                                depvars_d2, treat_d2_us, controls_d2_us, "D2 US")),
    ("D2 Partners", panel_stats(d2_partners, "unlocode",
                                depvars_d2, treat_d2_noUS, controls_d2_noUS, "D2 Partners")),
    ("D2 Neighbors",panel_stats(d2_nb, "unlocode",
                                depvars_d2, treat_d2_noUS, controls_d2_noUS, "D2 NB")),
]


def fmt_num(x, col):
    if pd.isna(x):    return ""
    if col == "N":    return f"{int(x):,}"
    if col in ("Zeros (\\%)", "Miss. (\\%)"): return f"{x:.1f}"
    if abs(x) >= 1000: return f"{x:,.1f}"
    if abs(x) >= 1:    return f"{x:.2f}"
    return f"{x:.4f}"


def write_stat_desc_tex(panels, filepath):
    cols  = ["N", "Mean", "SD", "Min", "Median", "Max",
             "Zeros (\\%)", "Miss. (\\%)"]
    ncols = len(cols) + 1
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n")
        f.write("\\hline\\hline\n")
        header = " & ".join(
            [""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols])
        f.write(header + " \\\\\n")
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
ISO2_NAMES = {
    "AG": "Antigua and Barbuda", "AW": "Aruba", "BB": "Barbados",
    "BS": "Bahamas", "BZ": "Belize", "CO": "Colombia",
    "CR": "Costa Rica", "CU": "Cuba", "DM": "Dominica",
    "DO": "Dominican Rep.", "GD": "Grenada", "HN": "Honduras",
    "HT": "Haiti", "JM": "Jamaica", "KN": "St. Kitts and Nevis",
    "KY": "Cayman Islands", "LC": "Saint Lucia", "MF": "Saint Martin",
    "MS": "Montserrat", "MX": "Mexico", "NI": "Nicaragua",
    "PA": "Panama", "PR": "Puerto Rico", "TC": "Turks and Caicos",
    "TT": "Trinidad and Tobago", "VE": "Venezuela",
    "VG": "British V.I.", "VI": "U.S. V.I.",
}
ISO3_NEIGHBOR_NAMES = {
    "ABW": "Aruba", "BHS": "Bahamas", "COL": "Colombia",
    "GLP": "Guadeloupe", "GUF": "French Guiana", "HND": "Honduras",
    "JAM": "Jamaica", "MEX": "Mexico", "MTQ": "Martinique",
    "PAN": "Panama", "PRI": "Puerto Rico", "SXM": "Sint Maarten",
    "VEN": "Venezuela", "VIR": "U.S. V.I.",
}


def country_obs_table(df, iso_col, port_col, names=None):
    rows = []
    for iso, grp in df.groupby(iso_col):
        n_ports = grp[port_col].nunique()
        n_py    = grp.groupby([port_col, "year"]).ngroups
        n_obs   = len(grp)
        name    = names.get(iso, iso) if names else iso
        rows.append({"ISO": iso, "Country": name, "Ports": n_ports,
                     "Port-Years": n_py, "Obs": n_obs})
    return pd.DataFrame(rows)


def write_neighbors_combined_tex(d1_tbl, d2_tbl, filepath):
    d1_rows = d1_tbl.sort_values("Country").reset_index(drop=True)
    d2_rows = d2_tbl.sort_values("Country").reset_index(drop=True)
    n = max(len(d1_rows), len(d2_rows))
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{@{}lrrr@{\\hskip 2em}lrrr@{}}\n")
        f.write("\\hline\\hline\n")
        f.write("\\multicolumn{4}{c}{D1 Neighbors (2007--2015)}"
                " & \\multicolumn{4}{c}{D2 Neighbors (2015--2019)} \\\\\n")
        f.write("\\cline{1-4}\\cline{5-8}\n")
        f.write("Country & Ports & Port-Yrs & Obs"
                " & Country & Ports & Port-Yrs & Obs \\\\\n")
        f.write("\\hline\n")
        for i in range(n):
            if i < len(d1_rows):
                r1   = d1_rows.iloc[i]
                left = (f"{r1['Country']} & {r1['Ports']:,}"
                        f" & {r1['Port-Years']:,} & {r1['Obs']:,}")
            else:
                left = "& & &"
            if i < len(d2_rows):
                r2    = d2_rows.iloc[i]
                right = (f"{r2['Country']} & {r2['Ports']:,}"
                         f" & {r2['Port-Years']:,} & {r2['Obs']:,}")
            else:
                right = "& & &"
            f.write(f"{left} & {right} \\\\\n")
        f.write("\\hline\n")
        f.write(
            f"\\textbf{{Total ({len(d1_rows)})}} & "
            f"\\textbf{{{d1_rows['Ports'].sum():,}}} & "
            f"\\textbf{{{d1_rows['Port-Years'].sum():,}}} & "
            f"\\textbf{{{d1_rows['Obs'].sum():,}}} & "
            f"\\textbf{{Total ({len(d2_rows)})}} & "
            f"\\textbf{{{d2_rows['Ports'].sum():,}}} & "
            f"\\textbf{{{d2_rows['Port-Years'].sum():,}}} & "
            f"\\textbf{{{d2_rows['Obs'].sum():,}}} \\\\\n"
        )
        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")
    print(f"  Written: {filepath}")


def write_partners_tex(partners_tbl, filepath):
    rows      = (partners_tbl.sort_values("Obs", ascending=False)
                 .reset_index(drop=True))
    n         = len(rows)
    n_per_col = -(-n // 3)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}"
                "{@{}lrr@{\\hskip 1.5em}lrr@{\\hskip 1.5em}lrr@{}}\n")
        f.write("\\hline\\hline\n")
        f.write("Country & Ports & Obs"
                " & Country & Ports & Obs"
                " & Country & Ports & Obs \\\\\n")
        f.write("\\hline\n")
        for i in range(n_per_col):
            cells = []
            for col_idx in range(3):
                row_idx = col_idx * n_per_col + i
                if row_idx < n:
                    r = rows.iloc[row_idx]
                    cells.append(f"{r['ISO']} & {r['Ports']:,} & {r['Obs']:,}")
                else:
                    cells.append("& &")
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\hline\n")
        f.write(
            f"\\multicolumn{{9}}{{r}}"
            f"{{\\textbf{{Total: {n} countries, "
            f"{rows['Ports'].sum():,} ports, "
            f"{rows['Obs'].sum():,} obs.}}}} \\\\\n"
        )
        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")
    print(f"  Written: {filepath}")


tbl_d1_nb      = country_obs_table(d1_nb, "iso_a2", "arrival_port_official",
                                   names=ISO2_NAMES)
tbl_d2_partners = country_obs_table(d2_partners, "iso3", "unlocode")
tbl_d2_nb       = country_obs_table(d2_nb, "iso3", "unlocode",
                                    names=ISO3_NEIGHBOR_NAMES)

write_neighbors_combined_tex(tbl_d1_nb, tbl_d2_nb,
                             APPENDIX / "6_subsample_neighbors.tex")
# Partner country list removed from paper — available in replication data.
# (Previously: write_partners_tex(tbl_d2_partners, ...))


# =============================================================================
#   1.3 Subsample diagnostics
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
    diagnose_sample(d1_us, "arrival_port_official", "bwe", "D1 US"),
    diagnose_sample(d1_nb, "arrival_port_official", "bwe", "D1 Neighbors"),
    diagnose_sample(d2_us, "arrival_port_official", "bwe", "D2 US"),
    diagnose_sample(d2_partners, "unlocode", "nb_bwts", "D2 Partners"),
    diagnose_sample(d2_nb, "unlocode", "nb_bwts", "D2 Neighbors"),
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
#   1.4 Occurrence distribution — PPML motivation figure (main text, Section 3)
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
             label=f"Neighbors  (var/mean = {disp_nb:,.0f})")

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
mv_us = (d1_us.groupby(["arrival_port_official", "year"])["occurence"]
               .agg(cell_mean="mean", cell_var="var")
               .dropna()
               .query("cell_mean > 0 and cell_var > 0"))
mv_nb = (d1_nb.groupby(["arrival_port_official", "year"])["occurence"]
               .agg(cell_mean="mean", cell_var="var")
               .dropna()
               .query("cell_mean > 0 and cell_var > 0"))

lm_us = np.log(mv_us["cell_mean"].values)
lv_us = np.log(mv_us["cell_var"].values)
lm_nb = np.log(mv_nb["cell_mean"].values)
lv_nb = np.log(mv_nb["cell_var"].values)

ax_mv.scatter(lm_us, lv_us, alpha=0.25, s=12, color="#2166ac", label="D1 US")
ax_mv.scatter(lm_nb, lv_nb, alpha=0.25, s=12, color="#b2182b", label="D1 Neighbors")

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
py_d1_us       = collapse_port_year(d1_us,       "arrival_port_official")
py_d1_nb       = collapse_port_year(d1_nb,       "arrival_port_official")
py_d2_us       = collapse_port_year(d2_us,       "arrival_port_official")
py_d2_partners = collapse_port_year(d2_partners, "unlocode")
py_d2_nb       = collapse_port_year(d2_nb,       "unlocode")

# Treatment distributions figure removed from paper.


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
for c in ["year", "occurence", "nb_bwts", "mean_bathymetry", "mean_sst",
          "latitude_port", "longitude_port"]:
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

xvars2   = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_str2  = "iso3 + year + species"
port2    = "unlocode"

# PPML-only (OLS removed — count data with extreme overdispersion makes
# OLS inconsistent, Santos Silva & Tenreyro 2006).
r2_base = run_ppml(df2_base, "occurence",     xvars2, fe_str2, port2,
                   label="PPML baseline (2015-2019)")
r2_filt = run_ppml(df2_filt, "occur_persist", xvars2, fe_str2, port2,
                   label="PPML persist. filter (2016-2019)")

# Console summary
print("\n" + "=" * 70)
print("SUMMARY — nb_bwts coefficient (D2 Partners, PPML only)")
print("=" * 70)
for lab, res in [("(1) PPML baseline",        r2_base),
                 ("(2) PPML persist. filter",  r2_filt)]:
    if res is None:
        print(f"  {lab}: FAILED")
        continue
    v = "nb_bwts"
    if v in res:
        c, s, p = res[v]["coef"], res[v]["se"], res[v]["pval"]
        st = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  {lab:35s}  coef={c:9.4f}  SE=({s:.4f})  {st}  N={res['_nobs']:,}")

# Build LaTeX table (2-column PPML, fragment for \input{} in main.tex)
def _cell(res, var, what):
    if res is None or var not in res: return None
    return res[var][what]

treat2 = "nb_bwts"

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
tex2.append(r"\textit{nb\_bwts} & " + c1 + " & " + c2 + r" \\")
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
#   PART 3 — D1 persistence-filtered robustness (U.S. ports) — PPML only
# ##############################################################################

print("\n" + "=" * 70)
print("PART 3: D1 Persistence Filter (U.S. ports) — PPML only")
print("=" * 70)

# Work on a fresh copy; add numeric coercions defensively
df3 = d1_us.copy()
for c in ["year", "occurence", "bwe", "mean_sst", "mean_bathymetry",
          "n_arrivals", "survey"]:
    if c in df3.columns:
        df3[c] = pd.to_numeric(df3[c], errors="coerce")
for c in ["arrival_port_official", "species"]:
    if c in df3.columns:
        df3[c] = df3[c].astype(str)

# Interaction terms for trend-adjusted PPML spec (year centered at 2009)
df3["Post2012"]      = (df3["year"] >= 2012).astype(float)
df3["post_bwe"]      = df3["Post2012"] * df3["bwe"]
df3["year_c"]        = df3["year"] - 2009
df3["year_bwe"]      = df3["year_c"] * df3["bwe"]

# Persistence-filtered outcome
df3 = df3.sort_values(["arrival_port_official", "species", "year"]
                      ).reset_index(drop=True)
df3["appear_t"]      = (df3["occurence"] > 0).astype(float)
df3["lag_appear"]    = (df3.groupby(["arrival_port_official", "species"])
                        ["appear_t"].shift(1))
df3["occur_persist"] = df3["occurence"] * df3["lag_appear"].fillna(0)

df3_base = df3.copy()
df3_filt = df3[df3["lag_appear"].notna()].copy().reset_index(drop=True)

print(f"\nUS base sample:     {len(df3_base):,} obs  "
      f"years: {sorted(df3_base['year'].dropna().astype(int).unique())}")
print(f"US filtered sample: {len(df3_filt):,} obs  "
      f"years: {sorted(df3_filt['year'].dropna().astype(int).unique())}")

fe_str3    = "arrival_port_official + year + species"
port3      = "arrival_port_official"
xvars3     = ["post_bwe", "bwe", "year_bwe",
              "mean_sst", "mean_bathymetry", "n_arrivals", "survey"]
treat3     = "post_bwe"

r3_1 = run_ppml(df3_base, "occurence",     xvars3, fe_str3, port3,
                label="PPML baseline (2007-2015)")
r3_2 = run_ppml(df3_filt, "occur_persist", xvars3, fe_str3, port3,
                label="PPML persist. filter (2008-2015)")

# Console summary
print("\n" + "=" * 70)
print("SUMMARY — Post2012 x BWE coefficient (D1 US, PPML only)")
print("=" * 70)
for lab, res in [("(1) PPML baseline", r3_1), ("(2) PPML persist. filter", r3_2)]:
    if res is None:
        print(f"  {lab}: FAILED")
        continue
    if treat3 in res:
        c, s, p = res[treat3]["coef"], res[treat3]["se"], res[treat3]["pval"]
        st = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  {lab:40s}  coef={c:9.4f}  SE=({s:.4f})  {st}  N={res['_nobs']:,}")

# Build LaTeX table — 2 columns (baseline, persistence filter), PPML only
coef_cells3, se_cells3, nobs_cells3 = [], [], []
for res in [r3_1, r3_2]:
    if res is None or treat3 not in res:
        coef_cells3.append("--"); se_cells3.append(""); nobs_cells3.append("--")
    else:
        c, s, p, n = (res[treat3]["coef"], res[treat3]["se"],
                      res[treat3]["pval"], res["_nobs"])
        coef_cells3.append(fmt_coef(c, p))
        se_cells3.append(fmt_se(s))
        nobs_cells3.append(f"{int(n):,}")

treat_label3 = r"\textit{Post2012} $\times$ \textit{BWE}"
lines3 = [
    r"\begin{tabular}{lcc}",
    r"\hline\hline",
    r" & (1) Baseline & (2) Persist.\ filter \\",
    r"\hline",
    r"\multicolumn{3}{l}{\textit{Panel A: Occurrence (U.S.\ ports, PPML)}} \\[2pt]",
]
lines3.append(" & ".join([treat_label3] + coef_cells3) + r" \\")
lines3.append(" & ".join([""] + se_cells3) + r" \\")
lines3.append(r"\hline")
lines3.append(" & ".join([r"Observations"] + nobs_cells3) + r" \\")
lines3.append(r"Port FE        & \cmark & \cmark \\")
lines3.append(r"Year FE        & \cmark & \cmark \\")
lines3.append(r"Species FE     & \cmark & \cmark \\")
lines3.append(r"Sample years   & 2007--2015 & 2008--2015 \\")
lines3.append(r"\hline\hline")
lines3.append(r"\end{tabular}")

out3 = APPENDIX / "6c_tab_persist_D1.tex"
out3.write_text("\n".join(lines3) + "\n", encoding="utf-8")
print(f"\nTable written to: {out3}")
print("=== Part 3 (D1 persistence filter) complete ===")


# =============================================================================
#   Summary
# =============================================================================
print("\n=== 4_a_appendix.py complete ===")
print(f"  All outputs: {APPENDIX}")
