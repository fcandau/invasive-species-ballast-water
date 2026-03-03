"""
6_appendix.py

Descriptive statistics, distribution plots, and subsample diagnostics
for the Invasive Species & Ballast Water paper.

Outputs:
  Output/Appendix/6_stat_desc_D1.tex           – D1 descriptive statistics (US + Neighbors)
  Output/Appendix/6_stat_desc_D2.tex           – D2 descriptive statistics (US + Partners + Neighbors)
  Output/Appendix/6_subsample_neighbors.tex    – D1 & D2 neighbor countries (side-by-side)
  Output/Appendix/6_subsample_partners.tex     – D2 partner countries (3-column layout)
  Output/Appendix/6_subsample_diag.tex         – red-flag diagnostics per sample
  Output/Appendix/6_dep_var_distributions.png  – distribution of dependent variables
  Output/Appendix/6_treatment_distributions.png– distribution of treatment variables
  Output/Appendix/6_panel_completeness.png     – panel completeness heatmap

Run after 0_prepa_data.py (needs Data/Processed/*.csv).
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# =============================================================================
#   Paths
# =============================================================================
ROOT = Path(r"C:\Users\fcanda01\Desktop\Recherche\Invasive")
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT = ROOT / "Output"
APPENDIX = OUTPUT / "Appendix"
APPENDIX.mkdir(parents=True, exist_ok=True)

# =============================================================================
#   Load data
# =============================================================================
d1 = pd.read_csv(PROCESSED / "D1_data.csv")
d2_us = pd.read_csv(PROCESSED / "D2_US_data.csv")
d2_noUS = pd.read_csv(PROCESSED / "D2_noUS_data.csv")

# --- Sample filters ---
# D1: keep 2007-2015 (2005-2006 dropped due to left-censoring of first detections;
# policy = 2012). Must match 1_estim_D1.do sample exactly.
d1 = d1[(d1["year"] > 2006) & (d1["year"] < 2016)].copy()
d1_us = d1[d1["port_country"] == "US"].copy()
d1_nb = d1[d1["keep_flag"] == 1].copy()

# D2 neighbors ISO3 set (matches 3_b_estim_D2.py)
neighbor_iso3 = {
    "ABW", "ATG", "BHS", "BLZ", "BRB", "CRI", "CUB", "CYM",
    "DMA", "DOM", "GRD", "HND", "HTI", "JAM", "KNA", "LCA",
    "MAF", "MSR", "MEX", "NIC", "PAN", "PRI", "TCA", "TTO",
    "VEN", "VGB", "VIR",
    "COL", "GLP", "MTQ", "SXM", "GUF", "CUW", "BES", "AIA",
    "BLM", "VCT",
}
# D2: defensive year filter (data should already be 2015-2019, but be explicit)
d2_us = d2_us[(d2_us["year"] >= 2015) & (d2_us["year"] <= 2019)].copy()
d2_noUS = d2_noUS[(d2_noUS["year"] >= 2015) & (d2_noUS["year"] <= 2019)].copy()

d2_partners = d2_noUS.copy()
d2_nb = d2_noUS[d2_noUS["iso3"].isin(neighbor_iso3)].copy()

# D1: compute interaction for descriptive stats
d1_us["policy_bwe"] = d1_us["policy"] * d1_us["bwe"]
d1_nb["policy_bwe"] = d1_nb["policy"] * d1_nb["bwe"]


# =============================================================================
#   Helper: port-year collapse (for variables defined at port-year level)
# =============================================================================
def collapse_port_year(df, port_col, extra_cols=None):
    """Collapse to port-year, taking first of port-year-level vars."""
    agg = {
        "new_arrivals": "first",
        "richness": "first",
        "shannon": "first",
    }
    # Port-year-level treatment/control variables
    for c in ["bwe", "log_bwe", "policy", "policy_bwe", "n_arrivals",
              "nb_bwts", "survey",
              "mean_bathymetry", "mean_sst"]:
        if c in df.columns:
            agg[c] = "mean"
    if extra_cols:
        for c in extra_cols:
            if c in df.columns:
                agg[c] = "first"
    return df.groupby([port_col, "year"], as_index=False).agg(agg)


# =============================================================================
#   1. Descriptive statistics table (5 panels)
# =============================================================================
def desc_stats(series, name, total_n=None):
    """Compute descriptive stats for one variable.

    total_n: if provided, used to compute Missing % (total_n - len(non-NA)).
    """
    s = series.dropna()
    n_total = total_n if total_n is not None else len(series)
    n_missing = n_total - len(s)
    return {
        "Variable": name,
        "N": int(len(s)),
        "Mean": s.mean(),
        "SD": s.std(),
        "Min": s.min(),
        "Median": s.median(),
        "Max": s.max(),
        "Zeros (\\%)": 100 * (s == 0).mean() if len(s) > 0 else np.nan,
        "Miss. (\\%)": 100 * n_missing / n_total if n_total > 0 else np.nan,
    }


def panel_stats(df, port_col, depvars_spec, treat_vars, control_vars, label):
    """Build descriptive stats for one sample panel.

    depvars_spec: list of (colname, display_name, level) where level is
        'obs' (use raw rows) or 'py' (collapse to port-year first).
    treat_vars / control_vars: list of (colname, display_name, level).
        level = 'py' means stats are computed on collapsed port-year data.
    """
    rows = []
    # Collapse once for port-year level variables
    py = collapse_port_year(df, port_col)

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


# --- Define variables per sample ---
depvars_d1 = [
    ("occurence", "Occurrence", "obs"),
    ("shannon", "Shannon H$'$", "py"),
    ("new_arrivals", "New Arrivals", "py"),
]
treat_d1 = [
    ("policy", "Policy (post-2012)", "py"),
    ("bwe", "BWE (million MT)", "py"),
    ("policy_bwe", "Policy $\\times$ BWE", "py"),
]
controls_d1 = [
    ("n_arrivals", "Vessel Arrivals", "py"),
    ("survey", "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry", "Bathymetry (m)", "py"),
    ("mean_sst", "SST ($^\\circ$C)", "py"),
]

depvars_d2 = [
    ("occurence", "Occurrence", "obs"),
    ("shannon", "Shannon H$'$", "py"),
    ("new_arrivals", "New Arrivals", "py"),
]
treat_d2_us = [
    ("bwe", "BWE (million MT)", "py"),
]
controls_d2_us = [
    ("n_arrivals", "Vessel Arrivals", "py"),
    ("survey", "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry", "Bathymetry (m)", "py"),
    ("mean_sst", "SST ($^\\circ$C)", "py"),
]
treat_d2_noUS = [("nb_bwts", "BWTS Vessels from US", "py")]
controls_d2_noUS = [
    ("survey", "Survey Effort (GBIF datasets)", "py"),
    ("mean_bathymetry", "Bathymetry (m)", "py"),
    ("mean_sst", "SST ($^\\circ$C)", "py"),
]

panels_d1 = [
    ("D1 US", panel_stats(d1_us, "arrival_port_official",
                          depvars_d1, treat_d1, controls_d1, "D1 US")),
    ("D1 Neighbors", panel_stats(d1_nb, "arrival_port_official",
                                 depvars_d1, treat_d1, controls_d1, "D1 NB")),
]
panels_d2 = [
    ("D2 US", panel_stats(d2_us, "arrival_port_official",
                          depvars_d2, treat_d2_us, controls_d2_us, "D2 US")),
    ("D2 Partners", panel_stats(d2_partners, "unlocode",
                                depvars_d2, treat_d2_noUS, controls_d2_noUS, "D2 Partners")),
    ("D2 Neighbors", panel_stats(d2_nb, "unlocode",
                                 depvars_d2, treat_d2_noUS, controls_d2_noUS, "D2 NB")),
]


def fmt_num(x, col):
    """Format a number for the LaTeX table."""
    if pd.isna(x):
        return ""
    if col == "N":
        return f"{int(x):,}"
    if col in ("Zeros (\\%)", "Miss. (\\%)"):
        return f"{x:.1f}"
    if abs(x) >= 1000:
        return f"{x:,.1f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    return f"{x:.4f}"


def write_stat_desc_tex(panels, filepath):
    """Write the 5-panel descriptive statistics table."""
    cols = ["N", "Mean", "SD", "Min", "Median", "Max",
            "Zeros (\\%)", "Miss. (\\%)"]
    ncols = len(cols) + 1  # +1 for Variable column

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n")
        f.write("\\hline\\hline\n")
        header = " & ".join([""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols])
        f.write(header + " \\\\\n")
        f.write("\\hline\n")

        for i, (title, df_panel) in enumerate(panels):
            # Panel header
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


write_stat_desc_tex(panels_d1, APPENDIX / "6_stat_desc_D1.tex")
write_stat_desc_tex(panels_d2, APPENDIX / "6_stat_desc_D2.tex")


# =============================================================================
#   2. Observations per country (neighbor and partner samples)
# =============================================================================

# --- Country name mappings ---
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
    """Count ports, port-years, and obs per country."""
    rows = []
    for iso, grp in df.groupby(iso_col):
        n_ports = grp[port_col].nunique()
        n_py = grp.groupby([port_col, "year"]).ngroups
        n_obs = len(grp)
        name = names.get(iso, iso) if names else iso
        rows.append({"ISO": iso, "Country": name, "Ports": n_ports,
                      "Port-Years": n_py, "Obs": n_obs})
    return pd.DataFrame(rows)


def write_neighbors_combined_tex(d1_tbl, d2_tbl, filepath):
    """Write side-by-side D1/D2 neighbor country table."""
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
                r1 = d1_rows.iloc[i]
                left = (f"{r1['Country']} & {r1['Ports']:,}"
                        f" & {r1['Port-Years']:,} & {r1['Obs']:,}")
            else:
                left = "& & &"
            if i < len(d2_rows):
                r2 = d2_rows.iloc[i]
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
    """Write D2 partners table in 3-column layout."""
    rows = (partners_tbl.sort_values("Obs", ascending=False)
            .reset_index(drop=True))
    n = len(rows)
    n_per_col = -(-n // 3)  # ceiling division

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
                    cells.append(f"{r['ISO']} & {r['Ports']:,}"
                                 f" & {r['Obs']:,}")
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


# Build tables
tbl_d1_nb = country_obs_table(d1_nb, "iso_a2", "arrival_port_official",
                              names=ISO2_NAMES)
tbl_d2_partners = country_obs_table(d2_partners, "iso3", "unlocode")
tbl_d2_nb = country_obs_table(d2_nb, "iso3", "unlocode",
                              names=ISO3_NEIGHBOR_NAMES)

write_neighbors_combined_tex(tbl_d1_nb, tbl_d2_nb,
                             APPENDIX / "6_subsample_neighbors.tex")
write_partners_tex(tbl_d2_partners, APPENDIX / "6_subsample_partners.tex")


# =============================================================================
#   3. Subsample diagnostics (red flags)
# =============================================================================
def diagnose_sample(df, port_col, treat_col, sample_label,
                    is_port_year_treat=False):
    """Compute red-flag diagnostics for one sample."""
    n_obs = len(df)
    n_ports = df[port_col].nunique()
    n_years = df["year"].nunique()
    py = df.groupby([port_col, "year"]).ngroups
    n_species = df["species"].nunique() if "species" in df.columns else 0

    # Balanced panel check
    max_py = n_ports * n_years
    panel_balance = py / max_py if max_py > 0 else np.nan

    # Singleton ports (appear in only 1 year)
    port_years = df.groupby(port_col)["year"].nunique()
    n_singleton_ports = (port_years == 1).sum()

    # Singleton years (only 1 port)
    year_ports = df.groupby("year")[port_col].nunique()
    n_singleton_years = (year_ports == 1).sum()

    # Treatment variation (at port-year level)
    py_df = collapse_port_year(df, port_col)
    if treat_col and treat_col in py_df.columns:
        treat = py_df[treat_col].dropna()
        treat_zero_pct = 100 * (treat == 0).mean()
        treat_mean = treat.mean()
        treat_sd = treat.std()
    else:
        treat_zero_pct = np.nan
        treat_mean = np.nan
        treat_sd = np.nan

    # Occurrence: zeros and overdispersion (var/mean ratio)
    if "occurence" in df.columns:
        occ = df["occurence"].dropna()
        occ_zero_pct = 100 * (occ == 0).mean()
        occ_var_mean = occ.var() / occ.mean() if occ.mean() > 0 else np.nan
    else:
        occ_zero_pct = np.nan
        occ_var_mean = np.nan

    # New arrivals overdispersion
    if "new_arrivals" in py_df.columns:
        na_vals = py_df["new_arrivals"].dropna()
        na_var_mean = na_vals.var() / na_vals.mean() if na_vals.mean() > 0 else np.nan
    else:
        na_var_mean = np.nan

    # Shannon = 0 port-years
    sha_zero = 100 * (py_df["shannon"] == 0).mean() if "shannon" in py_df.columns else np.nan
    sha_nan = 100 * py_df["shannon"].isna().mean() if "shannon" in py_df.columns else np.nan

    return {
        "Sample": sample_label,
        "Obs (port-yr-sp)": n_obs,
        "Clusters (ports)": n_ports,
        "Years": n_years,
        "Port-Years": py,
        "Species": n_species,
        "Panel balance (\\%)": f"{100 * panel_balance:.1f}" if not np.isnan(panel_balance) else "",
        "Singleton ports": n_singleton_ports,
        "Singleton years": n_singleton_years,
        "Treatment zeros (\\%)": f"{treat_zero_pct:.1f}" if not np.isnan(treat_zero_pct) else "",
        "Treatment mean": f"{treat_mean:.3f}" if not np.isnan(treat_mean) else "",
        "Occ. zeros (\\%)": f"{occ_zero_pct:.1f}" if not np.isnan(occ_zero_pct) else "",
        "Occ. var/mean": f"{occ_var_mean:.1f}" if not np.isnan(occ_var_mean) else "",
        "New arr. var/mean": f"{na_var_mean:.1f}" if not np.isnan(na_var_mean) else "",
        "Shannon = 0 (\\%)": f"{sha_zero:.1f}" if not np.isnan(sha_zero) else "",
        "Shannon miss. (\\%)": f"{sha_nan:.1f}" if not np.isnan(sha_nan) else "",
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
    """Write diagnostics table (samples as columns)."""
    # Transpose: metrics as rows, samples as columns
    metrics = [c for c in diag_df.columns if c != "Sample"]
    samples = diag_df["Sample"].tolist()

    with open(filepath, "w", encoding="utf-8") as f:
        ncols = len(samples)
        f.write("\\begin{tabular}{l" + "r" * ncols + "}\n")
        f.write("\\hline\\hline\n")
        header = " & ".join([""] + [f"\\multicolumn{{1}}{{c}}{{{s}}}"
                                    for s in samples])
        f.write(header + " \\\\\n")
        f.write("\\hline\n")

        for metric in metrics:
            vals = []
            for _, row in diag_df.iterrows():
                v = row[metric]
                if isinstance(v, (int, np.integer)):
                    vals.append(f"{v:,}")
                else:
                    vals.append(str(v))
            f.write(metric + " & " + " & ".join(vals) + " \\\\\n")

        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")

    print(f"  Written: {filepath}")


write_diag_tex(diag_df, APPENDIX / "6_subsample_diag.tex")


# =============================================================================
#   4. Distribution plots for dependent variables
# =============================================================================
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})

fig, axes = plt.subplots(3, 2, figsize=(10, 10))
fig.suptitle("Distribution of Dependent Variables", fontsize=13, y=0.98)

# Collapse to port-year for new_arrivals and shannon
py_d1_us = collapse_port_year(d1_us, "arrival_port_official")
py_d1_nb = collapse_port_year(d1_nb, "arrival_port_official")
py_d2_us = collapse_port_year(d2_us, "arrival_port_official")
py_d2_partners = collapse_port_year(d2_partners, "unlocode")
py_d2_nb = collapse_port_year(d2_nb, "unlocode")

dep_vars = [
    ("occurence", "Occurrence (count)", "obs"),
    ("shannon", "Shannon H'", "py"),
    ("new_arrivals", "New Arrivals (count)", "py"),
]

# D1 samples (left column), D2 samples (right column)
sample_sets = [
    ("D1", [("US", d1_us, py_d1_us), ("Neighbors", d1_nb, py_d1_nb)]),
    ("D2", [("US", d2_us, py_d2_us),
            ("Partners", d2_partners, py_d2_partners),
            ("Neighbors", d2_nb, py_d2_nb)]),
]

colors_d1 = ["#2166ac", "#b2182b"]
colors_d2 = ["#2166ac", "#4daf4a", "#b2182b"]

for row_i, (varname, varlabel, level) in enumerate(dep_vars):
    for col_i, (set_label, samples) in enumerate(sample_sets):
        ax = axes[row_i, col_i]
        colors = colors_d1 if set_label == "D1" else colors_d2

        for k, (slabel, df_obs, df_py) in enumerate(samples):
            source = df_obs if level == "obs" else df_py
            vals = source[varname].dropna()
            if len(vals) == 0:
                continue

            # Use log scale for occurrence (heavy tail)
            if varname == "occurence":
                vals_plot = np.log1p(vals)
                xlabel = f"log(1 + {varlabel})"
            else:
                vals_plot = vals
                xlabel = varlabel

            ax.hist(vals_plot, bins=50, alpha=0.5, label=slabel,
                    color=colors[k], edgecolor="none", density=True)
            xlabel_final = xlabel

        ax.set_title(f"{set_label}: {varlabel}")
        ax.set_xlabel(xlabel_final if varname == "occurence" else varlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(APPENDIX /"6_dep_var_distributions.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"  Written: {APPENDIX /'6_dep_var_distributions.png'}")


# =============================================================================
#   5. Treatment variable distributions
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
fig.suptitle("Distribution of Treatment Variables", fontsize=13, y=0.98)

# Collapse treatment vars to port-year level (avoid species-level replication)
# Reuse py_ objects already created for dep var distributions
# D1: BWE
ax = axes[0, 0]
for label, py_df, color in [("US", py_d1_us, "#2166ac"), ("Neighbors", py_d1_nb, "#b2182b")]:
    vals = py_df["bwe"].dropna()
    ax.hist(vals[vals > 0], bins=50, alpha=0.5, label=label,
            color=color, edgecolor="none", density=True)
ax.set_title("D1: BWE (million MT, > 0)")
ax.set_xlabel("BWE (million MT)")
ax.set_ylabel("Density")
ax.legend(fontsize=8)

# D2 US: BWE (same variable as D1)
ax = axes[0, 1]
vals = py_d2_us["bwe"].dropna()
vals_pos = vals[vals > 0]
if len(vals_pos) > 0:
    ax.hist(vals_pos, bins=50, alpha=0.7, color="#2166ac",
            edgecolor="none", density=True)
ax.set_title("D2 US: BWE (million MT, > 0)")
ax.set_xlabel("BWE (million MT)")
ax.set_ylabel("Density")

# D2 Partners/Neighbors: nb_bwts
ax = axes[1, 0]
for label, py_df, color in [("Partners", py_d2_partners, "#4daf4a"),
                              ("Neighbors", py_d2_nb, "#b2182b")]:
    vals = py_df["nb_bwts"].dropna()
    ax.hist(vals, bins=50, alpha=0.5, label=label,
            color=color, edgecolor="none", density=True)
ax.set_title("D2 non-US: BWTS Vessels from US")
ax.set_xlabel("nb_bwts")
ax.set_ylabel("Density")
ax.legend(fontsize=8)

# D2 Partners/Neighbors: nb_bwts > 0 (zoom)
ax = axes[1, 1]
for label, py_df, color in [("Partners", py_d2_partners, "#4daf4a"),
                              ("Neighbors", py_d2_nb, "#b2182b")]:
    vals = py_df["nb_bwts"].dropna()
    vals_pos = vals[vals > 0]
    if len(vals_pos) > 0:
        ax.hist(vals_pos, bins=50, alpha=0.5, label=label,
                color=color, edgecolor="none", density=True)
ax.set_title("D2 non-US: BWTS Vessels (> 0 only)")
ax.set_xlabel("nb_bwts")
ax.set_ylabel("Density")
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(APPENDIX /"6_treatment_distributions.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"  Written: {APPENDIX /'6_treatment_distributions.png'}")


# =============================================================================
#   6. Panel completeness heatmap (ports × years)
# =============================================================================
def plot_panel_completeness(df, port_col, title, ax):
    """Show number of species observed per port-year as a heatmap."""
    pivot = df.groupby([port_col, "year"])["species"].nunique().unstack(fill_value=0)
    # Sort ports by total observations
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    # Truncate to top 40 ports for readability
    if len(pivot) > 40:
        pivot = pivot.iloc[:40]
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Port (top {len(pivot)})")
    years = pivot.columns.tolist()
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, fontsize=7)
    ax.set_yticks([])
    return im


fig, axes = plt.subplots(1, 5, figsize=(20, 6))
fig.suptitle("Panel Completeness: Species Count per Port-Year",
             fontsize=13, y=1.02)

im1 = plot_panel_completeness(d1_us, "arrival_port_official", "D1 US", axes[0])
im2 = plot_panel_completeness(d1_nb, "arrival_port_official", "D1 Neighbors", axes[1])
im3 = plot_panel_completeness(d2_us, "arrival_port_official", "D2 US", axes[2])
im4 = plot_panel_completeness(d2_partners, "unlocode", "D2 Partners", axes[3])
im5 = plot_panel_completeness(d2_nb, "unlocode", "D2 Neighbors", axes[4])

# Individual colorbars per panel (each has different species-count range)
for im, ax in zip([im1, im2, im3, im4, im5], axes):
    fig.colorbar(im, ax=ax, shrink=0.6)
plt.tight_layout()
fig.savefig(APPENDIX /"6_panel_completeness.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"  Written: {APPENDIX /'6_panel_completeness.png'}")


# =============================================================================
#   Summary
# =============================================================================
print("\n=== 6_appendix.py complete ===")
print(f"  All outputs: {APPENDIX}")
