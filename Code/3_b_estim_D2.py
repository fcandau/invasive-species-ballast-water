"""
3_b_estim_D2.py

D2 Policy — Partners & Neighbors regressions, 2015-2019.
Produces one panel table:
    Output/Tables/3_tab_all_D2.tex   (US col: BWE, from 3_a_estim_D2.do)

Three panels (A: Occurrence, B: Shannon H', C: New Arrivals):
  Col 1:    US PPML (from Stata fragment)
  Col 2:    Partners OLS  — Conley spatial HAC SE (500 km cutoff)
  Col 3:    Partners PPML — cluster SE at port level
  Col 4:    Neighbors OLS  — Conley spatial HAC SE
  Col 5:    Neighbors PPML — cluster SE at port level
  Panel B (Shannon): US col uses PPML; OLS cols kept for Conley SE inference.
"""

import pandas as pd
import numpy as np
import pyfixest as pf
from scipy.stats import norm
from wildboottest.wildboottest import WildboottestCL
from pathlib import Path
import re
import warnings
warnings.filterwarnings("ignore", message=".*singleton.*")

ROOT = Path(r"c:\Users\fcanda01\Desktop\Recherche\Invasive")
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT = ROOT / "Output"
TAB = OUTPUT / "Tables"
APPENDIX = OUTPUT / "Appendix"
TAB.mkdir(parents=True, exist_ok=True)
APPENDIX.mkdir(parents=True, exist_ok=True)

CONLEY_CUTOFF_KM = 500


# ==============================================================================
# Spatial helpers
# ==============================================================================

def haversine_matrix(lats, lons):
    """Pairwise haversine distances in km between arrays of lat/lon."""
    R = 6371.0
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :])
         * np.sin(dlon / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ==============================================================================
# OLS with Conley spatial HAC SE
# ==============================================================================

def run_ols_conley(data, dep_var, xvars, fe_str, port_col,
                   lat_col="latitude_port", lon_col="longitude_port",
                   cutoff_km=CONLEY_CUTOFF_KM, label=""):
    """OLS with absorbed FE and Conley (1999) spatial HAC standard errors.

    Uses Bartlett (triangular) kernel: K(d) = max(0, 1 - d/cutoff).
    Scores are aggregated by port before computing the spatial covariance,
    so within-port correlation is fully accounted for (as in clustering).
    Includes G/(G-1) * (N-1)/(N-k) finite-sample correction (cf. Colella
    et al. 2023, acreg).
    """
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"

    # Clean data
    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed = [dep_var] + xvars + [port_col, lat_col, lon_col] + fe_cols
    data_clean = data.dropna(
        subset=[c for c in needed if c in data.columns]
    ).reset_index(drop=True)

    # Run OLS with iid SE (will be replaced by Conley)
    # fixef_rm="singleton" matches PPML default (Correia 2015)
    fit = pf.feols(formula, data=data_clean, vcov="iid", fixef_rm="singleton")

    resid = np.array(fit._u_hat).flatten()
    X_dm = np.array(fit._X)  # FE-demeaned regressors
    n = fit._N
    k = X_dm.shape[1]
    coefnames = list(fit._coefnames)

    # Use pyfixest's retained data (singletons already removed)
    data_fitted = fit._data.reset_index(drop=True)

    # Dimension check
    if n != len(data_fitted):
        print(f"  WARNING: dim mismatch ({n} vs {len(data_fitted)}), "
              "falling back to cluster SE")
        fit2 = pf.feols(formula, data=data_clean,
                        vcov={"CRV1": port_col}, fixef_rm="singleton")
        return _pack_feols(fit2, xvars, label + " [cluster fallback]")

    # --- Port aggregation ---
    ports = data_fitted[port_col].values
    unique_ports = np.unique(ports)
    n_ports = len(unique_ports)
    port_map = {p: i for i, p in enumerate(unique_ports)}
    port_idx = np.array([port_map[p] for p in ports])

    # One coordinate per port (from fitted sample, singletons removed)
    pc = data_fitted.groupby(port_col)[[lat_col, lon_col]].first()
    lats = pc.loc[unique_ports, lat_col].values.astype(float)
    lons = pc.loc[unique_ports, lon_col].values.astype(float)

    # Score matrix: s_i = e_i * x_tilde_i  (n x k)
    scores = resid[:, np.newaxis] * X_dm

    # Aggregate scores by port (equivalent to within-port clustering)
    port_scores = np.zeros((n_ports, k))
    for j in range(n_ports):
        mask = port_idx == j
        port_scores[j] = scores[mask].sum(axis=0)

    # Distance matrix & Bartlett (triangular) kernel
    dist = haversine_matrix(lats, lons)
    K = np.maximum(0.0, 1.0 - dist / cutoff_km)

    # Sandwich: V = H^{-1} M H^{-1}
    meat = port_scores.T @ K @ port_scores
    bread_inv = np.linalg.inv(X_dm.T @ X_dm)
    V = bread_inv @ meat @ bread_inv

    # Finite-sample correction: G/(G-1) * (N-1)/(N-k)
    #   G = number of ports (spatial clusters), N = observations, k = regressors
    correction = (n_ports / (n_ports - 1)) * ((n - 1) / (n - k))
    V = V * correction

    se_conley = np.sqrt(np.diag(V))

    coefs = fit.coef().values
    t_stats = coefs / se_conley
    p_vals = 2 * (1 - norm.cdf(np.abs(t_stats)))

    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": se_conley[i], "pval": p_vals[i]}
    result["_nobs"] = n
    result["_n_ports"] = n_ports
    result["_label"] = label

    print(f"\n=== {label} === N={n}  n_ports={n_ports}  cutoff={cutoff_km}km")
    for v in xvars:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  {v:30s}  {c:10.4f}  ({s:.4f})  {star}")

    return result


# ==============================================================================
# PPML with cluster SE
# ==============================================================================

def run_ppml(data, dep_var, xvars, fe_str, port_col, label=""):
    """PPML (Poisson pseudo-ML) with absorbed FE, clustered at port."""
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"

    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed = [dep_var] + xvars + [port_col] + fe_cols
    data_clean = data.dropna(
        subset=[c for c in needed if c in data.columns]
    ).reset_index(drop=True)

    try:
        fit = pf.fepois(formula, data=data_clean, vcov={"CRV1": port_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None

    return _pack_feols(fit, xvars, label)


def _pack_feols(fit, xvars, label):
    """Pack a pyfixest fit into a standardised result dict."""
    coefs = fit.coef().values
    ses = fit.se().values
    pvals = fit.pvalue().values
    coefnames = list(fit._coefnames)

    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
    result["_nobs"] = fit._N
    result["_label"] = label

    print(f"\n=== {label} === N={fit._N}")
    for v in xvars:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  {v:30s}  {c:10.4f}  ({s:.4f})  {star}")

    return result


# ==============================================================================
# Wild cluster bootstrap (for few-cluster inference on Neighbors)
# ==============================================================================

BOOT_REPS = 9999
SEED = 42


def wild_bootstrap_pval(data, dep_var, xvars, cluster_var, param, fe_str):
    """Wild cluster bootstrap p-value for `param` using Rademacher weights."""
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fit = pf.feols(formula, data=data, vcov={"CRV1": cluster_var},
                   fixef_rm="singleton")
    Y = np.array(fit._Y).flatten().astype(np.float64)
    X = np.array(fit._X).astype(np.float64)
    xnames = list(fit._coefnames)
    param_idx = xnames.index(param)
    R = np.zeros(X.shape[1])
    R[param_idx] = 1.0
    cluster_ids = pd.Categorical(fit._data[cluster_var].values).codes.astype(np.int32)
    n_clusters = len(np.unique(cluster_ids))
    boot = WildboottestCL(X=X, Y=Y, cluster=cluster_ids, R=R,
                          B=BOOT_REPS, seed=SEED)
    boot.get_scores(bootstrap_type="11", impose_null=True)
    boot.get_weights(weights_type="rademacher")
    boot.get_numer()
    boot.get_denom()
    boot.get_tboot()
    boot.get_vcov()
    boot.get_tstat()
    boot.get_pvalue(pval_type="two-tailed")
    print(f"  Wild bootstrap ({BOOT_REPS} reps, {n_clusters} clusters): "
          f"p={boot.pvalue:.4f}")
    return boot.pvalue


# ==============================================================================
# Table-building helpers
# ==============================================================================

def fmt_coef(val):
    return f"{val:9.4f}"

def fmt_se(val):
    return f"({val:.4f})"

def star_sym(p):
    if p < 0.01:
        return r"\sym{***}"
    elif p < 0.05:
        return r"\sym{**}"
    elif p < 0.10:
        return r"\sym{*}"
    return ""

CELL_W = 21

def empty_cell():
    return " " * CELL_W

def pad(s, w=CELL_W):
    return f"{s:>{w}}"

def coef_cell_dict(result, var):
    """(coef_str, se_str) from a result dict; empty if missing."""
    if result is None or var not in result:
        return (empty_cell(), empty_cell())
    c = result[var]["coef"]
    s = result[var]["se"]
    p = result[var]["pval"]
    sym = star_sym(p)
    c_str = f"     {fmt_coef(c)}{sym:12s}"
    s_str = f"    {fmt_se(s):21s}"
    return (c_str, s_str)


def extract_stata_cells(stata_lines, var_label):
    """Find coef and SE lines for a variable in the Stata 1-col fragment."""
    for i, line in enumerate(stata_lines):
        if line.startswith(var_label):
            coef_line = line
            se_line = stata_lines[i + 1] if i + 1 < len(stata_lines) else ""
            coef_part = coef_line.split("&", 1)[1]
            coef_part = re.sub(r'\\\\$', '', coef_part)
            coef_cells = [c.strip() for c in coef_part.split("&")]
            se_part = se_line.split("&", 1)[1] if "&" in se_line else ""
            se_part = re.sub(r'\\\\$', '', se_part)
            se_cells = [c.strip() for c in se_part.split("&")]
            # Return only the first cell (single US column)
            return coef_cells[:1], se_cells[:1]
    return None, None


def extract_stata_stat(stata_lines, label):
    """Extract a single-row stat (Observations, etc.) from Stata fragment."""
    for line in stata_lines:
        if line.startswith(label):
            part = line.split("&", 1)[1]
            part = re.sub(r'\\\\$', '', part)
            cells = [c.strip() for c in part.split("&")]
            # Return only the first cell (single US column)
            return cells[:1]
    return None


# ------------------------------------------------------------------
# Main table builder (5 columns)
# ------------------------------------------------------------------

def build_panel_table(panels, output_path, us_treat_label="BWE (M MT)",
                      us_treat_row_label=None, single_treat_row=False):
    """Build a single panel table with 5 columns.

    Parameters
    ----------
    panels : list of dicts with keys:
        "label"           : str
        "stata_frag"      : Path to Stata 1-col fragment (US All)
        "res_part_ols"    : result dict for Partners OLS (Conley)
        "res_part_ppml"   : result dict for Partners PPML
        "res_neigh_ols"   : result dict for Neighbors OLS (Conley)
        "res_neigh_ppml"  : result dict for Neighbors PPML
    us_treat_label : str
        Variable label as it appears in the Stata fragment (for extraction).
    us_treat_row_label : str or None
        Row label in the output table. Defaults to us_treat_label.
    single_treat_row : bool
        If True, place US and non-US treatment coefficients on a single row
        (used when both sides measure nb_bwts). If False, use two rows
        (used when US=BWE and non-US=nb_bwts).
    """
    if us_treat_row_label is None:
        us_treat_row_label = us_treat_label
    NCOLS = 5
    out = []

    # --- Header ---
    out.append(r"\begin{tabular}{l*{5}{c}}")
    out.append(r"\hline\hline")
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{\textbf{US}}"
        r"&\multicolumn{2}{c}{\textbf{All Partners}}"
        r"&\multicolumn{2}{c}{\textbf{Neighbors}}"
        r"\\\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}"
        r"&\multicolumn{1}{c}{(3)}&\multicolumn{1}{c}{(4)}"
        r"&\multicolumn{1}{c}{(5)}\\"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{PPML}&\multicolumn{1}{c}{OLS}"
        r"&\multicolumn{1}{c}{PPML}&\multicolumn{1}{c}{OLS}"
        r"&\multicolumn{1}{c}{PPML}\\"
    )
    out.append(r"\hline")

    # --- Panels ---
    for idx, p in enumerate(panels):
        stata_lines = p["stata_frag"].read_text(encoding="utf-8").splitlines()

        letter = chr(65 + idx)
        out.append(
            rf"\multicolumn{{{NCOLS + 1}}}{{l}}{{\textit{{Panel {letter}: {p['label']}}}}}"
            r"\\[0.5em]"
        )

        # Treatment coefficient rows
        us_c, us_s = extract_stata_cells(stata_lines, us_treat_label)
        if us_c is None:
            print(f"  WARNING: Could not extract '{us_treat_label}' "
                  f"from {p['stata_frag']}")

        po = coef_cell_dict(p["res_part_ols"], "nb_bwts")
        pp = coef_cell_dict(p["res_part_ppml"], "nb_bwts")
        no = coef_cell_dict(p["res_neigh_ols"], "nb_bwts")
        np_ = coef_cell_dict(p["res_neigh_ppml"], "nb_bwts")

        if single_treat_row:
            # All 5 columns on one row (US and non-US both use nb_bwts)
            us_coef = pad(us_c[0]) if us_c else empty_cell()
            us_se = pad(us_s[0]) if us_s else empty_cell()
            cells_c = [us_coef, pad(po[0]), pad(pp[0]),
                       pad(no[0]), pad(np_[0])]
            cells_s = [us_se, pad(po[1]), pad(pp[1]),
                       pad(no[1]), pad(np_[1])]
            out.append(us_treat_row_label + r"&" + "&".join(cells_c) + r"\\")
            out.append(r"            &" + "&".join(cells_s) + r"\\")
        else:
            # Two rows: US treatment (row 1), non-US treatment (row 2)
            if us_c is not None:
                cells_c = [pad(c) for c in us_c] + [empty_cell()] * 4
                cells_s = [pad(c) for c in us_s] + [empty_cell()] * 4
                out.append(us_treat_row_label + r"&"
                           + "&".join(cells_c) + r"\\")
                out.append(r"            &" + "&".join(cells_s) + r"\\")
                out.append("[0.5em]")

            cells_c = [empty_cell()] + [pad(po[0]), pad(pp[0]),
                                         pad(no[0]), pad(np_[0])]
            cells_s = [empty_cell()] + [pad(po[1]), pad(pp[1]),
                                         pad(no[1]), pad(np_[1])]
            out.append(r"BWTS Vessels from the US&"
                       + "&".join(cells_c) + r"\\")
            out.append(r"            &" + "&".join(cells_s) + r"\\")

        # Wild cluster bootstrap p-value for Neighbors OLS (col 4)
        boot_p = (p.get("res_neigh_ols") or {}).get("_boot_pval_nb_bwts", None)
        if boot_p is not None:
            boot_str = f"[{boot_p:.3f}]"
            boot_cells = [empty_cell()] * 3 + [pad(boot_str), empty_cell()]
            out.append(r"            &" + "&".join(boot_cells) + r"\\")

        # Observations
        us_obs_raw = extract_stata_stat(stata_lines, "Observations") or [""]
        us_obs = []
        for c in us_obs_raw:
            try:
                us_obs.append(f"{int(float(c)):,}")
            except (ValueError, TypeError):
                us_obs.append(c)

        def _nobs(r):
            return f"{int(r['_nobs']):,}" if r is not None else ""

        obs_cells = ([pad(c) for c in us_obs]
                     + [pad(_nobs(p["res_part_ols"])),
                        pad(_nobs(p["res_part_ppml"])),
                        pad(_nobs(p["res_neigh_ols"])),
                        pad(_nobs(p["res_neigh_ppml"]))])
        out.append("[0.5em]")
        out.append(r"Observations&" + "&".join(obs_cells) + r"\\")

        if idx < len(panels) - 1:
            out.append("[1em]")

    # --- Fixed effects block ---
    out.append(r"\hline")

    mark = pad(r"\cmark{}")
    blank = pad("")
    pa_only = pad("Panel A")

    # Port FE: US only
    out.append(r"Port FE     &" + "&".join([mark] + [blank] * 4) + r"\\")

    # Year FE: all columns
    out.append(r"Year FE     &" + "&".join([mark] * NCOLS) + r"\\")

    # Country FE: Partners + Neighbors only (cols 2-5)
    out.append(r"Country FE  &" + "&".join([blank] + [mark] * 4) + r"\\")

    # Species FE: Panel A only
    out.append(r"Species FE  &" + "&".join([pa_only] * NCOLS) + r"\\")

    out.append(r"\hline\hline")
    out.append(r"\end{tabular}")

    # Notes
    out.append(r"% Notes: Each panel reports coefficients from separate regressions.")
    out.append(f"% Col 1: US ports, PPML (ppmlhdfe). Treatment: "
               f"{us_treat_label}. Same source as D1.")
    out.append(r"% Col 1 controls (not shown): vessel arrivals, "
               r"survey effort, bathymetry, SST.")
    out.append(r"% Cols 2,4: OLS with absorbed FE, Conley spatial HAC SE "
               f"({CONLEY_CUTOFF_KM}" r" km Bartlett kernel).")
    out.append(r"% Cols 3,5: PPML (pyfixest fepois), clustered at port level.")
    out.append(r"% Cols 2--5 controls (not shown): bathymetry, SST.")
    out.append(r"% Panel A: port-year-species level. Panels B, C: port-year level.")
    out.append(r"% US port FE absorbed in all panels.")
    out.append(r"% Col 4: wild cluster bootstrap p-values (9999 Rademacher reps, "
               r"clustered at country level) in square brackets.")
    out.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

    final = "\n".join(out) + "\n"
    output_path.write_text(final, encoding="utf-8")
    print(f"\nPanel table written to {output_path}")


# ==============================================================================
# Load prepared non-US data
# ==============================================================================

print("Loading prepared dataset...")
df_noUS = pd.read_csv(PROCESSED / "D2_noUS_data.csv")
for col in ["mean_sst", "mean_bathymetry", "occurence", "nb_bwts", "imo",
            "first_detect", "new_arrivals", "richness", "shannon",
            "latitude_port", "longitude_port", "survey", "log_survey",
            "n_arrivals_us", "share_bwts"]:
    if col in df_noUS.columns:
        df_noUS[col] = pd.to_numeric(df_noUS[col], errors="coerce")

print(f"  Loaded {len(df_noUS):,} rows, {df_noUS['unlocode'].nunique()} ports, "
      f"{df_noUS['year'].nunique()} years, {df_noUS['species'].nunique()} species")

# Defensive check: coordinates required for Conley SE
for _coord in ["latitude_port", "longitude_port"]:
    if _coord not in df_noUS.columns:
        raise RuntimeError(
            f"Column '{_coord}' missing from D2_noUS_data.csv. "
            "Re-run 0_prepa_data.py first to include port coordinates."
        )
n_missing_coords = df_noUS[["latitude_port", "longitude_port"]].isna().any(axis=1).sum()
if n_missing_coords > 0:
    print(f"  WARNING: {n_missing_coords:,} rows with missing coordinates")

# Neighbor ISO3 set
neighbor_iso3 = {"ABW", "ATG", "BHS", "BLZ", "BRB", "CRI", "CUB", "CYM",
                 "DMA", "DOM", "GRD", "HND", "HTI", "JAM", "KNA", "LCA",
                 "MAF", "MSR", "MEX", "NIC", "PAN", "PRI", "TCA", "TTO",
                 "VEN", "VGB", "VIR",
                 "COL", "GLP", "MTQ", "SXM", "GUF", "CUW", "BES", "AIA",
                 "BLM", "VCT"}


# ==============================================================================
# PART I: Occurrence regressions (port-year-species level)
# ==============================================================================

print("\n" + "=" * 72)
print("PART I: Occurrence regressions")
print("=" * 72)

xvars_occ = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_occ = "iso3 + year + species"

# Partners OLS (Conley SE)
res_part_ols_occ = run_ols_conley(
    df_noUS, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Partners Occ OLS (Conley)")

# Partners PPML
res_part_ppml_occ = run_ppml(
    df_noUS, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Partners Occ PPML")

# Neighbors OLS (Conley SE) + wild bootstrap p-value for nb_bwts
df_neigh = df_noUS[df_noUS["iso3"].isin(neighbor_iso3)].copy()
res_neigh_ols_occ = run_ols_conley(
    df_neigh, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Neighbors Occ OLS (Conley)")
boot_p_occ = wild_bootstrap_pval(
    df_neigh, "occurence", xvars_occ, "iso3", "nb_bwts", fe_occ)
if "nb_bwts" in res_neigh_ols_occ:
    res_neigh_ols_occ["_boot_pval_nb_bwts"] = boot_p_occ

# Neighbors PPML
res_neigh_ppml_occ = run_ppml(
    df_neigh, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Neighbors Occ PPML")


# ==============================================================================
# PART II: Shannon diversity regression (port-year level)
# ==============================================================================

print("\n" + "=" * 72)
print("PART II: Shannon diversity regression (port-year level)")
print("=" * 72)

# Collapse to port-year
div_all = df_noUS.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    shannon=("shannon", "first"),
    nb_bwts=("nb_bwts", "mean"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

xvars_shan = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_shan = "iso3 + year"

# Shannon H' is non-negative with a mass at zero (~15-21% of port-years).
# PPML is the preferred estimator (Santos Silva & Tenreyro 2006).
# OLS columns (Conley SE + bootstrap) kept for inference robustness.

# Partners OLS (Conley SE)
res_part_ols_shan = run_ols_conley(
    div_all, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Partners Shannon OLS (Conley)")

# Partners PPML
res_part_ppml_shan = run_ppml(
    div_all, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Partners Shannon PPML")

# Neighbors
div_neigh = div_all[div_all["iso3"].isin(neighbor_iso3)].copy()

res_neigh_ols_shan = run_ols_conley(
    div_neigh, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Neighbors Shannon OLS (Conley)")
boot_p_shan = wild_bootstrap_pval(
    div_neigh, "shannon", xvars_shan, "iso3", "nb_bwts", fe_shan)
if "nb_bwts" in res_neigh_ols_shan:
    res_neigh_ols_shan["_boot_pval_nb_bwts"] = boot_p_shan

res_neigh_ppml_shan = run_ppml(
    div_neigh, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Neighbors Shannon PPML")


# ==============================================================================
# PART III: New Arrivals regressions (port-year level)
# ==============================================================================

print("\n" + "=" * 72)
print("PART III: New Arrivals regressions (port-year level)")
print("=" * 72)

# Collapse to port-year
det_all = df_noUS.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    new_arrivals=("new_arrivals", "first"),
    nb_bwts=("nb_bwts", "mean"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

xvars_det = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_det = "iso3 + year"

# Partners OLS (Conley SE)
res_part_ols_det = run_ols_conley(
    det_all, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Partners New Arrivals OLS (Conley)")

# Partners PPML
res_part_ppml_det = run_ppml(
    det_all, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Partners New Arrivals PPML")

# Neighbors
det_neigh = det_all[det_all["iso3"].isin(neighbor_iso3)].copy()

res_neigh_ols_det = run_ols_conley(
    det_neigh, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Neighbors New Arrivals OLS (Conley)")
boot_p_det = wild_bootstrap_pval(
    det_neigh, "new_arrivals", xvars_det, "iso3", "nb_bwts", fe_det)
if "nb_bwts" in res_neigh_ols_det:
    res_neigh_ols_det["_boot_pval_nb_bwts"] = boot_p_det

res_neigh_ppml_det = run_ppml(
    det_neigh, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Neighbors New Arrivals PPML")


# ==============================================================================
# PART IV: Build single panel table (5 columns, 3 panels)
# ==============================================================================

print("\n" + "=" * 72)
print("PART IV: Building panel table (5 columns)")
print("=" * 72)

panels = [
    {
        "label": "Occurrence",
        "stata_frag": TAB / "3_tab_D2.tex",
        "res_part_ols": res_part_ols_occ,
        "res_part_ppml": res_part_ppml_occ,
        "res_neigh_ols": res_neigh_ols_occ,
        "res_neigh_ppml": res_neigh_ppml_occ,
    },
    {
        "label": "Shannon Diversity (H$'$)",
        "stata_frag": TAB / "3_tab_D2_shannon.tex",
        "res_part_ols": res_part_ols_shan,
        "res_part_ppml": res_part_ppml_shan,
        "res_neigh_ols": res_neigh_ols_shan,
        "res_neigh_ppml": res_neigh_ppml_shan,
    },
    {
        "label": "New Arrivals",
        "stata_frag": TAB / "3_tab_D2_detect.tex",
        "res_part_ols": res_part_ols_det,
        "res_part_ppml": res_part_ppml_det,
        "res_neigh_ols": res_neigh_ols_det,
        "res_neigh_ppml": res_neigh_ppml_det,
    },
]

build_panel_table(panels, TAB / "3_tab_all_D2.tex")



# ==============================================================================
# PART V: Robustness — Partners & Neighbors with GBIF survey effort control
#
# Separate tables because survey coverage may dramatically reduce the sample.
# Output: robustness table with 4 columns:
#   Partners OLS, Partners PPML, Neighbors OLS, Neighbors PPML
# ==============================================================================

print("\n" + "=" * 72)
print("PART V: Robustness — Partners & Neighbors with survey effort control")
print("=" * 72)

# Filter to rows with positive survey effort
df_noUS_sv = df_noUS[df_noUS["log_survey"].notna() & (df_noUS["survey"] > 0)].copy()
print(f"  Survey subsample: {len(df_noUS_sv):,} rows "
      f"(from {len(df_noUS):,} total), "
      f"{df_noUS_sv['unlocode'].nunique()} ports")

df_neigh_sv = df_noUS_sv[df_noUS_sv["iso3"].isin(neighbor_iso3)].copy()
print(f"  Neighbors survey subsample: {len(df_neigh_sv):,} rows, "
      f"{df_neigh_sv['unlocode'].nunique()} ports")


# --- V.1  Occurrence (port-year-species level) with survey ---

print("\n--- V.1 Occurrence with survey ---")
# OLS uses log_survey; PPML uses survey in levels (convention: controls in levels for PPML)
xvars_sv_ols = ["nb_bwts", "log_survey", "mean_bathymetry", "mean_sst"]
xvars_sv_ppml = ["nb_bwts", "survey", "mean_bathymetry", "mean_sst"]

res_sv_part_ols_occ = run_ols_conley(
    df_noUS_sv, "occurence", xvars_sv_ols, fe_occ, "unlocode",
    label="Partners Occ OLS (survey)")

res_sv_part_ppml_occ = run_ppml(
    df_noUS_sv, "occurence", xvars_sv_ppml, fe_occ, "unlocode",
    label="Partners Occ PPML (survey)")

res_sv_neigh_ols_occ = run_ols_conley(
    df_neigh_sv, "occurence", xvars_sv_ols, fe_occ, "unlocode",
    label="Neighbors Occ OLS (survey)")

res_sv_neigh_ppml_occ = run_ppml(
    df_neigh_sv, "occurence", xvars_sv_ppml, fe_occ, "unlocode",
    label="Neighbors Occ PPML (survey)")


# --- V.2  Shannon (port-year level) with survey ---

print("\n--- V.2 Shannon with survey ---")
div_all_sv = df_noUS_sv.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    shannon=("shannon", "first"),
    nb_bwts=("nb_bwts", "mean"),
    survey=("survey", "first"),
    log_survey=("log_survey", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

div_neigh_sv = div_all_sv[div_all_sv["iso3"].isin(neighbor_iso3)].copy()

xvars_sv_shan_ols = ["nb_bwts", "log_survey", "mean_bathymetry", "mean_sst"]
xvars_sv_shan_ppml = ["nb_bwts", "survey", "mean_bathymetry", "mean_sst"]

res_sv_part_ols_shan = run_ols_conley(
    div_all_sv, "shannon", xvars_sv_shan_ols, fe_shan, "unlocode",
    label="Partners Shannon OLS (survey)")

res_sv_part_ppml_shan = run_ppml(
    div_all_sv, "shannon", xvars_sv_shan_ppml, fe_shan, "unlocode",
    label="Partners Shannon PPML (survey)")

res_sv_neigh_ols_shan = run_ols_conley(
    div_neigh_sv, "shannon", xvars_sv_shan_ols, fe_shan, "unlocode",
    label="Neighbors Shannon OLS (survey)")

res_sv_neigh_ppml_shan = run_ppml(
    div_neigh_sv, "shannon", xvars_sv_shan_ppml, fe_shan, "unlocode",
    label="Neighbors Shannon PPML (survey)")


# --- V.3  New Arrivals (port-year level) with survey ---

print("\n--- V.3 New Arrivals with survey ---")
det_all_sv = df_noUS_sv.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    new_arrivals=("new_arrivals", "first"),
    nb_bwts=("nb_bwts", "mean"),
    survey=("survey", "first"),
    log_survey=("log_survey", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

det_neigh_sv = det_all_sv[det_all_sv["iso3"].isin(neighbor_iso3)].copy()

res_sv_part_ols_det = run_ols_conley(
    det_all_sv, "new_arrivals", xvars_sv_ols, fe_det, "unlocode",
    label="Partners New Arrivals OLS (survey)")

res_sv_part_ppml_det = run_ppml(
    det_all_sv, "new_arrivals", xvars_sv_ppml, fe_det, "unlocode",
    label="Partners New Arrivals PPML (survey)")

res_sv_neigh_ols_det = run_ols_conley(
    det_neigh_sv, "new_arrivals", xvars_sv_ols, fe_det, "unlocode",
    label="Neighbors New Arrivals OLS (survey)")

res_sv_neigh_ppml_det = run_ppml(
    det_neigh_sv, "new_arrivals", xvars_sv_ppml, fe_det, "unlocode",
    label="Neighbors New Arrivals PPML (survey)")


# --- V.4  Build robustness panel table (4 columns) ---

def build_survey_robustness_table(panels_sv, output_path,
                                   partner_label="All Partners"):
    """Build a 4-column robustness panel table.

    Columns: Partners OLS, Partners PPML, Neighbors OLS, Neighbors PPML.
    """
    NCOLS = 4
    out = []

    # Header
    out.append(r"\begin{tabular}{l*{4}{c}}")
    out.append(r"\hline\hline")
    out.append(
        r"            "
        r"&\multicolumn{2}{c}{\textbf{" + partner_label + r"}}"
        r"&\multicolumn{2}{c}{\textbf{Neighbors}}"
        r"\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}"
        r"&\multicolumn{1}{c}{(3)}&\multicolumn{1}{c}{(4)}\\"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{OLS}&\multicolumn{1}{c}{PPML}"
        r"&\multicolumn{1}{c}{OLS}&\multicolumn{1}{c}{PPML}\\"
    )
    out.append(r"\hline")

    # Panels
    for idx, p in enumerate(panels_sv):
        letter = chr(65 + idx)
        out.append(
            rf"\multicolumn{{{NCOLS + 1}}}{{l}}{{\textit{{Panel {letter}: {p['label']}}}}}"
            r"\\[0.5em]"
        )

        # BWTS Vessels from the US
        po = coef_cell_dict(p["res_part_ols"], "nb_bwts")
        pp = coef_cell_dict(p["res_part_ppml"], "nb_bwts")
        no = coef_cell_dict(p["res_neigh_ols"], "nb_bwts")
        np_ = coef_cell_dict(p["res_neigh_ppml"], "nb_bwts")

        cells_c = [pad(po[0]), pad(pp[0]), pad(no[0]), pad(np_[0])]
        cells_s = [pad(po[1]), pad(pp[1]), pad(no[1]), pad(np_[1])]
        out.append(r"BWTS Vessels from the US&" + "&".join(cells_c) + r"\\")
        out.append(r"            &" + "&".join(cells_s) + r"\\")

        # Observations
        def _nobs(r):
            return f"{int(r['_nobs']):,}" if r is not None else ""

        obs_cells = [pad(_nobs(p["res_part_ols"])),
                     pad(_nobs(p["res_part_ppml"])),
                     pad(_nobs(p["res_neigh_ols"])),
                     pad(_nobs(p["res_neigh_ppml"]))]
        out.append("[0.5em]")
        out.append(r"Observations&" + "&".join(obs_cells) + r"\\")

        if idx < len(panels_sv) - 1:
            out.append("[1em]")

    # FE block
    out.append(r"\hline")
    mark = pad(r"\cmark{}")
    blank = pad("")
    pa_only = pad("Panel A")

    out.append(r"Year FE     &" + "&".join([mark] * NCOLS) + r"\\")
    out.append(r"Country FE  &" + "&".join([mark] * NCOLS) + r"\\")
    out.append(r"Species FE  &" + "&".join([pa_only] * NCOLS) + r"\\")

    out.append(r"\hline\hline")
    out.append(r"\end{tabular}")

    # Notes
    out.append(r"% Robustness: Partners and Neighbors regressions with GBIF survey effort control.")
    out.append(r"% Sample restricted to port-years with positive survey observations.")
    out.append(r"% Controls (not shown): nb\_bwts, survey effort (levels for PPML, log for OLS), bathymetry, SST.")
    out.append(f"% Cols 1,3: OLS with absorbed FE, Conley spatial HAC SE ({CONLEY_CUTOFF_KM} km Bartlett kernel).")
    out.append(r"% Cols 2,4: PPML (pyfixest fepois), clustered at port level.")
    out.append(r"% Panel A: port-year-species level. Panels B, C: port-year level.")
    out.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

    final = "\n".join(out) + "\n"
    output_path.write_text(final, encoding="utf-8")
    print(f"\nSurvey robustness table written to {output_path}")


# Build the survey robustness table
build_survey_robustness_table(
    [{
        "label": "Occurrence",
        "res_part_ols": res_sv_part_ols_occ,
        "res_part_ppml": res_sv_part_ppml_occ,
        "res_neigh_ols": res_sv_neigh_ols_occ,
        "res_neigh_ppml": res_sv_neigh_ppml_occ,
    },
    {
        "label": "Shannon Diversity (H$'$)",
        "res_part_ols": res_sv_part_ols_shan,
        "res_part_ppml": res_sv_part_ppml_shan,
        "res_neigh_ols": res_sv_neigh_ols_shan,
        "res_neigh_ppml": res_sv_neigh_ppml_shan,
    },
    {
        "label": "New Arrivals",
        "res_part_ols": res_sv_part_ols_det,
        "res_part_ppml": res_sv_part_ppml_det,
        "res_neigh_ols": res_sv_neigh_ols_det,
        "res_neigh_ppml": res_sv_neigh_ppml_det,
    }],
    APPENDIX / "3_tab_D2_survey_noUS.tex"
)

print("\nDone. Main panel table + survey robustness tables produced.")


# ==============================================================================
# PART VI: Robustness — BWTS share + port FE
#
# The reviewer notes that nb_bwts (absolute count) conflates port size with
# treatment intensity.  Expressing exposure as share_bwts = nb_bwts /
# n_arrivals_us (share of US-linked arrivals equipped with BWTS) allows
# port FE, since the share varies within port over time.
#
# 4 columns: Partners OLS, Partners PPML, Neighbors OLS, Neighbors PPML.
# FE: unlocode (port) + year (+ species for occurrence).
# Output: Tab/3_tab_D2_share.tex
# ==============================================================================

print("\n" + "=" * 72)
print("PART VI: Robustness — BWTS share with port FE")
print("=" * 72)

# Drop port-years with zero US arrivals (share undefined)
df_noUS_share = df_noUS[df_noUS["n_arrivals_us"] > 0].copy()
print(f"  Share subsample (n_arrivals_us > 0): {len(df_noUS_share):,} rows "
      f"({df_noUS_share['unlocode'].nunique()} ports)")
print(f"  share_bwts: mean={df_noUS_share['share_bwts'].mean():.4f}, "
      f"sd={df_noUS_share['share_bwts'].std():.4f}")

df_neigh_share = df_noUS_share[df_noUS_share["iso3"].isin(neighbor_iso3)].copy()

# --- VI.1 Occurrence (port-year-species) ---

print("\n--- VI.1 Occurrence with share_bwts + port FE ---")
xvars_share_occ = ["share_bwts", "mean_bathymetry", "mean_sst"]
fe_share_occ = "unlocode + year + species"

res_sh_part_ols_occ = run_ols_conley(
    df_noUS_share, "occurence", xvars_share_occ, fe_share_occ, "unlocode",
    label="Partners Occ OLS (share, port FE)")

res_sh_part_ppml_occ = run_ppml(
    df_noUS_share, "occurence", xvars_share_occ, fe_share_occ, "unlocode",
    label="Partners Occ PPML (share, port FE)")

res_sh_neigh_ols_occ = run_ols_conley(
    df_neigh_share, "occurence", xvars_share_occ, fe_share_occ, "unlocode",
    label="Neighbors Occ OLS (share, port FE)")

res_sh_neigh_ppml_occ = run_ppml(
    df_neigh_share, "occurence", xvars_share_occ, fe_share_occ, "unlocode",
    label="Neighbors Occ PPML (share, port FE)")

# --- VI.2 Shannon (port-year) ---

print("\n--- VI.2 Shannon with share_bwts + port FE ---")
div_share = df_noUS_share.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    shannon=("shannon", "first"),
    share_bwts=("share_bwts", "mean"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)
div_neigh_share = div_share[div_share["iso3"].isin(neighbor_iso3)].copy()

xvars_share_shan = ["share_bwts", "mean_bathymetry", "mean_sst"]
fe_share_shan = "unlocode + year"

res_sh_part_ols_shan = run_ols_conley(
    div_share, "shannon", xvars_share_shan, fe_share_shan, "unlocode",
    label="Partners Shannon OLS (share, port FE)")

res_sh_part_ppml_shan = run_ppml(
    div_share, "shannon", xvars_share_shan, fe_share_shan, "unlocode",
    label="Partners Shannon PPML (share, port FE)")

res_sh_neigh_ols_shan = run_ols_conley(
    div_neigh_share, "shannon", xvars_share_shan, fe_share_shan, "unlocode",
    label="Neighbors Shannon OLS (share, port FE)")

res_sh_neigh_ppml_shan = run_ppml(
    div_neigh_share, "shannon", xvars_share_shan, fe_share_shan, "unlocode",
    label="Neighbors Shannon PPML (share, port FE)")

# --- VI.3 New Arrivals (port-year) ---

print("\n--- VI.3 New Arrivals with share_bwts + port FE ---")
det_share = df_noUS_share.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    new_arrivals=("new_arrivals", "first"),
    share_bwts=("share_bwts", "mean"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)
det_neigh_share = det_share[det_share["iso3"].isin(neighbor_iso3)].copy()

xvars_share_det = ["share_bwts", "mean_bathymetry", "mean_sst"]
fe_share_det = "unlocode + year"

res_sh_part_ols_det = run_ols_conley(
    det_share, "new_arrivals", xvars_share_det, fe_share_det, "unlocode",
    label="Partners New Arrivals OLS (share, port FE)")

res_sh_part_ppml_det = run_ppml(
    det_share, "new_arrivals", xvars_share_det, fe_share_det, "unlocode",
    label="Partners New Arrivals PPML (share, port FE)")

res_sh_neigh_ols_det = run_ols_conley(
    det_neigh_share, "new_arrivals", xvars_share_det, fe_share_det, "unlocode",
    label="Neighbors New Arrivals OLS (share, port FE)")

res_sh_neigh_ppml_det = run_ppml(
    det_neigh_share, "new_arrivals", xvars_share_det, fe_share_det, "unlocode",
    label="Neighbors New Arrivals PPML (share, port FE)")


# --- VI.4 Build share robustness table (4 columns) ---

def build_share_robustness_table(panels_sh, output_path):
    """4-column robustness table: share_bwts with port FE."""
    NCOLS = 4
    out = []

    out.append(r"\begin{tabular}{l*{4}{c}}")
    out.append(r"\hline\hline")
    out.append(
        r"            "
        r"&\multicolumn{2}{c}{\textbf{All Partners}}"
        r"&\multicolumn{2}{c}{\textbf{Neighbors}}"
        r"\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}"
        r"&\multicolumn{1}{c}{(3)}&\multicolumn{1}{c}{(4)}\\"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{OLS}&\multicolumn{1}{c}{PPML}"
        r"&\multicolumn{1}{c}{OLS}&\multicolumn{1}{c}{PPML}\\"
    )
    out.append(r"\hline")

    for idx, p in enumerate(panels_sh):
        letter = chr(65 + idx)
        out.append(
            rf"\multicolumn{{{NCOLS + 1}}}{{l}}{{\textit{{Panel {letter}: {p['label']}}}}}"
            r"\\[0.5em]"
        )

        po = coef_cell_dict(p["res_part_ols"], "share_bwts")
        pp = coef_cell_dict(p["res_part_ppml"], "share_bwts")
        no = coef_cell_dict(p["res_neigh_ols"], "share_bwts")
        np_ = coef_cell_dict(p["res_neigh_ppml"], "share_bwts")

        cells_c = [pad(po[0]), pad(pp[0]), pad(no[0]), pad(np_[0])]
        cells_s = [pad(po[1]), pad(pp[1]), pad(no[1]), pad(np_[1])]
        out.append(r"BWTS share (US arrivals)&" + "&".join(cells_c) + r"\\")
        out.append(r"            &" + "&".join(cells_s) + r"\\")

        def _nobs(r):
            return f"{int(r['_nobs']):,}" if r is not None else ""

        obs_cells = [pad(_nobs(p["res_part_ols"])),
                     pad(_nobs(p["res_part_ppml"])),
                     pad(_nobs(p["res_neigh_ols"])),
                     pad(_nobs(p["res_neigh_ppml"]))]
        out.append("[0.5em]")
        out.append(r"Observations&" + "&".join(obs_cells) + r"\\")

        if idx < len(panels_sh) - 1:
            out.append("[1em]")

    out.append(r"\hline")
    mark = pad(r"\cmark{}")
    pa_only = pad("Panel A")

    out.append(r"Port FE     &" + "&".join([mark] * NCOLS) + r"\\")
    out.append(r"Year FE     &" + "&".join([mark] * NCOLS) + r"\\")
    out.append(r"Species FE  &" + "&".join([pa_only] * NCOLS) + r"\\")

    out.append(r"\hline\hline")
    out.append(r"\end{tabular}")

    out.append(r"% Robustness: BWTS share (nb_bwts / total US arrivals) with port FE.")
    out.append(r"% Treatment = share of US-origin arrivals equipped with BWTS.")
    out.append(r"% Port FE absorb time-invariant port heterogeneity (hub scale, baseline IAS).")
    out.append(r"% Sample restricted to port-years receiving at least one US vessel.")
    out.append(r"% Controls (not shown): bathymetry, SST.")
    out.append(f"% Cols 1,3: OLS with absorbed FE, Conley spatial HAC SE "
               f"({CONLEY_CUTOFF_KM} km Bartlett kernel).")
    out.append(r"% Cols 2,4: PPML (pyfixest fepois), clustered at port level.")
    out.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

    final = "\n".join(out) + "\n"
    output_path.write_text(final, encoding="utf-8")
    print(f"\nShare robustness table written to {output_path}")


build_share_robustness_table(
    [{
        "label": "Occurrence",
        "res_part_ols": res_sh_part_ols_occ,
        "res_part_ppml": res_sh_part_ppml_occ,
        "res_neigh_ols": res_sh_neigh_ols_occ,
        "res_neigh_ppml": res_sh_neigh_ppml_occ,
    },
    {
        "label": "Shannon Diversity (H$'$)",
        "res_part_ols": res_sh_part_ols_shan,
        "res_part_ppml": res_sh_part_ppml_shan,
        "res_neigh_ols": res_sh_neigh_ols_shan,
        "res_neigh_ppml": res_sh_neigh_ppml_shan,
    },
    {
        "label": "New Arrivals",
        "res_part_ols": res_sh_part_ols_det,
        "res_part_ppml": res_sh_part_ppml_det,
        "res_neigh_ols": res_sh_neigh_ols_det,
        "res_neigh_ppml": res_sh_neigh_ppml_det,
    }],
    TAB / "3_tab_D2_share.tex"
)

print("\nAll done. Main + survey + share tables produced.")
