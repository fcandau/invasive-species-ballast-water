"""
3_estim_D2.py

D2 Policy — US, Partners & Neighbors regressions + robustness + Bartik, 2015-2019.
PPML throughout (Santos Silva & Tenreyro 2006; count data with extreme overdispersion).

Main outputs:
  Output/Tables/3_tab_all_D2.tex           — Panel A (Occurrence), 3-col PPML
  Output/Tables/3_tab_bartik_D2.tex        — Bartik shift-share + Port FE, 3-col PPML
  Output/Appendix/3_tab_D2_panels_BC.tex   — Panels B+C (Shannon, New Arrivals)

Robustness outputs:
  Output/Appendix/5b_tab_loo_D2.tex        — LOO: PPML only
  Output/Appendix/5c_fig_yearly_D2.png     — Year-by-year profile: PPML
"""

import pandas as pd
import numpy as np
import pyfixest as pf
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", message=".*singleton.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")

ROOT      = Path(r"c:\Users\fcanda01\Desktop\Recherche\Invasive")
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT    = ROOT / "Output"
TAB       = OUTPUT / "Tables"
APPENDIX  = OUTPUT / "Appendix"
TAB.mkdir(parents=True, exist_ok=True)
APPENDIX.mkdir(parents=True, exist_ok=True)

BOOT_REPS_PAIRS = 999
SEED = 42


# ==============================================================================
# PPML with cluster SE
# ==============================================================================

def run_ppml(data, dep_var, xvars, fe_str, port_col, label="", cluster_col=None):
    """PPML (Poisson pseudo-ML) with absorbed FE.

    cluster_col : column to cluster on (default: port_col).
                  Pass 'iso3' for Neighbors to align with the country-level
                  pairs bootstrap.
    """
    vcov_col   = cluster_col if cluster_col is not None else port_col
    formula    = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols    = [c.strip() for c in fe_str.split("+")]
    needed     = [dep_var] + xvars + [port_col, vcov_col] + fe_cols
    data_clean = data.dropna(
        subset=[c for c in needed if c in data.columns]
    ).reset_index(drop=True)

    try:
        fit = pf.fepois(formula, data=data_clean, vcov={"CRV1": vcov_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None

    return _pack_feols(fit, xvars, label)


def _pack_feols(fit, xvars, label):
    """Pack a pyfixest fit into a standardised result dict."""
    coefs     = fit.coef().values
    ses       = fit.se().values
    pvals     = fit.pvalue().values
    coefnames = list(fit._coefnames)

    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
    result["_nobs"]  = fit._N
    result["_label"] = label

    print(f"\n=== {label} === N={fit._N}")
    for v in xvars:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  {v:30s}  {c:10.4f}  ({s:.4f})  {star}")

    return result


# ==============================================================================
# Pairs cluster bootstrap (Neighbors PPML, few country clusters)
# ==============================================================================

def pairs_bootstrap_pval_ppml(data, dep_var, xvars, cluster_var, param, fe_str,
                               reps=BOOT_REPS_PAIRS, seed=SEED):
    """Pairs cluster bootstrap p-value for `param` in PPML.

    Resamples G clusters with replacement, re-estimates fepois each time,
    and computes a two-tailed p-value from the bootstrap t-distribution.
    Valid for nonlinear models (Cameron, Gelbach & Miller 2008).
    """
    formula    = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols    = [c.strip() for c in fe_str.split("+")]
    needed     = [dep_var] + xvars + [cluster_var] + fe_cols
    data_clean = data.dropna(
        subset=[c for c in needed if c in data.columns]
    ).reset_index(drop=True)

    try:
        fit_orig = pf.fepois(formula, data=data_clean,
                             vcov={"CRV1": cluster_var}, fixef_rm="singleton")
    except Exception as e:
        print(f"  Pairs bootstrap PPML: original fit failed: {e}")
        return None

    coefnames = list(fit_orig._coefnames)
    if param not in coefnames:
        print(f"  Pairs bootstrap PPML: '{param}' not in model")
        return None

    idx    = coefnames.index(param)
    b_hat  = fit_orig.coef().values[idx]
    se_hat = fit_orig.se().values[idx]
    t_obs  = b_hat / se_hat

    clusters = data_clean[cluster_var].unique()
    G        = len(clusters)
    rng      = np.random.default_rng(seed)

    t_boot = []
    for _ in range(reps):
        drawn  = rng.choice(clusters, size=G, replace=True)
        frames = [data_clean[data_clean[cluster_var] == c] for c in drawn]
        df_b   = pd.concat(frames, ignore_index=True)
        try:
            fit_b = pf.fepois(formula, data=df_b,
                              vcov={"CRV1": cluster_var},
                              fixef_rm="singleton")
            b_r  = fit_b.coef().values[idx]
            se_r = fit_b.se().values[idx]
            if se_r > 0:
                t_boot.append((b_r - b_hat) / se_r)
        except Exception:
            pass

    if not t_boot:
        print("  Pairs bootstrap PPML: all reps failed")
        return None

    n_success = len(t_boot)
    if n_success < reps * 0.9:
        print(f"  WARNING: only {n_success}/{reps} bootstrap reps succeeded")
    t_boot = np.array(t_boot)
    pval   = float(np.mean(np.abs(t_boot) >= np.abs(t_obs)))
    print(f"  Pairs bootstrap PPML ({n_success}/{reps} reps, {G} clusters): "
          f"p={pval:.4f}")
    return pval


# ==============================================================================
# Table-building helpers
# ==============================================================================

def fmt_coef(val):
    return f"{val:9.4f}"

def fmt_se(val):
    return f"({val:.4f})"

def star_sym(p):
    """LaTeX significance stars; NaN-safe."""
    if pd.isna(p):
        return ""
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

def coef_cell_dict(result, var, stars=True):
    """(coef_str, se_str) from a result dict; empty if missing."""
    if result is None or var not in result:
        return (empty_cell(), empty_cell())
    c   = result[var]["coef"]
    s   = result[var]["se"]
    p   = result[var]["pval"]
    sym = star_sym(p) if stars else ""
    c_str = f"     {fmt_coef(c)}{sym:12s}"
    s_str = f"    {fmt_se(s):21s}"
    return (c_str, s_str)


def fmt_coef_cell(result, var="nb_bwts"):
    """Simple (coef_str, se_str) for inline tables."""
    if result is None or var not in result:
        return ("", "")
    c, s, p = result[var]["coef"], result[var]["se"], result[var]["pval"]
    return (f"{c:.4f}{star_sym(p)}", f"({s:.4f})")


def nobs(result):
    return f"{int(result['_nobs']):,}" if result else ""


def extract_yearly_coefs(result, base_year=2015):
    rows = []
    if "nb_bwts" in result:
        b, s = result["nb_bwts"]["coef"], result["nb_bwts"]["se"]
        rows.append({"year": base_year, "coef": b,
                     "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
    for yr in [2016, 2017, 2018, 2019]:
        key = f"nb_bwts_x_{yr}"
        if key in result:
            b, s = result[key]["coef"], result[key]["se"]
            rows.append({"year": yr, "coef": b,
                         "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def fmt_coef_cell2(result, var):
    if result is None or var not in result:
        return ("", "")
    c, s, p = result[var]["coef"], result[var]["se"], result[var]["pval"]
    return (f"{c:.4f}{star_sym(p)}", f"({s:.4f})")


# ==============================================================================
# Main panel table builder (3 PPML columns)
# ==============================================================================

def build_panel_table(panels, output_path, us_treat_label="bwe",
                      us_treat_row_label="BWE (M MT)", species_fe=True,
                      panel_offset=0, show_panel_header=True,
                      us_controls=None, nonus_controls=None):
    """Build a 3-column PPML panel table.

    Parameters
    ----------
    panels : list of dicts with keys:
        "label"           : str  (panel title)
        "res_us"          : result dict for US PPML (treatment var = us_treat_label)
        "res_part_ppml"   : result dict for Partners PPML (treatment var = nb_bwts)
        "res_neigh_ppml"  : result dict for Neighbors PPML (treatment var = nb_bwts);
                            may carry "_boot_pval_nb_bwts" for pairs bootstrap p-val.
    us_treat_label    : variable name for the US treatment coefficient.
    us_treat_row_label: row label for the US treatment row in the output table.
    species_fe        : if True, show species-FE checkmark row; if False, omit it.
    show_panel_header : if False, suppress the "Panel X: ..." header line.
    us_controls       : list of (var_name, row_label) pairs to show for US col only.
    nonus_controls    : list of (var_name, row_label) pairs shown for all 3 cols.
    """
    if us_controls is None:
        us_controls = []
    if nonus_controls is None:
        nonus_controls = []
    NCOLS = 3
    out   = []

    # Header
    out.append(r"\begin{tabular}{l*{3}{c}}")
    out.append(r"\hline\hline")
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{\textbf{US}}"
        r"&\multicolumn{1}{c}{\textbf{All Partners}}"
        r"&\multicolumn{1}{c}{\textbf{Neighbors}$^\dagger$}"
        r"\\\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-4}"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{(1)}"
        r"&\multicolumn{1}{c}{(2)}"
        r"&\multicolumn{1}{c}{(3)}\\"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{PPML}"
        r"&\multicolumn{1}{c}{PPML}"
        r"&\multicolumn{1}{c}{PPML}\\"
    )
    out.append(r"\hline")

    def _nobs(r):
        return f"{int(r['_nobs']):,}" if r is not None else ""

    for idx, p in enumerate(panels):
        res_us         = p.get("res_us")
        res_part_ppml  = p.get("res_part_ppml")
        res_neigh_ppml = p.get("res_neigh_ppml")

        us_coef, us_se = coef_cell_dict(res_us, us_treat_label)
        us_obs         = _nobs(res_us)

        letter = chr(65 + panel_offset + idx)
        if show_panel_header:
            out.append(
                rf"\multicolumn{{{NCOLS + 1}}}{{l}}{{\textit{{Panel {letter}: {p['label']}}}}}"
                r"\\[0.5em]"
            )

        # Row 1: US treatment; cols 2–3 empty
        out.append(us_treat_row_label + r"&"
                   + "&".join([pad(us_coef), empty_cell(), empty_cell()]) + r"\\")
        out.append(r"            &"
                   + "&".join([pad(us_se),   empty_cell(), empty_cell()]) + r"\\")
        out.append("[0.5em]")

        # Row 2: non-US treatment (nb_bwts); col 1 empty
        # Stars suppressed for Neighbors (col 3): too few clusters (14) for
        # reliable asymptotic inference; use bootstrap p-values instead.
        pp  = coef_cell_dict(res_part_ppml,  "nb_bwts")
        np_ = coef_cell_dict(res_neigh_ppml, "nb_bwts", stars=False)
        out.append(r"BWTS Vessels from the US&"
                   + "&".join([empty_cell(), pad(pp[0]), pad(np_[0])]) + r"\\")
        out.append(r"            &"
                   + "&".join([empty_cell(), pad(pp[1]), pad(np_[1])]) + r"\\")

        # Pairs bootstrap p-value for Neighbors (col 3 only)
        boot_p = (res_neigh_ppml or {}).get("_boot_pval_nb_bwts", None)
        if boot_p is not None:
            boot_str = f"[{boot_p:.3f}]"
            out.append(r"            &"
                       + "&".join([empty_cell(), empty_cell(), pad(boot_str)]) + r"\\")

        # US-only control rows (vessel arrivals, survey)
        for var, label in us_controls:
            cc, sc = coef_cell_dict(res_us, var)
            out.append(label + r"&" + "&".join([pad(cc), empty_cell(), empty_cell()]) + r"\\")
            out.append(r"            &" + "&".join([pad(sc), empty_cell(), empty_cell()]) + r"\\")

        # Controls shown for all three columns (SST, bathymetry)
        for var, label in nonus_controls:
            cc_us, sc_us = coef_cell_dict(res_us, var)
            cc_pt, sc_pt = coef_cell_dict(res_part_ppml, var)
            cc_nb, sc_nb = coef_cell_dict(res_neigh_ppml, var)
            out.append(label + r"&" + "&".join([pad(cc_us), pad(cc_pt), pad(cc_nb)]) + r"\\")
            out.append(r"            &" + "&".join([pad(sc_us), pad(sc_pt), pad(sc_nb)]) + r"\\")

        obs_cells = [pad(us_obs), pad(_nobs(res_part_ppml)), pad(_nobs(res_neigh_ppml))]
        out.append("[0.5em]")
        out.append(r"Observations&" + "&".join(obs_cells) + r"\\")

        if idx < len(panels) - 1:
            out.append("[1em]")

    # FE block
    out.append(r"\hline")
    mark    = pad(r"\cmark{}")
    blank   = pad("")
    sfe_ind = mark if not show_panel_header else pad("Panel A")

    out.append(r"Port FE     &" + "&".join([mark,  blank, blank]) + r"\\")
    out.append(r"Year FE     &" + "&".join([mark,  mark,  mark])  + r"\\")
    out.append(r"Country FE  &" + "&".join([blank, mark,  mark])  + r"\\")
    if species_fe:
        out.append(r"Species FE  &" + "&".join([sfe_ind, sfe_ind, sfe_ind]) + r"\\")

    out.append(r"\hline\hline")
    out.append(r"\multicolumn{4}{l}{\footnotesize $^\dagger$ Asymptotic significance stars suppressed (14 country clusters); bootstrap $p$-values in brackets.}\\")
    out.append(r"\end{tabular}")

    out.append(r"% PPML-only (pyfixest fepois). OLS removed: count data with extreme")
    out.append(r"% overdispersion makes OLS inconsistent (Santos Silva & Tenreyro 2006).")
    out.append(r"% Col 1: US ports; port FE; SE clustered at port level.")
    out.append(r"% Col 2: Partner ports; country+year(+species) FE; SE clustered at port level.")
    out.append(r"% Col 3: Neighbor ports; country+year(+species) FE; SE clustered at country level.")
    out.append(r"%         Asymptotic stars suppressed (14 clusters); pairs cluster bootstrap")
    out.append(r"%         p-values in square brackets (999 reps, percentile-t, cluster-robust SE).")
    out.append(r"% * p<0.10, ** p<0.05, *** p<0.01 (cols 1-2 only).")

    output_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nPanel table written to {output_path}")


# ==============================================================================
# Survey robustness table builder (2 PPML columns: Partners, Neighbors)
# ==============================================================================

def build_survey_robustness_table(panels_sv, output_path):
    """2-column PPML survey robustness table (Partners PPML, Neighbors PPML)."""
    NCOLS = 2
    out   = []

    out.append(r"\begin{tabular}{l*{2}{c}}")
    out.append(r"\hline\hline")
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{\textbf{All Partners}}"
        r"&\multicolumn{1}{c}{\textbf{Neighbors}}"
        r"\\\cmidrule(lr){2-2}\cmidrule(lr){3-3}"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{(1)}"
        r"&\multicolumn{1}{c}{(2)}\\"
    )
    out.append(
        r"            "
        r"&\multicolumn{1}{c}{PPML}"
        r"&\multicolumn{1}{c}{PPML}\\"
    )
    out.append(r"\hline")

    def _nobs(r):
        return f"{int(r['_nobs']):,}" if r is not None else ""

    for idx, p in enumerate(panels_sv):
        letter = chr(65 + idx)
        out.append(
            rf"\multicolumn{{{NCOLS + 1}}}{{l}}{{\textit{{Panel {letter}: {p['label']}}}}}"
            r"\\[0.5em]"
        )

        pp  = coef_cell_dict(p["res_part_ppml"], "nb_bwts")
        np_ = coef_cell_dict(p["res_neigh_ppml"], "nb_bwts")

        out.append(r"BWTS Vessels from the US&"
                   + "&".join([pad(pp[0]), pad(np_[0])]) + r"\\")
        out.append(r"            &"
                   + "&".join([pad(pp[1]), pad(np_[1])]) + r"\\")

        obs_cells = [pad(_nobs(p["res_part_ppml"])), pad(_nobs(p["res_neigh_ppml"]))]
        out.append("[0.5em]")
        out.append(r"Observations&" + "&".join(obs_cells) + r"\\")

        if idx < len(panels_sv) - 1:
            out.append("[1em]")

    out.append(r"\hline")
    mark    = pad(r"\cmark{}")
    pa_only = pad("Panel A")

    out.append(r"Year FE     &" + "&".join([mark, mark]) + r"\\")
    out.append(r"Country FE  &" + "&".join([mark, mark]) + r"\\")
    out.append(r"Species FE  &" + "&".join([pa_only, pa_only]) + r"\\")

    out.append(r"\hline\hline")
    out.append(r"\end{tabular}")

    out.append(r"% Survey robustness: sample restricted to port-years with positive survey effort.")
    out.append(r"% PPML (pyfixest fepois). Controls: nb_bwts, survey effort (levels),")
    out.append(r"% bathymetry, SST. Country + year FE (+ species in Panel A).")
    out.append(r"% Col 1: port-cluster SE. Col 2: country-cluster SE.")
    out.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

    output_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nSurvey robustness table written to {output_path}")


# ==============================================================================
# PART 0: US PPML estimation (pyfixest, replaces 3_a_estim_D2.do)
#
# Stata reference values (ppmlhdfe, for verification):
#   Panel A Occurrence : bwe = -2.9242** (SE 1.1590)  N=4267  R²=0.8464
#   Panel B Shannon    : bwe = -1.4852** (SE 0.7256)  N=163   R²=0.0931
#   Panel C New Arr.   : bwe = -17.8552***(SE 4.7177) N=167   R²=0.6341
# ==============================================================================

print("\n" + "=" * 72)
print("PART 0: US PPML estimation")
print("=" * 72)

df_us = pd.read_csv(PROCESSED / "D2_US_data.csv")
for col in ["bwe", "n_arrivals", "mean_sst", "mean_bathymetry",
            "occurence", "first_detect", "new_arrivals", "richness",
            "shannon", "survey"]:
    if col in df_us.columns:
        df_us[col] = pd.to_numeric(df_us[col], errors="coerce")

xvars_us = ["bwe", "n_arrivals", "survey", "mean_bathymetry", "mean_sst"]

# Panel A: port-year-species level, 3-way FE
res_us_occ = run_ppml(df_us, "occurence", xvars_us,
                      "arrival_port_official + year + species",
                      "arrival_port_official", label="US Occ PPML")

# Panel B: collapse to port-year, 2-way FE
df_us_py = df_us.groupby(["arrival_port_official", "year"],
                          as_index=False).agg(
    shannon=("shannon", "first"),
    bwe=("bwe", "first"),
    n_arrivals=("n_arrivals", "first"),
    survey=("survey", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
)
res_us_shan = run_ppml(df_us_py, "shannon", xvars_us,
                       "arrival_port_official + year",
                       "arrival_port_official", label="US Shannon PPML")

# Panel C: collapse to port-year, 2-way FE
df_us_py_det = df_us.groupby(["arrival_port_official", "year"],
                               as_index=False).agg(
    new_arrivals=("new_arrivals", "first"),
    bwe=("bwe", "first"),
    n_arrivals=("n_arrivals", "first"),
    survey=("survey", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
)
res_us_det = run_ppml(df_us_py_det, "new_arrivals", xvars_us,
                      "arrival_port_official + year",
                      "arrival_port_official", label="US New Arrivals PPML")

# Verification against Stata reference (ppmlhdfe)
print("\n--- Verification vs Stata (ppmlhdfe) ---")
stata_ref = {
    "US Occ PPML":          ("bwe", -2.9242, 1.1590, 4267),
    "US Shannon PPML":      ("bwe", -1.4852, 0.7256,  163),
    "US New Arrivals PPML": ("bwe", -17.8552, 4.7177, 167),
}
for label, (var, b_ref, se_ref, n_ref) in stata_ref.items():
    res = {"US Occ PPML": res_us_occ,
           "US Shannon PPML": res_us_shan,
           "US New Arrivals PPML": res_us_det}[label]
    if res is None or var not in res:
        print(f"  {label}: FAILED (model did not converge)")
        continue
    b_py  = res[var]["coef"]
    se_py = res[var]["se"]
    n_py  = res["_nobs"]
    print(f"  {label}:")
    print(f"    coef : Python={b_py:9.4f}  Stata={b_ref:9.4f}  diff={b_py-b_ref:+.4f}")
    print(f"    SE   : Python={se_py:9.4f}  Stata={se_ref:9.4f}  diff={se_py-se_ref:+.4f}")
    print(f"    N    : Python={n_py}  Stata={n_ref}")


# ==============================================================================
# Load prepared non-US data
# ==============================================================================

print("\nLoading prepared dataset...")
df_noUS = pd.read_csv(PROCESSED / "D2_noUS_data.csv")
for col in ["mean_sst", "mean_bathymetry", "occurence", "nb_bwts", "bartik",
            "imo", "first_detect", "new_arrivals", "richness", "shannon",
            "latitude_port", "longitude_port", "survey", "log_survey",
            "n_arrivals_us", "share_bwts"]:
    if col in df_noUS.columns:
        df_noUS[col] = pd.to_numeric(df_noUS[col], errors="coerce")

print(f"  Loaded {len(df_noUS):,} rows, {df_noUS['unlocode'].nunique()} ports, "
      f"{df_noUS['year'].nunique()} years, {df_noUS['species'].nunique()} species")

# Neighbor ISO3 set (37-country maritime neighbor set)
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

# NOTE: n_arrivals_us (total US vessel arrivals at foreign port) is NOT included
# as a control, despite an analogy with D1. The analogy is invalid:
# In D1, n_arrivals and BWE are independent measures at the same US ports.
# In D2, nb_bwts <= n_arrivals_us BY CONSTRUCTION — both come from LLI, and
# nb_bwts is literally a subset of n_arrivals_us. Including n_arrivals_us
# changes the estimand to "effect of one more BWTS vessel HOLDING TOTAL US
# TRAFFIC FIXED", destroying the identifying variation (Partners PPML drops
# to insignificance). The OVB argument instead relies on NBIC measurement
# error: nb_bwts undercounts BWTS vessels, creating classical attenuation.
# DO NOT ADD n_arrivals_us TO THIS SPECIFICATION.
xvars_occ = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_occ    = "iso3 + year + species"

# Partners PPML
res_part_ppml_occ = run_ppml(
    df_noUS, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Partners Occ PPML")

# Neighbors PPML + pairs cluster bootstrap (country-level)
# cluster_col="iso3" aligns main SE with the pairs bootstrap (both country-level)
df_neigh = df_noUS[df_noUS["iso3"].isin(neighbor_iso3)].copy()
res_neigh_ppml_occ = run_ppml(
    df_neigh, "occurence", xvars_occ, fe_occ, "unlocode",
    label="Neighbors Occ PPML", cluster_col="iso3")
boot_pp_occ = pairs_bootstrap_pval_ppml(
    df_neigh, "occurence", xvars_occ, "iso3", "nb_bwts", fe_occ)
if res_neigh_ppml_occ is not None and boot_pp_occ is not None:
    res_neigh_ppml_occ["_boot_pval_nb_bwts"] = boot_pp_occ


# ==============================================================================
# PART II: Shannon diversity regressions (port-year level)
# ==============================================================================

print("\n" + "=" * 72)
print("PART II: Shannon diversity regressions (port-year level)")
print("=" * 72)

div_all = df_noUS.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    shannon=("shannon", "first"),
    nb_bwts=("nb_bwts", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

xvars_shan = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_shan    = "iso3 + year"

# Partners PPML
res_part_ppml_shan = run_ppml(
    div_all, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Partners Shannon PPML")

# Neighbors PPML + pairs bootstrap
div_neigh = div_all[div_all["iso3"].isin(neighbor_iso3)].copy()
res_neigh_ppml_shan = run_ppml(
    div_neigh, "shannon", xvars_shan, fe_shan, "unlocode",
    label="Neighbors Shannon PPML", cluster_col="iso3")
boot_pp_shan = pairs_bootstrap_pval_ppml(
    div_neigh, "shannon", xvars_shan, "iso3", "nb_bwts", fe_shan)
if res_neigh_ppml_shan is not None and boot_pp_shan is not None:
    res_neigh_ppml_shan["_boot_pval_nb_bwts"] = boot_pp_shan


# ==============================================================================
# PART III: New Arrivals regressions (port-year level)
# ==============================================================================

print("\n" + "=" * 72)
print("PART III: New Arrivals regressions (port-year level)")
print("=" * 72)

det_all = df_noUS.groupby(["unlocode", "year", "iso3"], as_index=False).agg(
    new_arrivals=("new_arrivals", "first"),
    nb_bwts=("nb_bwts", "first"),
    mean_sst=("mean_sst", "mean"),
    mean_bathymetry=("mean_bathymetry", "mean"),
    latitude_port=("latitude_port", "first"),
    longitude_port=("longitude_port", "first"),
)

xvars_det = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_det    = "iso3 + year"

# Partners PPML
res_part_ppml_det = run_ppml(
    det_all, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Partners New Arrivals PPML")

# Neighbors PPML + pairs bootstrap
det_neigh = det_all[det_all["iso3"].isin(neighbor_iso3)].copy()
res_neigh_ppml_det = run_ppml(
    det_neigh, "new_arrivals", xvars_det, fe_det, "unlocode",
    label="Neighbors New Arrivals PPML", cluster_col="iso3")
boot_pp_det = pairs_bootstrap_pval_ppml(
    det_neigh, "new_arrivals", xvars_det, "iso3", "nb_bwts", fe_det)
if res_neigh_ppml_det is not None and boot_pp_det is not None:
    res_neigh_ppml_det["_boot_pval_nb_bwts"] = boot_pp_det


# ==============================================================================
# PART IV: Build panel tables
#   Main table  : Panel A (Occurrence) → Tables/3_tab_all_D2.tex
#   Appendix BC : Panels B+C           → Appendix/3_tab_D2_panels_BC.tex
# ==============================================================================

print("\n" + "=" * 72)
print("PART IV: Building panel tables")
print("=" * 72)

panel_a = {
    "label":          "Occurrence",
    "res_us":         res_us_occ,
    "res_part_ppml":  res_part_ppml_occ,
    "res_neigh_ppml": res_neigh_ppml_occ,
}
panel_b = {
    "label":          r"Shannon Diversity (H$'$)",
    "res_us":         res_us_shan,
    "res_part_ppml":  res_part_ppml_shan,
    "res_neigh_ppml": res_neigh_ppml_shan,
}
panel_c = {
    "label":          "New Arrivals",
    "res_us":         res_us_det,
    "res_part_ppml":  res_part_ppml_det,
    "res_neigh_ppml": res_neigh_ppml_det,
}

# Main table: Occurrence only, no panel header, controls shown
build_panel_table(
    [panel_a], TAB / "3_tab_all_D2.tex",
    us_treat_label="bwe", us_treat_row_label="BWE (M MT)", species_fe=True,
    show_panel_header=False,
    us_controls=[
        ("n_arrivals",      "Vessel arrivals"),
        ("survey",          "Survey effort"),
    ],
    nonus_controls=[
        ("mean_sst",         "Sea surface temp."),
        ("mean_bathymetry",  "Bathymetry"),
    ],
)

# Appendix table: Panels B and C (no species FE — port-year level)
build_panel_table(
    [panel_b, panel_c], APPENDIX / "3_tab_D2_panels_BC.tex",
    us_treat_label="bwe", us_treat_row_label="BWE (M MT)", species_fe=False,
    panel_offset=1)


print("\nDone. Main + appendix BC tables produced.")


# ==============================================================================
# PART 2 (ROBUSTNESS): Leave-one-country-out (LOO) — Panel A Occurrence
# ==============================================================================

print("\n" + "=" * 72)
print("PART 2 (ROBUSTNESS): Leave-one-country-out (LOO) — Panel A Occurrence")
print("=" * 72)

xvars_occ_loo = ["nb_bwts", "mean_bathymetry", "mean_sst"]
fe_occ_loo    = "iso3 + year + species"
port_col      = "unlocode"

obs_by_iso3   = df_noUS.groupby("iso3").size().sort_values(ascending=False)
top5_iso3     = obs_by_iso3.head(5).index.tolist()
loo_countries = list(dict.fromkeys(top5_iso3 + ["GBR"]))

joint_drop_iso3 = [iso for iso in ["GBR", "DEU", "NLD"] if iso in obs_by_iso3.index]
n_joint         = sum(obs_by_iso3.get(iso, 0) for iso in joint_drop_iso3)

print(f"\nTop-5 countries by row count:")
for iso in top5_iso3:
    print(f"  {iso}: {obs_by_iso3[iso]:,} obs")

# Baseline: reuse Partners Occ PPML from PART I
res_base_ppml = res_part_ppml_occ

loo_results = []
for iso in loo_countries:
    n_dropped = obs_by_iso3.get(iso, 0)
    df_loo    = df_noUS[df_noUS["iso3"] != iso].copy()
    print(f"\n{'=' * 72}\nLOO: Drop {iso}  [{n_dropped:,} obs]\n{'=' * 72}")
    loo_results.append({
        "iso3":   iso,
        "n_drop": n_dropped,
        "ppml":   run_ppml(df_loo, "occurence", xvars_occ_loo, fe_occ_loo, port_col,
                           label=f"Drop {iso} ({n_dropped:,} obs) PPML"),
    })

print(f"\n{'=' * 72}\nLOO: Drop {'+'.join(joint_drop_iso3)}  [{n_joint:,} obs]\n{'=' * 72}")
df_joint      = df_noUS[~df_noUS["iso3"].isin(joint_drop_iso3)].copy()
res_joint_ppml = run_ppml(df_joint, "occurence", xvars_occ_loo, fe_occ_loo, port_col,
                          label=f"Drop {'+'.join(joint_drop_iso3)} PPML")

# --- Build LOO table (PPML only) ---
rows = []
ppml_c, ppml_s = fmt_coef_cell(res_base_ppml)
rows.append({"label": "Full sample (baseline)", "n_drop": "",
             "nobs": nobs(res_base_ppml), "coef": ppml_c, "se": ppml_s})

for r in loo_results:
    ppml_c, ppml_s = fmt_coef_cell(r["ppml"])
    rows.append({"label": f"Drop {r['iso3']}", "n_drop": f"{r['n_drop']:,}",
                 "nobs": nobs(r["ppml"]), "coef": ppml_c, "se": ppml_s})

ppml_c, ppml_s = fmt_coef_cell(res_joint_ppml)
rows.append({"label": "Drop " + "+".join(joint_drop_iso3),
             "n_drop": f"{n_joint:,}",
             "nobs": nobs(res_joint_ppml), "coef": ppml_c, "se": ppml_s})

out = []
out.append(r"% LOO robustness: D2 partner occurrence (Panel A), nb_bwts, PPML only")
out.append(r"% Generated by 3_estim_D2.py")
out.append(r"\begin{tabular}{lc r r}")
out.append(r"\hline\hline")
out.append(r" & Obs.\ dropped & $N$ & BWTS Vessels \\")
out.append(r"            &               &     & PPML (port-cluster SE) \\")
out.append(r"\hline")

for i, row in enumerate(rows):
    out.append(
        f"{row['label']} & {row['n_drop']}"
        f" & {row['nobs']}"
        f" & {row['coef']}"
        r" \\"
    )
    out.append(f"             & & & {row['se']} \\\\")
    if i == 0:
        out.append(r"[0.5em]")

out.append(r"\hline")
out.append(
    r"\multicolumn{4}{p{0.75\linewidth}}{\footnotesize"
    r"\textit{Notes:} Panel A occurrence specification (port-year-species level). "
    r"FE: country + year + species. Controls: bathymetry, SST. "
    r"PPML (pyfixest fepois); SE clustered at port level. "
    r"\sym{*} $p<0.10$, \sym{**} $p<0.05$, \sym{***} $p<0.01$.}\\"
)
out.append(r"\hline\hline")
out.append(r"\end{tabular}")

(APPENDIX / "5b_tab_loo_D2.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"\nLOO table written to {APPENDIX / '5b_tab_loo_D2.tex'}")


# ==============================================================================
# PART 3 (ROBUSTNESS): Year-by-year interaction + post-2017 — Panel A Occurrence
# ==============================================================================

print("\n" + "=" * 72)
print("PART 3 (ROBUSTNESS): Year-by-year and post-2017 robustness")
print("=" * 72)

BASE_YEAR   = 2015
df_partners = df_noUS.copy()
df_partners["post2017"] = (df_partners["year"] >= 2018).astype(float)
df_partners["nb_bwts_x_post2017"] = df_partners["nb_bwts"] * df_partners["post2017"]
for yr in [2016, 2017, 2018, 2019]:
    df_partners[f"nb_bwts_x_{yr}"] = (
        df_partners["nb_bwts"] * (df_partners["year"] == yr).astype(float)
    )

controls_occ = ["mean_bathymetry", "mean_sst"]
year_inter   = [f"nb_bwts_x_{yr}" for yr in [2016, 2017, 2018, 2019]]
xvars_yearly = ["nb_bwts"] + year_inter + controls_occ
# Post-2017 table removed from paper — result stated in yearly figure note.
# xvars_post   = ["nb_bwts", "nb_bwts_x_post2017"] + controls_occ

print("\n--- Year-by-year PPML ---")
res_ppml_yearly = run_ppml(df_partners, "occurence", xvars_yearly,
                            fe_occ, port_col, label="Partners Occ PPML yearly")

ppml_coefs = extract_yearly_coefs(res_ppml_yearly, BASE_YEAR)

# --- Coefficient plot (PPML only, single panel) ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
color = "#d6604d"

years  = ppml_coefs["year"].values
betas  = ppml_coefs["coef"].values
ci_lo  = ppml_coefs["ci_lo"].values
ci_hi  = ppml_coefs["ci_hi"].values
order  = np.argsort(years)
years, betas, ci_lo, ci_hi = (years[order], betas[order],
                               ci_lo[order], ci_hi[order])

ax.fill_between(years, ci_lo, ci_hi, color=color, alpha=0.18)
ax.plot(years, betas, marker="o", color=color, linewidth=2, markersize=6)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.axvline(2015, color="grey", linewidth=0.8, linestyle=":")
ax.axvline(2017.75, color="#4d9221", linewidth=1.2, linestyle="--",
           label="IMO BWM in force (Sep 2017)")
ax.set_xticks([2015, 2016, 2017, 2018, 2019])
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel(r"Coefficient on $nb\_bwts \times \mathbf{1}[year=t]$", fontsize=11)
ax.set_title(r"PPML: $nb\_bwts \times \mathbf{1}[year=t]$ coefficient"
             "\n(base = 2015, 95% CI)", fontsize=10)
ax.legend(fontsize=9, loc="lower left")
ax.axvspan(2015 - 0.3, 2017.75, alpha=0.05, color="blue")
ax.axvspan(2017.75, 2019 + 0.3, alpha=0.05, color="red")

fig.text(0.5, -0.03,
         "Note: 2015 point = main nb_bwts coefficient (base year). "
         "2016–2019 points = incremental interaction coefficients. "
         "PPML (pyfixest fepois); port-cluster SE. Partner ports, Panel A.",
         ha="center", fontsize=8, style="italic")
plt.tight_layout(rect=[0, 0.05, 1, 1])
fig_path = APPENDIX / "5c_fig_yearly_D2.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure saved to {fig_path}")

# Post-2017 table removed — result stated in yearly figure note.

# ==============================================================================
# PART 4: Bartik / shift-share identification (Port FE + reduced form)
#
# Shift-share design (Goldsmith-Pinkham, Sorkin & Swift 2020):
#   Shock:  BWTS adoption rate at each US departure port × year
#   Share:  baseline (2015) connectivity from foreign port to each US port
#   bartik_jt = Σ_k share_jk × bwts_rate_kt
#
# Three columns: (1) Baseline nb_bwts, (2) Port FE, (3) Bartik RF
# Output: Tables/3_tab_bartik_D2.tex
# ==============================================================================

print("\n" + "=" * 72)
print("PART 4: Bartik / shift-share identification")
print("=" * 72)

# Re-use df_noUS, split partners/neighbors (already defined above)
df_part_b  = df_noUS[~df_noUS["iso3"].isin(neighbor_iso3)].copy()
df_neigh_b = df_noUS[df_noUS["iso3"].isin(neighbor_iso3)].copy()
print(f"  bartik: mean={df_noUS['bartik'].mean():.4f}, "
      f"sd={df_noUS['bartik'].std():.4f}, "
      f"nonzero={(df_noUS['bartik'] > 0).sum():,}")

# --- Partners ---
print("\n--- Partners: Baseline / Port FE / Bartik ---")
fe_occ_b   = "iso3 + year + species"
fe_port_b  = "unlocode + year + species"
xvars_b    = ["nb_bwts", "mean_bathymetry", "mean_sst"]
xvars_bart = ["bartik", "mean_bathymetry", "mean_sst"]

res_pb_base   = run_ppml(df_part_b, "occurence", xvars_b, fe_occ_b, "unlocode",
                          label="Partners — Baseline (nb_bwts)")
res_pb_portfe = run_ppml(df_part_b, "occurence", xvars_b, fe_port_b, "unlocode",
                          label="Partners — Port FE (nb_bwts)")
res_pb_bartik = run_ppml(df_part_b, "occurence", xvars_bart, fe_occ_b, "unlocode",
                          label="Partners — Bartik reduced form")

# --- Neighbors ---
print("\n--- Neighbors: Baseline / Port FE / Bartik ---")
res_nb_base = run_ppml(df_neigh_b, "occurence", xvars_b, fe_occ_b, "unlocode",
                        label="Neighbors — Baseline (nb_bwts)", cluster_col="iso3")
boot_nb_base = pairs_bootstrap_pval_ppml(
    df_neigh_b, "occurence", xvars_b, "iso3", "nb_bwts", fe_occ_b)
if res_nb_base and boot_nb_base is not None:
    res_nb_base["_boot_pval_nb_bwts"] = boot_nb_base

# Port FE: bootstrap skipped (country resampling corrupts port FE absorption)
res_nb_portfe = run_ppml(df_neigh_b, "occurence", xvars_b, fe_port_b, "unlocode",
                          label="Neighbors — Port FE (nb_bwts)", cluster_col="iso3")

res_nb_bartik = run_ppml(df_neigh_b, "occurence", xvars_bart, fe_occ_b, "unlocode",
                          label="Neighbors — Bartik reduced form", cluster_col="iso3")
boot_nb_bartik = pairs_bootstrap_pval_ppml(
    df_neigh_b, "occurence", xvars_bart, "iso3", "bartik", fe_occ_b)
if res_nb_bartik and boot_nb_bartik is not None:
    res_nb_bartik["_boot_pval_bartik"] = boot_nb_bartik


# --- Build 3-column Bartik comparison table ---
def build_bartik_table(res_part, res_neigh, output_path):
    """3-column table: Baseline | Port FE | Bartik RF, Partners + Neighbors."""
    lines = []
    W = 21

    def pad(s):
        return f"{s:>{W}}"

    def cell(result, var, stars=True, boot_key=None):
        if result is None or var not in result:
            return (pad(""), pad(""))
        c = result[var]["coef"]
        s = result[var]["se"]
        p = result[var]["pval"]
        sym = star_sym(p) if stars else ""
        c_str = pad(f"{fmt_coef(c)}{sym}")
        if boot_key and boot_key in result:
            bp = result[boot_key]
            s_str = pad(f"{fmt_se(s)} [{bp:.3f}]")
        else:
            s_str = pad(fmt_se(s))
        return (c_str, s_str)

    lines.append(r"\begin{tabular}{l*{3}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r" & (1) & (2) & (3) \\")
    lines.append(r" & Baseline & Port FE & Bartik RF \\")
    lines.append(r"\hline")

    lines.append(r"\multicolumn{4}{l}{\textit{Partners}} \\[3pt]")
    c1_c, c1_s = cell(res_part[0], "nb_bwts")
    c2_c, c2_s = cell(res_part[1], "nb_bwts")
    c3_c, c3_s = cell(res_part[2], "bartik")
    lines.append(f"$nb\\_bwts$ & {c1_c} & {c2_c} & \\\\")
    lines.append(f" & {c1_s} & {c2_s} & \\\\")
    lines.append(f"Bartik & & & {c3_c} \\\\")
    lines.append(f" & & & {c3_s} \\\\")
    lines.append(f"Observations & {pad(nobs(res_part[0]))} & {pad(nobs(res_part[1]))} & {pad(nobs(res_part[2]))} \\\\")
    lines.append(r"[6pt]")

    lines.append(r"\multicolumn{4}{l}{\textit{Neighbors}} \\[3pt]")
    c1_c, c1_s = cell(res_neigh[0], "nb_bwts", stars=False, boot_key="_boot_pval_nb_bwts")
    c2_c, c2_s = cell(res_neigh[1], "nb_bwts", stars=False, boot_key="_boot_pval_nb_bwts")
    c3_c, c3_s = cell(res_neigh[2], "bartik", stars=False, boot_key="_boot_pval_bartik")
    lines.append(f"$nb\\_bwts$ & {c1_c} & {c2_c} & \\\\")
    lines.append(f" & {c1_s} & {c2_s} & \\\\")
    lines.append(f"Bartik & & & {c3_c} \\\\")
    lines.append(f" & & & {c3_s} \\\\")
    lines.append(f"Observations & {pad(nobs(res_neigh[0]))} & {pad(nobs(res_neigh[1]))} & {pad(nobs(res_neigh[2]))} \\\\")

    lines.append(r"\hline")
    lines.append(r"Country FE & \checkmark & & \checkmark \\")
    lines.append(r"Port FE & & \checkmark & \\")
    lines.append(r"Year FE & \checkmark & \checkmark & \checkmark \\")
    lines.append(r"Species FE & \checkmark & \checkmark & \checkmark \\")
    lines.append(r"Controls & \checkmark & \checkmark & \checkmark \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"% Col 1: Baseline PPML with nb_bwts, country FE.")
    lines.append(r"% Col 2: PPML with nb_bwts, port FE (within-port variation only).")
    lines.append(r"% Col 3: Bartik reduced form — bartik_jt = sum_k(share_jk * bwts_rate_kt).")

    tex = "\n".join(lines)
    output_path.write_text(tex)
    print(f"  Saved {output_path}")


build_bartik_table(
    [res_pb_base, res_pb_portfe, res_pb_bartik],
    [res_nb_base, res_nb_portfe, res_nb_bartik],
    TAB / "3_tab_bartik_D2.tex",
)

# --- First-stage diagnostic (OLS, collapsed to port-year) ---
print("\n  First-stage OLS (nb_bwts ~ bartik + controls | country + year, port-year level):")
try:
    py = df_part_b.groupby(["unlocode", "year", "iso3"]).agg(
        nb_bwts=("nb_bwts", "first"), bartik=("bartik", "first"),
        mean_sst=("mean_sst", "mean"), mean_bathymetry=("mean_bathymetry", "mean"),
    ).reset_index()
    fs = pf.feols("nb_bwts ~ bartik + mean_bathymetry + mean_sst | iso3 + year",
                   data=py, vcov={"CRV1": "unlocode"})
    t_stat = fs.coef().values[0] / fs.se().values[0]
    print(f"    bartik coef: {fs.coef().values[0]:.4f} (SE={fs.se().values[0]:.4f})")
    print(f"    t-stat: {t_stat:.2f}, F-stat: {t_stat**2:.2f}, N={fs._N}")
except Exception as e:
    print(f"    First stage failed: {e}")

print("\n" + "=" * 72)
print("Done. All D2 estimations complete.")
print("=" * 72)
