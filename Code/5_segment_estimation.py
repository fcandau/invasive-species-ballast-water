"""
5_segment_estimation.py
=======================
D1 Neighbor analysis — Coastal segment PPML regressions.

Reads:
  Data/Processed/D1_segment_data.csv     (from 4_particle_tracking.py, conditional on detection)
  Data/Processed/D1_segment_balanced.csv  (from 4_particle_tracking.py, balanced with monitoring)

Outputs:
  Output/Tables/5_tab_segment_D1.tex           — Main table (3 cols: Occ/Shannon/NewArr)
  Output/Figures/5_es_segment.png              — Event study
  Output/Appendix/7_tab_lagrangian_vs_naive.tex — Lagrangian vs naive comparison
  Output/Appendix/7_tab_loo_segment.tex        — Leave-one-country-out (occurrence)
  Output/Appendix/7_tab_loo_segment_shannon.tex — Leave-one-country-out (Shannon)
  Output/Appendix/7_tab_segment_noport.tex     — No-port subsample + interaction

Usage:
  python 5_segment_estimation.py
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

BOOT_REPS = 999
SEED = 42
REF_YEAR = 2011
D1_YEARS = list(range(2007, 2016))
ES_YEARS = [y for y in D1_YEARS if y != REF_YEAR]


# ==============================================================================
# Helpers
# ==============================================================================

def run_ppml(data, dep_var, xvars, fe_str, cluster_col, label=""):
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed = [dep_var] + xvars + [cluster_col] + fe_cols
    data_clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit = pf.fepois(formula, data=data_clean, vcov={"CRV1": cluster_col},
                        fixef_rm="singleton")
    except Exception as e:
        print(f"  PPML FAILED for {label}: {e}")
        return None
    coefs, ses, pvals = fit.coef().values, fit.se().values, fit.pvalue().values
    coefnames = list(fit._coefnames)
    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
    result["_nobs"] = fit._N
    result["_label"] = label
    print(f"  === {label} === N={fit._N}")
    for v in xvars[:4]:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"    {v:30s} {c:10.4f} ({s:.4f}) {star}")
    return result


def pairs_bootstrap_pval(data, dep_var, xvars, cluster_var, param, fe_str,
                          reps=BOOT_REPS, seed=SEED):
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed = [dep_var] + xvars + [cluster_var] + fe_cols
    data_clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit0 = pf.fepois(formula, data=data_clean, vcov={"CRV1": cluster_var},
                         fixef_rm="singleton")
    except Exception:
        return np.nan
    idx0 = list(fit0._coefnames).index(param) if param in fit0._coefnames else None
    if idx0 is None:
        return np.nan
    b_hat, se_hat = fit0.coef().values[idx0], fit0.se().values[idx0]
    if se_hat == 0:
        return np.nan
    t_obs = abs(b_hat / se_hat)
    clusters = data_clean[cluster_var].unique()
    G = len(clusters)
    rng = np.random.default_rng(seed)
    t_boots = []
    for r in range(reps):
        chosen = rng.choice(clusters, size=G, replace=True)
        frames = [data_clean[data_clean[cluster_var] == c].copy() for c in chosen]
        for j, f in enumerate(frames):
            f[cluster_var] = f"{f[cluster_var].iloc[0]}_{j}"
        boot_data = pd.concat(frames, ignore_index=True)
        try:
            fit_r = pf.fepois(formula, data=boot_data, vcov={"CRV1": cluster_var},
                              fixef_rm="singleton")
            idx_r = list(fit_r._coefnames).index(param)
            b_r, se_r = fit_r.coef().values[idx_r], fit_r.se().values[idx_r]
            if se_r > 0:
                t_boots.append(abs((b_r - b_hat) / se_r))
        except Exception:
            continue
    if len(t_boots) < 50:
        return np.nan
    pval = np.mean(np.array(t_boots) >= t_obs)
    print(f"    Bootstrap p for {param}: {pval:.3f} ({len(t_boots)}/{reps} reps)")
    return pval


def star_sym(p):
    if pd.isna(p): return ""
    if p < 0.01: return r"\sym{***}"
    elif p < 0.05: return r"\sym{**}"
    elif p < 0.10: return r"\sym{*}"
    return ""

def nobs(result):
    return f"{int(result['_nobs']):,}" if result else ""

def fmt_cell(result, var):
    if result is None or var not in result:
        return ("", "")
    c, s, p = result[var]["coef"], result[var]["se"], result[var]["pval"]
    return (f"{c:9.4f}{star_sym(p)}", f"({s:.4f})")


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    t0 = time.time()
    print("=" * 70)
    print("  5_segment_estimation.py — D1 Neighbor PPML (Coastal Segments)")
    print("=" * 70)

    # Load segment-year data (species-level conditional panel)
    df = pd.read_csv(PROCESSED / "D1_segment_data.csv")
    for col in ["occurence", "bwe_drift", "bwe_naive_300km", "mean_sst",
                "mean_bathymetry", "mean_sss", "shannon", "new_arrivals",
                "policy_x_bwe_drift", "trend_bwe", "policy_x_bwe_naive", "trend_bwe_naive"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["segment_id"] = df["segment_id"].astype(str)
    df["species"] = df["species"].astype(str)

    # Load balanced panel (with monitoring)
    bal_path = PROCESSED / "D1_segment_balanced.csv"
    dfb = pd.read_csv(bal_path) if bal_path.exists() else None
    if dfb is not None:
        for col in ["n_wrims", "n_native", "bwe_drift", "policy_x_bwe_drift",
                     "trend_bwe", "log_n_native", "mean_sst"]:
            if col in dfb.columns:
                dfb[col] = pd.to_numeric(dfb[col], errors="coerce")
        dfb["segment_id"] = dfb["segment_id"].astype(str)

    print(f"  Rows: {len(df):,}, Segments: {df['segment_id'].nunique()}")
    print(f"  Countries: {df['iso3'].nunique()}, Species: {df['species'].nunique()}")

    treat_var = "policy_x_bwe_drift"
    fe_occ = "segment_id + year + species"
    fe_py = "segment_id + year"

    # ==================================================================
    # PART 1: Main table — All segments, 3 columns, with controls
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 1: Main table (All segments, Occ / Shannon / NewArr)")
    print("=" * 70)

    xvars_occ = [treat_var, "bwe_drift", "mean_sst"]
    xvars_py = [treat_var, "bwe_drift", "mean_sst"]

    res_occ = run_ppml(df, "occurence", xvars_occ, fe_occ, "iso3", "Occ All")
    boot_occ = pairs_bootstrap_pval(df, "occurence", xvars_occ, "iso3", treat_var, fe_occ)

    # Mean of DV and number of clusters for occurrence (species-level)
    occ_clean = df.dropna(subset=["occurence"] + xvars_occ).copy()
    mean_occ = occ_clean["occurence"].mean()
    n_clusters_occ = occ_clean["iso3"].nunique()

    # Collapse to segment-year
    agg_cols = {"occurence": "sum", "shannon": "first", "new_arrivals": "first",
                "bwe_drift": "first", "bwe_naive_300km": "first",
                "policy_x_bwe_drift": "first", "trend_bwe": "first",
                "mean_sst": "mean", "policy": "first", "year_c": "first",
                "iso3": "first", "has_port": "first"}
    df_sy = df.groupby(["segment_id", "year"]).agg(agg_cols).reset_index()

    res_na = run_ppml(df_sy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_py, fe_py,
                      "iso3", "NewArr All")
    res_sha = run_ppml(df_sy.dropna(subset=["shannon"]), "shannon", xvars_py, fe_py,
                       "iso3", "Shannon All")
    boot_sha = pairs_bootstrap_pval(df_sy.dropna(subset=["shannon"]), "shannon", xvars_py,
                                     "iso3", treat_var, fe_py)

    # Mean of DV and number of clusters for segment-year panels
    na_clean = df_sy.dropna(subset=["new_arrivals"] + xvars_py).copy()
    sha_clean = df_sy.dropna(subset=["shannon"] + xvars_py).copy()
    mean_na = na_clean["new_arrivals"].mean()
    mean_sha = sha_clean["shannon"].mean()
    n_clusters_na = na_clean["iso3"].nunique()
    n_clusters_sha = sha_clean["iso3"].nunique()

    # Build 3-column table (Occurrence, New Arrivals, Shannon)
    lines = []
    lines.append(r"\begin{tabular}{l*{3}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
    lines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{New Arrivals}&\multicolumn{1}{c}{Shannon H$'$}\\")
    lines.append(r"\hline")

    for var, label in [(treat_var, r"Post2012 $\times$ BWE$^{drift}$")]:
        c1, s1 = fmt_cell(res_occ, var)
        c2, s2 = fmt_cell(res_na, var)
        c3, s3 = fmt_cell(res_sha, var)
        lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        boot_str_occ = f" [{boot_occ:.3f}]" if boot_occ is not None and not np.isnan(boot_occ) else ""
        boot_str_sha = f" [{boot_sha:.3f}]" if boot_sha is not None and not np.isnan(boot_sha) else ""
        lines.append(f"            &{s1 + boot_str_occ:>21s}&{s2:>21s}&{s3 + boot_str_sha:>21s}\\\\")
        lines.append("[0.5em]")

    for var, label in [("bwe_drift", r"BWE$^{drift}$ (levels)"),
                        ("mean_sst", "Sea surface temp.")]:
        c1, s1 = fmt_cell(res_occ, var)
        c2, s2 = fmt_cell(res_na, var)
        c3, s3 = fmt_cell(res_sha, var)
        lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        lines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")

    lines.append("[0.5em]")
    lines.append(f"Observations&{nobs(res_occ):>21s}&{nobs(res_na):>21s}&{nobs(res_sha):>21s}\\\\")
    lines.append(f"Mean dep.\\ var.&{mean_occ:21.3f}&{mean_na:21.3f}&{mean_sha:21.3f}\\\\")
    lines.append(f"Clusters&{n_clusters_occ:>21d}&{n_clusters_na:>21d}&{n_clusters_sha:>21d}\\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Species FE            &    \cmark{}&            &            \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"% PPML (pyfixest fepois). Treatment: Post2012 x BWE_drift (thousands MT).")
    lines.append(r"% Col 1: Occurrence (segment-species-year). Col 2: New Arrivals. Col 3: Shannon. Cols 2-3: segment-year.")
    lines.append(r"% Controls: BWE_drift level, SST. SE clustered at country level.")
    lines.append(r"% Bootstrap p-values in brackets (999 reps, country-level).")
    lines.append(r"% * p<0.10, ** p<0.05, *** p<0.01.")

    (TAB / "5_tab_segment_D1.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 5_tab_segment_D1.tex")

    # ==================================================================
    # PART 1b: Composition table — Richness + Evenness decomposition
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 1b: Composition table (Richness + Evenness)")
    print("=" * 70)

    # Compute richness and evenness at segment-year level
    import numpy as np_local

    # Richness already in df_sy from aggregation (species nunique)
    # Need to compute it from the species-level data
    richness_sy = df.groupby(["segment_id", "year"])["species"].nunique().reset_index(name="richness_count")
    df_sy2 = df_sy.merge(richness_sy, on=["segment_id", "year"], how="left")

    # Evenness = Shannon / ln(richness), only where richness > 1 and shannon > 0
    sha_vals = df_sy2["shannon"].copy()  # persistence-filtered shannon
    rich_vals = df_sy2["richness_count"].copy()
    df_sy2["log_richness"] = np.log(rich_vals.clip(lower=1))
    df_sy2["evenness"] = sha_vals / df_sy2["log_richness"].replace(0, np.nan)

    res_rich = run_ppml(df_sy2.dropna(subset=["richness_count"]), "richness_count",
                        xvars_py, fe_py, "iso3", "Richness")
    rich_clean = df_sy2.dropna(subset=["richness_count"] + xvars_py).copy()
    mean_rich = rich_clean["richness_count"].mean()
    n_clusters_rich = rich_clean["iso3"].nunique()

    # Include evenness=0 (PPML handles zeros); only require richness>=2
    # so evenness is defined (ln(richness) > 0). This maximizes clusters.
    even_data = df_sy2[(df_sy2["richness_count"] >= 2) & df_sy2["evenness"].notna()].copy()
    res_even = run_ppml(even_data, "evenness", xvars_py, fe_py, "iso3", "Evenness")
    boot_rich = pairs_bootstrap_pval(
        df_sy2.dropna(subset=["richness_count"] + xvars_py),
        "richness_count", xvars_py, "iso3", treat_var, fe_py)
    boot_even = pairs_bootstrap_pval(
        even_data, "evenness", xvars_py, "iso3", treat_var, fe_py)
    even_clean = even_data.dropna(subset=xvars_py).copy()
    mean_even = even_clean["evenness"].mean()
    n_clusters_even = even_clean["iso3"].nunique()

    # Build 2-column table
    lines = []
    lines.append(r"\begin{tabular}{l*{2}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}\\")
    lines.append(r"            &\multicolumn{1}{c}{Richness}&\multicolumn{1}{c}{Evenness}\\")
    lines.append(r"\hline")

    # Treatment row with bootstrap p-values
    c1, s1 = fmt_cell(res_rich, treat_var)
    c2, s2 = fmt_cell(res_even, treat_var)
    boot_rich_str = f" [{boot_rich:.3f}]" if boot_rich is not None else ""
    boot_even_str = f" [{boot_even:.3f}]" if boot_even is not None else ""
    lines.append(f"Post2012 $\\times$ BWE$^{{drift}}$&{c1:>21s}&{c2:>21s}\\\\")
    lines.append(f"            &{s1 + boot_rich_str:>21s}&{s2 + boot_even_str:>21s}\\\\")

    for var, label in [("bwe_drift", r"BWE$^{drift}$ (levels)"),
                        ("mean_sst", "Sea surface temp.")]:
        c1, s1 = fmt_cell(res_rich, var)
        c2, s2 = fmt_cell(res_even, var)
        lines.append(f"{label}&{c1:>21s}&{c2:>21s}\\\\")
        lines.append(f"            &{s1:>21s}&{s2:>21s}\\\\")

    lines.append("[0.5em]")
    lines.append(f"Observations&{nobs(res_rich):>21s}&{nobs(res_even):>21s}\\\\")
    lines.append(f"Mean dep.\\ var.&{mean_rich:21.3f}&{mean_even:21.3f}\\\\")
    lines.append(f"Clusters&{n_clusters_rich:>21d}&{n_clusters_even:>21d}\\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE            &    \cmark{}&    \cmark{}\\")
    lines.append(r"Year FE               &    \cmark{}&    \cmark{}\\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"% PPML. Richness = species count. Evenness = Shannon / ln(richness).")
    lines.append(r"% Segment-year level. Controls: BWE_drift level, SST. SE clustered at country level.")

    (TAB / "5b_tab_composition_D1.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 5b_tab_composition_D1.tex")

    # PART 1c (mechanism tests) removed — verbal explanation in main text.
    # Tests archived: share interaction + US-origin match were inconclusive
    # (share interaction contaminated by mean reversion; US-origin opens
    # more questions than it answers). See commit history for code.

    # ==================================================================
    # PART 2: Event studies
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 2: Event studies (Occurrence + Shannon, then Evenness)")
    print("=" * 70)

    # Create year interactions for species-level data
    for yr in ES_YEARS:
        df[f"bwe_drift_x_{yr}"] = (df["year"] == yr).astype(float) * df["bwe_drift"]

    # Also create year interactions for segment-year data
    for yr in ES_YEARS:
        df_sy[f"bwe_drift_x_{yr}"] = (df_sy["year"] == yr).astype(float) * df_sy["bwe_drift"]
        df_sy2[f"bwe_drift_x_{yr}"] = (df_sy2["year"] == yr).astype(float) * df_sy2["bwe_drift"]

    year_vars = [f"bwe_drift_x_{yr}" for yr in ES_YEARS]

    def extract_es(result):
        rows = []
        for yr in ES_YEARS:
            key = f"bwe_drift_x_{yr}"
            if key in result:
                b, s = result[key]["coef"], result[key]["se"]
                rows.append({"year": yr, "coef": b, "se": s,
                             "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
        rows.append({"year": REF_YEAR, "coef": 0, "se": 0, "ci_lo": 0, "ci_hi": 0})
        return pd.DataFrame(rows).sort_values("year")

    # --- 2a: Occurrence ES (segment-species-year) ---
    xvars_es_occ = ["bwe_drift", "mean_sst"] + year_vars
    res_es_occ = run_ppml(df, "occurence", xvars_es_occ, fe_occ, "iso3", "ES Occurrence")

    # --- 2b: New Arrivals ES (segment-year) ---
    xvars_es_py = ["bwe_drift", "mean_sst"] + year_vars
    na_es_sub = df_sy.dropna(subset=["new_arrivals"]).copy()
    res_es_na = run_ppml(na_es_sub, "new_arrivals", xvars_es_py, fe_py, "iso3", "ES New Arrivals")

    # --- 2c: Shannon ES (segment-year, persistence-filtered) ---
    sha_sub = df_sy.dropna(subset=["shannon"]).copy()
    res_es_sha = run_ppml(sha_sub, "shannon", xvars_es_py, fe_py, "iso3", "ES Shannon")

    # --- 2-panel figure: New Arrivals + Shannon ---
    if res_es_na and res_es_sha:
        es_na = extract_es(res_es_na)
        es_sha = extract_es(res_es_sha)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        for ax, es, title in [(ax1, es_na, "New Arrivals"), (ax2, es_sha, "Shannon H'")]:
            ax.errorbar(es["year"], es["coef"],
                        yerr=[es["coef"] - es["ci_lo"], es["ci_hi"] - es["coef"]],
                        fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1)
            ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
            ax.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
            ax.set_xlabel("Year")
            ax.set_title(title)
            ax.set_xticks(D1_YEARS)
            ax.tick_params(axis="x", rotation=45)

        ax1.set_ylabel(r"Coefficient on BWE$^{drift}$ $\times$ Year")
        plt.tight_layout()
        plt.savefig(FIG / "5_es_segment.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: 5_es_segment.png")

    # --- 2c: Evenness ES (segment-year) ---
    even_sub = df_sy2[(df_sy2["evenness"] > 0) & df_sy2["evenness"].notna()].copy()
    res_es_even = run_ppml(even_sub, "evenness", xvars_es_py, fe_py, "iso3", "ES Evenness")

    if res_es_even:
        es_even = extract_es(res_es_even)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.errorbar(es_even["year"], es_even["coef"],
                    yerr=[es_even["coef"] - es_even["ci_lo"], es_even["ci_hi"] - es_even["coef"]],
                    fmt="o-", color="darkgreen", markersize=5, capsize=3, linewidth=1)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_xlabel("Year")
        ax.set_ylabel(r"Coefficient on BWE$^{drift}$ $\times$ Year")
        ax.set_xticks(D1_YEARS)
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(FIG / "5b_es_evenness.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: 5b_es_evenness.png")

    # ==================================================================
    # PART 3: Lagrangian vs naive comparison
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 3: Lagrangian vs Naive")
    print("=" * 70)

    res_drift = res_occ  # already computed
    xvars_naive = ["policy_x_bwe_naive", "bwe_naive_300km", "mean_sst"]
    res_naive = run_ppml(df, "occurence", xvars_naive, fe_occ, "iso3", "Naive 300km")

    lines = []
    lines.append(r"\begin{tabular}{l*{2}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r" & (1) Lagrangian & (2) Naive 300km \\")
    lines.append(r"\hline")

    c1, s1 = fmt_cell(res_drift, treat_var)
    c2, s2 = fmt_cell(res_naive, "policy_x_bwe_naive")
    lines.append(f"Post2012 $\\times$ BWE & {c1} & {c2} \\\\")
    lines.append(f" & {s1} & {s2} \\\\")
    lines.append("[0.5em]")
    lines.append(f"Observations & {nobs(res_drift)} & {nobs(res_naive)} \\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE & \cmark{} & \cmark{} \\")
    lines.append(r"Year FE & \cmark{} & \cmark{} \\")
    lines.append(r"Species FE & \cmark{} & \cmark{} \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "7_tab_lagrangian_vs_naive.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 7_tab_lagrangian_vs_naive.tex")

    # ==================================================================
    # PART 4: LOO
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 4: Leave-one-country-out")
    print("=" * 70)

    top_countries = df.groupby("iso3").size().sort_values(ascending=False).head(10).index.tolist()

    lines = []
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Dropped Country & Obs.\ dropped & $\hat{\beta}$ & (SE) & $N$ \\")
    lines.append(r"\hline")

    c_base, s_base = fmt_cell(res_occ, treat_var)
    lines.append(f"\\textit{{Full sample}} & --- & {c_base} & {s_base} & {nobs(res_occ)} \\\\")
    lines.append(r"\hline")

    for c in top_countries:
        sub = df[df["iso3"] != c].copy()
        n_dropped = len(df[df["iso3"] == c])
        res = run_ppml(sub, "occurence", xvars_occ, fe_occ, "iso3", f"Drop {c}")
        if res and treat_var in res:
            c_val, s_val = fmt_cell(res, treat_var)
            lines.append(f"{c} & {n_dropped:,} & {c_val} & {s_val} & {nobs(res)} \\\\")

    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "7_tab_loo_segment.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 7_tab_loo_segment.tex")

    # --- Shannon LOO (segment-year level) ---
    print("\n  LOO for Shannon (segment-year)...")
    top_countries_sy = df_sy.groupby("iso3").size().sort_values(ascending=False).head(10).index.tolist()

    lines = []
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Dropped Country & Obs.\ dropped & $\hat{\beta}$ & (SE) & $N$ \\")
    lines.append(r"\hline")

    c_base_sha, s_base_sha = fmt_cell(res_sha, treat_var)
    lines.append(f"\\textit{{Full sample}} & --- & {c_base_sha} & {s_base_sha} & {nobs(res_sha)} \\\\")
    lines.append(r"\hline")

    sha_data = df_sy.dropna(subset=["shannon"]).copy()
    for c in top_countries_sy:
        sub = sha_data[sha_data["iso3"] != c].copy()
        n_dropped = len(sha_data[sha_data["iso3"] == c])
        res = run_ppml(sub, "shannon", xvars_py, fe_py, "iso3", f"Shannon Drop {c}")
        if res and treat_var in res:
            c_val, s_val = fmt_cell(res, treat_var)
            lines.append(f"{c} & {n_dropped:,} & {c_val} & {s_val} & {nobs(res)} \\\\")

    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "7_tab_loo_segment_shannon.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 7_tab_loo_segment_shannon.tex")

    # ==================================================================
    # PART 5: Appendix — Interaction + No-port subsample
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 5: Interaction + No-port (appendix)")
    print("=" * 70)

    # Interaction
    df["policy_x_bwe_x_port"] = df["policy_x_bwe_drift"] * df["has_port"]
    df["bwe_x_port"] = df["bwe_drift"] * df["has_port"]
    xvars_inter = xvars_occ + ["policy_x_bwe_x_port", "bwe_x_port"]
    res_inter = run_ppml(df, "occurence", xvars_inter, fe_occ, "iso3", "Interaction")

    # No-port
    df_np = df[df["has_port"] == 0].copy()
    res_np = run_ppml(df_np, "occurence", xvars_occ, fe_occ, "iso3", "No-Port")

    lines = []
    lines.append(r"\begin{tabular}{l*{2}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r" & (1) Interaction & (2) No-Port \\")
    lines.append(r"\hline")

    c1, s1 = fmt_cell(res_inter, treat_var)
    c2, s2 = fmt_cell(res_np, treat_var)
    lines.append(f"Post2012 $\\times$ BWE$^{{drift}}$ & {c1} & {c2} \\\\")
    lines.append(f" & {s1} & {s2} \\\\")

    if res_inter and "policy_x_bwe_x_port" in res_inter:
        c_px, s_px = fmt_cell(res_inter, "policy_x_bwe_x_port")
        lines.append(f"$\\times$ has\\_port & {c_px} & \\\\")
        lines.append(f" & {s_px} & \\\\")

    lines.append("[0.5em]")
    lines.append(f"Observations & {nobs(res_inter)} & {nobs(res_np)} \\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE & \cmark{} & \cmark{} \\")
    lines.append(r"Year FE & \cmark{} & \cmark{} \\")
    lines.append(r"Species FE & \cmark{} & \cmark{} \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "7_tab_segment_noport.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: 7_tab_segment_noport.tex")

    # ==================================================================
    # PART 6: Falsification — does treatment predict monitoring?
    # ==================================================================
    if dfb is not None:
        print("\n" + "=" * 70)
        print("PART 6: Falsification — monitoring ~ treatment")
        print("=" * 70)

        dfb["segment_id"] = dfb["segment_id"].astype(str)
        res_fals = run_ppml(dfb, "n_native", [treat_var, "bwe_drift"],
                            "segment_id + year", "iso3", "Falsification: n_native ~ treatment")
        if res_fals and treat_var in res_fals:
            c, s, p = res_fals[treat_var]["coef"], res_fals[treat_var]["se"], res_fals[treat_var]["pval"]
            print(f"  Falsification result: {c:.4f} ({s:.4f}), p={p:.3f}")
            if p > 0.10:
                print(f"  PASS: treatment does not predict monitoring (p={p:.3f})")
            else:
                print(f"  WARNING: treatment predicts monitoring (p={p:.3f})")

    # ==================================================================
    # PART 7: Monitoring-control robustness (Shannon with log_n_native)
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 7: Monitoring-control robustness")
    print("=" * 70)

    # Merge log_n_native from balanced panel into segment-year data
    if dfb is not None and "log_n_native" in dfb.columns:
        monitor = dfb[["segment_id", "year", "log_n_native"]].drop_duplicates()
        df_sy_mon = df_sy.merge(monitor, on=["segment_id", "year"], how="left")
        df_sy_mon["log_n_native"] = df_sy_mon["log_n_native"].fillna(0)

        # Shannon with monitoring control
        sha_mon = df_sy_mon.dropna(subset=["shannon"]).copy()
        sha_mon = sha_mon[sha_mon["shannon"].notna()].copy()
        xvars_mon = [treat_var, "bwe_drift", "log_n_native", "mean_sst"]
        res_sha_mon = run_ppml(sha_mon, "shannon", xvars_mon, fe_py, "iso3",
                               "Shannon + monitoring control")

        # Build 2-column table: (1) baseline Shannon, (2) with monitoring control
        res_sha_base = res_sha  # from PART 1

        mlines = []
        mlines.append(r"\begin{tabular}{l*{2}{c}}")
        mlines.append(r"\hline\hline")
        mlines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}\\")
        mlines.append(r"            &\multicolumn{1}{c}{Baseline}&\multicolumn{1}{c}{Monitoring ctrl.}\\")
        mlines.append(r"\hline")

        for var, label in [(treat_var, r"Post2012 $\times$ BWE$^{drift}$"),
                            ("bwe_drift", r"BWE$^{drift}$ (levels)"),
                            ("mean_sst", "Sea surface temp.")]:
            c1, s1 = fmt_cell(res_sha_base, var)
            c2, s2 = fmt_cell(res_sha_mon, var)
            mlines.append(f"{label}&{c1:>21s}&{c2:>21s}\\\\")
            mlines.append(f"            &{s1:>21s}&{s2:>21s}\\\\")

        # log_n_native row (only in column 2)
        c_mon, s_mon = fmt_cell(res_sha_mon, "log_n_native")
        mlines.append(f"$\\log(n^{{native}})$&{'':>21s}&{c_mon:>21s}\\\\")
        mlines.append(f"            &{'':>21s}&{s_mon:>21s}\\\\")

        mlines.append("[0.5em]")
        mlines.append(f"Observations&{nobs(res_sha_base):>21s}&{nobs(res_sha_mon):>21s}\\\\")
        mlines.append(r"\hline")
        mlines.append(r"Segment FE            &    \cmark{}&    \cmark{}\\")
        mlines.append(r"Year FE               &    \cmark{}&    \cmark{}\\")
        mlines.append(r"\hline\hline")
        mlines.append(r"\end{tabular}")

        (APPENDIX / "7_tab_monitoring_control.tex").write_text(
            "\n".join(mlines), encoding="utf-8")
        print(f"  Saved: 7_tab_monitoring_control.tex")
    else:
        print("  Skipped: balanced panel or log_n_native not available")

    # ==================================================================
    # Remove detrended figure if it exists (no longer used)
    # ==================================================================
    dt_path = FIG / "5_dt_segment.png"
    if dt_path.exists():
        dt_path.unlink()
        print(f"  Deleted orphan: 5_dt_segment.png")

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  Estimation complete in {elapsed/60:.1f} minutes")
    print(f"{'=' * 70}")
