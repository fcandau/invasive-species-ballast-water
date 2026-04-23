"""
3_estimate.py
=============
All estimation for the merged specification (2007-2019).
Treatment: sqrt(BWE_drift) interacted with exchange-era (2012-2015)
and treatment-era (2016-2019) dummies.

NO data construction — reads pre-built panel from 2_build_panels.py.

Reads:
  Data/Processed/D1_unified_segment_data.csv  (2007-2019 species-level panel)
  Data/Processed/D1_segment_balanced.csv      (balanced panel with monitoring)
  Data/Raw/nbic_tank_level_ballast.csv        (for BWE volume figure)

Main outputs:
  Output/Tables/tab_merged.tex               — Main table (Occ / Abundance / Shannon)
  Output/Tables/tab_merged_composition.tex   — Composition (Richness / N common / Berger-Parker)
  Output/Figures/fig_es_merged.png           — 3-panel event study (2007-2019)
  Output/Figures/fig_es_composition.png      — Event study for composition indicators
  Output/Figures/fig_bwe_volumes.png         — Caribbean BWE volumes + BWTS adoption

Robustness outputs (all on merged 2007-2019 √BWE spec):
  Output/Appendix/tab_lagrangian_naive.tex
  Output/Appendix/tab_loo_occurrence.tex
  Output/Appendix/tab_loo_shannon.tex
  Output/Appendix/tab_D1_noport.tex
  Output/Appendix/tab_D1_monitoring.tex
  Output/Appendix/falsification_macros.tex   — \\falsExchP, \\falsTreatP for main2.tex

Usage:
  python 3_estimate.py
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

from estimation_utils import stars, shannon, n_common, berger_parker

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

SEED = 42
REF_YEAR = 2011
ALL_YEARS = list(range(2007, 2020))
ES_YEARS = [y for y in ALL_YEARS if y != REF_YEAR]

# Cluster variable for all inference. country_basin refines country (iso3) by
# splitting the seven two-coast countries (MEX, GTM, HND, NIC, CRI, PAN, COL)
# at the isthmus, because the Pacific and Caribbean/Gulf coasts of these
# countries are physically disconnected (HYCOM currents do not cross land,
# species pools differ by biogeographic realm). See cluster.md sec 8.
# Exception: LOO robustness drops one full iso3 country at a time.
CLUSTER = "country_basin"


# ==============================================================================
# Helpers
# ==============================================================================

def run_ppml(data, dep_var, xvars, fe_str, cluster_col, label=""):
    # CONTRACT: returns a dict shaped {varname: {coef, se, pval}, "_nobs", "_label", "_fit"}.
    # Table writers (fmt_cell, nobs) consume the dict layout. Anything that needs the raw
    # estimator object (.coef() Series, ._vcov, .se() Series, .wald_test, etc.) MUST go
    # through result["_fit"] — DO NOT call result.coef() / result._vcov directly. A prior
    # version of the counterfactual block did exactly that and silently crashed for months
    # because the table block ran first and the macro file from an earlier successful run
    # stayed on disk; see Bug #1 in the 2026-04-16 review.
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
    result["_fit"] = fit  # see CONTRACT above
    print(f"  === {label} === N={fit._N}")
    for v in xvars[:4]:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"    {v:30s} {c:10.4f} ({s:.4f}) {star}")
    return result


def run_ols(data, dep_var, xvars, fe_str, cluster_col, label=""):
    """OLS with FE — for proportions (Berger-Parker).

    Same return contract as run_ppml: dict layout for table writers; the raw
    Feols object lives on result["_fit"]. Never call result.coef()/result._vcov.
    """
    formula = f"{dep_var} ~ {' + '.join(xvars)} | {fe_str}"
    fe_cols = [c.strip() for c in fe_str.split("+")]
    needed = [dep_var] + xvars + [cluster_col] + fe_cols
    data_clean = data.dropna(subset=[c for c in needed if c in data.columns]).reset_index(drop=True)
    try:
        fit = pf.feols(formula, data=data_clean, vcov={"CRV1": cluster_col},
                       fixef_rm="singleton")
    except Exception as e:
        print(f"  OLS FAILED for {label}: {e}")
        return None
    coefs, ses, pvals = fit.coef().values, fit.se().values, fit.pvalue().values
    coefnames = list(fit._coefnames)
    result = {}
    for i, v in enumerate(coefnames):
        result[v] = {"coef": coefs[i], "se": ses[i], "pval": pvals[i]}
    result["_nobs"] = fit._N
    result["_label"] = label
    result["_fit"] = fit
    print(f"  === {label} (OLS) === N={fit._N}")
    for v in xvars[:4]:
        if v in result:
            c, s, p = result[v]["coef"], result[v]["se"], result[v]["pval"]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"    {v:30s} {c:10.4f} ({s:.4f}) {star}")
    return result


# `stars` (significance markers) lives in estimation_utils — imported above.
star_sym = stars  # local alias preserves prior call sites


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
    print("  3_estimate.py — Merged specification (sqrt BWE, 2007-2019)")
    print("=" * 70)

    fe_occ = "segment_id + year + species"
    fe_py = "segment_id + year"

    unified_path = PROCESSED / "D1_unified_segment_data.csv"
    if not unified_path.exists():
        print(f"  ERROR: {unified_path.name} not found. Run 2_build_panels.py first.")
        raise SystemExit(1)

    # Load species-level panel
    mpanel = pd.read_csv(unified_path)
    for col in ["occurence", "bwe_drift", "mean_sst"]:
        mpanel[col] = pd.to_numeric(mpanel[col], errors="coerce")
    mpanel["segment_id"] = mpanel["segment_id"].astype(str)
    mpanel["species"] = mpanel["species"].astype(str)

    print(f"  Rows: {len(mpanel):,}, Segments: {mpanel['segment_id'].nunique()}")
    print(f"  Countries: {mpanel['iso3'].nunique()}, Species: {mpanel['species'].nunique()}")

    # sqrt treatment (compresses skewed BWE distribution, skewness=11.6).
    # bwe_drift is non-negative by construction (sum of weights * volumes,
    # both >=0), but we clip defensively to keep this script numerically
    # identical to 4_sensitivity.py's preprocessing — otherwise the headline
    # would silently drop rows via NaN that the sensitivity rows would keep
    # at zero, and the two would have different sample N. See Bug #4 in the
    # 2026-04-16 review. DO NOT REMOVE THE CLIP.
    mpanel["exchange_era"] = ((mpanel["year"] >= 2012) & (mpanel["year"] <= 2015)).astype(int)
    mpanel["treatment_era"] = (mpanel["year"] >= 2016).astype(int)
    mpanel["sqrt_bwe"] = np.sqrt(mpanel["bwe_drift"].clip(lower=0))
    mpanel["exchange_x_sqrt"] = mpanel["exchange_era"] * mpanel["sqrt_bwe"]
    mpanel["treatment_x_sqrt"] = mpanel["treatment_era"] * mpanel["sqrt_bwe"]

    # ── Segment-year indicators ──

    # Shannon H' over all species detected at segment-year (no persistence filter)
    msy_sha = mpanel.groupby(["segment_id", "year"]).apply(
        shannon, include_groups=False).reset_index(name="shannon")

    # Richness
    msy_rich = mpanel.groupby(["segment_id", "year"])["species"].nunique().reset_index(name="richness")

    # Total abundance
    msy_abund = mpanel.groupby(["segment_id", "year"])["occurence"].sum().reset_index(name="total_abundance")

    # Number of common species (share >= 5%; shared helper)
    msy_ncom = mpanel.groupby(["segment_id", "year"]).apply(
        n_common, include_groups=False).reset_index(name="n_common")

    # Berger-Parker dominance (shared helper)
    msy_bp = mpanel.groupby(["segment_id", "year"]).apply(
        berger_parker, include_groups=False).reset_index(name="berger_parker")

    # New arrivals
    if "is_new" in mpanel.columns:
        msy_na = mpanel.groupby(["segment_id", "year"])["is_new"].sum().reset_index(name="new_arrivals")
    else:
        first_yr = mpanel.groupby(["segment_id", "species"])["year"].min().reset_index(name="fy")
        mpanel_na = mpanel.merge(first_yr, on=["segment_id", "species"], how="left")
        mpanel_na["is_new"] = (mpanel_na["year"] == mpanel_na["fy"]).astype(int)
        msy_na = mpanel_na.groupby(["segment_id", "year"])["is_new"].sum().reset_index(name="new_arrivals")

    # Validate required columns (raise early on bad panel)
    required = ["has_port", "bwe_drift", "mean_sst", "iso3", "country_basin"]
    missing = [c for c in required if c not in mpanel.columns]
    if missing:
        raise KeyError(
            f"D1_unified_segment_data.csv is missing required columns: {missing}. "
            f"Re-run 2_build_panels.py to rebuild the panel."
        )

    # Build segment-year panel
    msy = mpanel.groupby(["segment_id", "year"]).agg(
        sqrt_bwe=("sqrt_bwe", "first"), bwe_drift=("bwe_drift", "first"),
        mean_sst=("mean_sst", "mean"), iso3=("iso3", "first"),
        country_basin=("country_basin", "first"),
        exchange_x_sqrt=("exchange_x_sqrt", "first"),
        treatment_x_sqrt=("treatment_x_sqrt", "first"),
        has_port=("has_port", "first"),
    ).reset_index()
    msy = msy.merge(msy_sha, on=["segment_id", "year"], how="left")
    msy = msy.merge(msy_rich, on=["segment_id", "year"], how="left")
    msy = msy.merge(msy_abund, on=["segment_id", "year"], how="left")
    msy = msy.merge(msy_ncom, on=["segment_id", "year"], how="left")
    msy = msy.merge(msy_bp, on=["segment_id", "year"], how="left")
    msy = msy.merge(msy_na, on=["segment_id", "year"], how="left")

    print(f"  Panel: {len(mpanel):,} species-level, {len(msy):,} segment-years")

    treat_vars = ["exchange_x_sqrt", "treatment_x_sqrt"]
    xvars = treat_vars + ["sqrt_bwe", "mean_sst"]

    # ==================================================================
    # PART 1: Main table (Occurrence / Total Abundance / Shannon)
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 1: Main table (sqrt BWE, exchange-era + treatment-era)")
    print("=" * 70)

    res_occ = run_ppml(mpanel, "occurence", xvars, fe_occ, CLUSTER, "Occ")
    res_abund = run_ppml(msy.dropna(subset=["total_abundance"]), "total_abundance", xvars, fe_py, CLUSTER, "Total Abundance")
    res_sha = run_ppml(msy.dropna(subset=["shannon"]), "shannon", xvars, fe_py, CLUSTER, "Shannon")

    # Build table
    oc = mpanel.dropna(subset=["occurence", "sqrt_bwe", "mean_sst"])
    ac = msy.dropna(subset=["total_abundance", "sqrt_bwe", "mean_sst"])
    sc = msy.dropna(subset=["shannon", "sqrt_bwe", "mean_sst"])

    mlines = []
    mlines.append(r"\begin{tabular}{l*{3}{c}}")
    mlines.append(r"\hline\hline")
    mlines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
    mlines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{Abundance}&\multicolumn{1}{c}{Shannon H$'$}\\")
    mlines.append(r"\hline")

    # CR3 macros (populated by Code/cluster_cr3.R; \providecommand fallbacks
    # in main2.tex preamble keep the paper compilable without the R step).
    cr3_macros_t1 = {
        ("exchange_x_sqrt", "Occ"):     r"\CRthreeOccExch",
        ("exchange_x_sqrt", "Abund"):   r"\CRthreeAbundExch",
        ("exchange_x_sqrt", "Shannon"): r"\CRthreeShannonExch",
        ("treatment_x_sqrt", "Occ"):     r"\CRthreeOccTreat",
        ("treatment_x_sqrt", "Abund"):   r"\CRthreeAbundTreat",
        ("treatment_x_sqrt", "Shannon"): r"\CRthreeShannonTreat",
    }
    for var, label in [
        ("exchange_x_sqrt", r"Exchange era (2012--15) $\times$ $\sqrt{BWE^{drift}}$"),
        ("treatment_x_sqrt", r"Treatment era (2016--19) $\times$ $\sqrt{BWE^{drift}}$"),
    ]:
        c1, s1 = fmt_cell(res_occ, var)
        c2, s2 = fmt_cell(res_abund, var)
        c3, s3 = fmt_cell(res_sha, var)
        mlines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        mlines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")
        m1 = cr3_macros_t1[(var, "Occ")]
        m2 = cr3_macros_t1[(var, "Abund")]
        m3 = cr3_macros_t1[(var, "Shannon")]
        mlines.append(
            r"\quad\textit{Jackknife SE}"
            f"      & [{m1}] & [{m2}] & [{m3}] \\\\")

    mlines.append(r"\addlinespace")
    mlines.append(f"Observations&{nobs(res_occ):>21s}&{nobs(res_abund):>21s}&{nobs(res_sha):>21s}\\\\")
    mlines.append(f"Mean dep.\\ var.&{oc['occurence'].mean():21.3f}&{ac['total_abundance'].mean():21.3f}&{sc['shannon'].mean():21.3f}\\\\")
    mlines.append(f"Clusters&{oc[CLUSTER].nunique():>21d}&{ac[CLUSTER].nunique():>21d}&{sc[CLUSTER].nunique():>21d}\\\\")
    mlines.append(r"\hline")
    mlines.append(r"Controls (SST, $\sqrt{BWE^{drift}}$ level)&    \cmark{}&    \cmark{}&    \cmark{}\\")
    mlines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    mlines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    mlines.append(r"Species FE            &    \cmark{}&            &            \\")
    mlines.append(r"\hline\hline")
    mlines.append(r"\end{tabular}")
    mlines.append(r"% PPML. Treatment: sqrt(BWE_drift) x era dummies.")
    mlines.append(r"% SE clustered at country x basin level; cluster-jackknife (CR3) SE in brackets.")
    mlines.append(r"% Control coefficients (SST, sqrt(BWE) level) reported in Appendix B, tab_controls_full.")

    (TAB / "tab_merged.tex").write_text("\n".join(mlines), encoding="utf-8")
    print(f"  Saved: tab_merged.tex")

    # ==================================================================
    # PART 1b: Counterfactual (Section 4.3)
    # Beheshti-Cunningham-Eilam style aggregate. For each post-2012 segment-
    # year, we take the observed total abundance and compute a counterfactual
    # in which the 2012 rule did not shift the BWE-drift relationship (i.e.
    # the era-interaction coefficients beta_exch and beta_treat are set to
    # zero, keeping the always-on beta_3 main effect). The difference is the
    # aggregate records attributable to the policy-induced shift.
    #
    # We report only this version (the direct Beheshti analogue). Zeroing
    # beta_3 in addition would mix in the reference-period relationship,
    # which is a distinct question the paper does not address here.
    #
    # CI: parametric bootstrap of the coefficient vector, B=2000 draws,
    # cluster-robust vcov from pyfixest (fallback to diagonal if unavailable).
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 1b: Counterfactual (abundance, Beheshti-style)")
    print("=" * 70)

    if res_abund is not None:
        # res_abund is a dict (run_ppml contract); the Fepois object is on "_fit".
        # All vcov/coef/se accesses go through fit_abund, never res_abund.
        fit_abund = res_abund["_fit"]
        ba = fit_abund.coef()
        b_exch = ba.get("exchange_x_sqrt", 0.0)
        b_treat = ba.get("treatment_x_sqrt", 0.0)

        # Observed y and post-2012 subset of the abundance estimation sample
        post = ac[ac["year"] >= 2012].copy()
        y_obs = post["total_abundance"].values.astype(float)
        sqb = post["sqrt_bwe"].values.astype(float)
        era_coef_pt = np.where(post["year"].values <= 2015, b_exch, b_treat)

        # Point estimate: counterfactual / observed = exp(-beta_era * sqrt_bwe)
        factor = np.exp(-era_coef_pt * sqb)
        total_obs = y_obs.sum()
        total_cf = (y_obs * factor).sum()
        excess = total_obs - total_cf
        pct = excess / total_obs * 100

        # Parametric bootstrap for CI. Grab the two-coefficient cluster-robust
        # vcov from pyfixest; fall back to diagonal marginal SEs if unavailable.
        try:
            vcov_full = fit_abund._vcov
            names = list(ba.index)
            idx = [names.index(n) for n in ["exchange_x_sqrt", "treatment_x_sqrt"]]
            vcov_sub = np.asarray(vcov_full)[np.ix_(idx, idx)]
        except (AttributeError, ValueError, KeyError, TypeError) as err:
            import warnings as _w
            _w.warn(
                f"fit_abund._vcov unavailable ({type(err).__name__}); "
                "falling back to diagonal SEs for bootstrap. This ignores the "
                "covariance between beta_exch and beta_treat and will usually "
                "OVERSTATE the counterfactual CI.",
                RuntimeWarning, stacklevel=1,
            )
            se = fit_abund.se()
            vcov_sub = np.diag([
                se.get("exchange_x_sqrt", 0.0) ** 2,
                se.get("treatment_x_sqrt", 0.0) ** 2,
            ])

        rng = np.random.default_rng(20260415)
        B = 2000
        draws = rng.multivariate_normal(
            mean=np.array([b_exch, b_treat]), cov=vcov_sub, size=B)
        excess_draws = np.empty(B)
        for b in range(B):
            be, bt = draws[b]
            ec_b = np.where(post["year"].values <= 2015, be, bt)
            f_b = np.exp(-ec_b * sqb)
            excess_draws[b] = total_obs - (y_obs * f_b).sum()
        ci_lo, ci_hi = np.percentile(excess_draws, [2.5, 97.5])
        pct_lo = ci_lo / total_obs * 100
        pct_hi = ci_hi / total_obs * 100

        print(f"  Post-2012 sample: {len(post)} segment-years, "
              f"total observed abundance = {total_obs:,.0f}")
        print(f"  Counterfactual excess = {excess:,.0f}  ({pct:.1f}%)")
        print(f"  95% CI: [{ci_lo:,.0f}, {ci_hi:,.0f}]  "
              f"([{pct_lo:.1f}%, {pct_hi:.1f}%])")

        # Save macros for main2.tex
        def _fmt_int(x):
            return f"{int(round(x)):,}".replace(",", "{,}")
        def _fmt_pct(x):
            return f"{x:.1f}"
        # Write with \renewcommand so the values overwrite the \providecommand
        # fallbacks defined in main2.tex preamble.
        macros = [
            r"% Auto-generated by 3_estimate.py - do not edit by hand",
            r"\renewcommand{\cfNSegYears}{" + f"{len(post)}" + "}",
            r"\renewcommand{\cfTotalObs}{" + _fmt_int(total_obs) + "}",
            r"\renewcommand{\cfExcess}{" + _fmt_int(excess) + "}",
            r"\renewcommand{\cfPct}{" + _fmt_pct(pct) + "}",
            r"\renewcommand{\cfCiLo}{" + _fmt_int(ci_lo) + "}",
            r"\renewcommand{\cfCiHi}{" + _fmt_int(ci_hi) + "}",
            r"\renewcommand{\cfPctLo}{" + _fmt_pct(pct_lo) + "}",
            r"\renewcommand{\cfPctHi}{" + _fmt_pct(pct_hi) + "}",
        ]
        (APPENDIX / "counterfactual_macros.tex").write_text(
            "\n".join(macros) + "\n", encoding="utf-8")
        print(f"  Saved: counterfactual_macros.tex")
    else:
        print("  Skipped: res_abund is None")

    # ==================================================================
    # PART 2: Composition table (Richness / Abundance / N common / Berger-Parker)
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 2: Composition table (4 indicators)")
    print("=" * 70)

    res_rich = run_ppml(msy.dropna(subset=["richness"]), "richness", xvars, fe_py, CLUSTER, "Richness")
    res_ncom = run_ppml(msy.dropna(subset=["n_common"]), "n_common", xvars, fe_py, CLUSTER, "N Common")
    res_bp = run_ols(msy.dropna(subset=["berger_parker"]), "berger_parker", xvars, fe_py, CLUSTER, "Berger-Parker")

    # CR3 macros populated by cluster_cr3.R (\providecommand fallbacks in main2).
    cr3_macros_t2 = {
        ("exchange_x_sqrt", "Rich"): r"\CRthreeRichExch",
        ("exchange_x_sqrt", "NCom"): r"\CRthreeNComExch",
        ("exchange_x_sqrt", "BP"):   r"\CRthreeBPExch",
        ("treatment_x_sqrt", "Rich"): r"\CRthreeRichTreat",
        ("treatment_x_sqrt", "NCom"): r"\CRthreeNComTreat",
        ("treatment_x_sqrt", "BP"):   r"\CRthreeBPTreat",
    }
    clines = []
    clines.append(r"\begin{tabular}{l*{3}{c}}")
    clines.append(r"\hline\hline")
    clines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
    clines.append(r"            &\multicolumn{1}{c}{Richness}&\multicolumn{1}{c}{N common}&\multicolumn{1}{c}{Berger-Parker}\\")
    clines.append(r"\hline")
    for var, label in [("exchange_x_sqrt", r"Exchange era (2012--15) $\times$ $\sqrt{BWE^{drift}}$"),
                        ("treatment_x_sqrt", r"Treatment era (2016--19) $\times$ $\sqrt{BWE^{drift}}$")]:
        c1, s1 = fmt_cell(res_rich, var)
        c2, s2 = fmt_cell(res_ncom, var)
        c3, s3 = fmt_cell(res_bp, var)
        clines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        clines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")
        m1 = cr3_macros_t2[(var, "Rich")]
        m2 = cr3_macros_t2[(var, "NCom")]
        m3 = cr3_macros_t2[(var, "BP")]
        clines.append(
            r"\quad\textit{Jackknife SE}"
            f"      & [{m1}] & [{m2}] & [{m3}] \\\\")
    clines.append(r"\addlinespace")
    clines.append(f"Observations&{nobs(res_rich):>21s}&{nobs(res_ncom):>21s}&{nobs(res_bp):>21s}\\\\")
    # Count clusters on the SAME dropna filter the regression uses
    # (previously only dropna'd on the outcome, missing mean_sst NaN rows;
    # that overcounted by 1 vs Table 1, matching a single SST-missing
    # segment-year in an otherwise unrepresented cluster).
    clines.append(
        f"Clusters&"
        f"{msy.dropna(subset=['richness','sqrt_bwe','mean_sst'])[CLUSTER].nunique():>21d}&"
        f"{msy.dropna(subset=['n_common','sqrt_bwe','mean_sst'])[CLUSTER].nunique():>21d}&"
        f"{msy.dropna(subset=['berger_parker','sqrt_bwe','mean_sst'])[CLUSTER].nunique():>21d}\\\\")
    clines.append(r"\hline")
    clines.append(r"Controls (SST, $\sqrt{BWE^{drift}}$ level)&    \cmark{}&    \cmark{}&    \cmark{}\\")
    clines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    clines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    clines.append(r"\hline\hline")
    clines.append(r"\end{tabular}")
    clines.append(r"% Richness, N common: PPML (counts). Berger-Parker: OLS (proportion).")
    clines.append(r"% N common = species with share >= 5%. Berger-Parker = max(p_i).")
    clines.append(r"% SE clustered at country x basin; cluster-jackknife (CR3) SE in brackets.")
    clines.append(r"% Control coefficients (SST, sqrt(BWE) level) reported in Appendix B, tab_controls_full.")

    (TAB / "tab_merged_composition.tex").write_text("\n".join(clines), encoding="utf-8")
    print(f"  Saved: tab_merged_composition.tex")

    # ==================================================================
    # PART 2b: Controls-only appendix table (SST, sqrt(BWE) level)
    # ==================================================================
    # Reports the control coefficients that were stripped from Tables 1 and 2
    # in the main text. Six columns matching the main-text outcomes.
    print("\n" + "=" * 70)
    print("PART 2b: Controls-only appendix table (tab_controls_full)")
    print("=" * 70)

    results_all = [res_occ, res_abund, res_sha, res_rich, res_ncom, res_bp]
    headers = ["Occurrence", "Abundance", "Shannon H$'$",
               "Richness", "N common", "Berger-Parker"]

    xlines = []
    xlines.append(r"\begin{tabular}{l*{6}{c}}")
    xlines.append(r"\hline\hline")
    xlines.append(
        r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}"
        r"&\multicolumn{1}{c}{(3)}&\multicolumn{1}{c}{(4)}"
        r"&\multicolumn{1}{c}{(5)}&\multicolumn{1}{c}{(6)}\\")
    xlines.append(
        "            "
        + "".join(f"&\\multicolumn{{1}}{{c}}{{{h}}}" for h in headers)
        + r"\\")
    xlines.append(r"\hline")
    for var, label in [("sqrt_bwe", r"$\sqrt{BWE^{drift}}$ (levels)"),
                        ("mean_sst", "Sea surface temp.")]:
        cells = [fmt_cell(r, var) for r in results_all]
        coef_row = label + "".join(f"&{c:>21s}" for c, _ in cells) + r"\\"
        se_row = "            " + "".join(f"&{s:>21s}" for _, s in cells) + r"\\"
        xlines.append(coef_row)
        xlines.append(se_row)
    xlines.append(r"\addlinespace")
    obs_cells = "".join(f"&{nobs(r):>21s}" for r in results_all)
    xlines.append(f"Observations{obs_cells}\\\\")
    xlines.append(r"\hline")
    # Era interactions, segment/year FE are present in every column; species FE
    # only in Column (1).
    xlines.append(
        r"Era $\times$ $\sqrt{BWE^{drift}}$"
        + "    &    \\cmark{}" * 6 + r"\\")
    xlines.append(r"Segment FE            " + "    &    \\cmark{}" * 6 + r"\\")
    xlines.append(r"Year FE               " + "    &    \\cmark{}" * 6 + r"\\")
    xlines.append(
        r"Species FE            "
        r"&    \cmark{}&            &            "
        r"&            &            &            \\")
    xlines.append(r"\hline\hline")
    xlines.append(r"\end{tabular}")
    xlines.append(r"% Control coefficients from Tables 1 and 2 of the main text.")
    xlines.append(r"% Six columns: Occ / Abundance / Shannon (Table 1), then Richness / N common / Berger-Parker (Table 2).")
    xlines.append(r"% SE clustered at country x basin level.")

    (APPENDIX / "tab_controls_full.tex").write_text("\n".join(xlines), encoding="utf-8")
    print(f"  Saved: tab_controls_full.tex")

    # ==================================================================
    # PART 3: Event study (3-panel, 2007-2019)
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 3: Event study (2007-2019)")
    print("=" * 70)

    for yr in ES_YEARS:
        mpanel[f"sqrt_bwe_x_{yr}"] = (mpanel["year"] == yr).astype(float) * mpanel["sqrt_bwe"]
        msy[f"sqrt_bwe_x_{yr}"] = (msy["year"] == yr).astype(float) * msy["sqrt_bwe"]
    year_vars = [f"sqrt_bwe_x_{yr}" for yr in ES_YEARS]
    xvars_es = ["sqrt_bwe", "mean_sst"] + year_vars

    def extract_es(result):
        rows = []
        for yr in ES_YEARS:
            key = f"sqrt_bwe_x_{yr}"
            if key in result:
                b, s = result[key]["coef"], result[key]["se"]
                rows.append({"year": yr, "coef": b, "ci_lo": b-1.96*s, "ci_hi": b+1.96*s})
        rows.append({"year": REF_YEAR, "coef": 0, "ci_lo": 0, "ci_hi": 0})
        return pd.DataFrame(rows).sort_values("year")

    res_es_occ = run_ppml(mpanel, "occurence", xvars_es, fe_occ, CLUSTER, "ES Occ")
    res_es_na = run_ppml(msy.dropna(subset=["new_arrivals"]), "new_arrivals", xvars_es, fe_py, CLUSTER, "ES NewArr")
    res_es_sha = run_ppml(msy.dropna(subset=["shannon"]), "shannon", xvars_es, fe_py, CLUSTER, "ES Shannon")

    es_occ = extract_es(res_es_occ) if res_es_occ else None
    es_na = extract_es(res_es_na) if res_es_na else None
    es_sha = extract_es(res_es_sha) if res_es_sha else None

    # Layout: 2 panels on top row, 1 panel centered on bottom row.
    # Use a 2x4 GridSpec so the bottom panel can span the middle two columns.
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.55)
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    ax3 = fig.add_subplot(gs[1, 1:3])

    for ax, es, title in [(ax1, es_occ, "Occurrence"),
                           (ax2, es_na, "New Arrivals"),
                           (ax3, es_sha, "Shannon H'")]:
        if es is not None:
            ax.errorbar(es["year"], es["coef"],
                        yerr=[es["coef"]-es["ci_lo"], es["ci_hi"]-es["coef"]],
                        fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(2011.5, color="red", linewidth=1.2, linestyle="--", alpha=0.9, label="BWMA 2012")
        ax.axvline(2015.5, color="#4d9221", linewidth=1.0, linestyle="--", alpha=0.7,
                   label="BWTS adoption")
        ax.set_xlabel("Year")
        ax.set_ylabel(r"Coefficient on $\sqrt{BWE^{drift}}$ $\times$ Year")
        ax.set_title(title)
        ax.set_xticks(ALL_YEARS)
        ax.tick_params(axis="x", rotation=45)
    ax3.legend(fontsize=8, loc="upper left")
    plt.savefig(FIG / "fig_es_merged.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: fig_es_merged.png (2 top + 1 centered)")

    # ==================================================================
    # PART 3a+: Event study for community composition indicators
    #           (richness / n_common PPML, berger-parker OLS)
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 3a+: Composition event study (Richness / N common / Berger-Parker)")
    print("=" * 70)

    res_es_rich = run_ppml(msy.dropna(subset=["richness"]), "richness",
                           xvars_es, fe_py, CLUSTER, "ES Richness")
    res_es_ncom = run_ppml(msy.dropna(subset=["n_common"]), "n_common",
                           xvars_es, fe_py, CLUSTER, "ES N common")
    res_es_bp = run_ols(msy.dropna(subset=["berger_parker"]), "berger_parker",
                         xvars_es, fe_py, CLUSTER, "ES Berger-Parker")

    es_rich = extract_es(res_es_rich) if res_es_rich else None
    es_ncom = extract_es(res_es_ncom) if res_es_ncom else None
    es_bp = extract_es(res_es_bp) if res_es_bp else None

    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.55)
    ax1c = fig.add_subplot(gs[0, 0:2])
    ax2c = fig.add_subplot(gs[0, 2:4])
    ax3c = fig.add_subplot(gs[1, 1:3])

    for ax, es, title in [(ax1c, es_rich, "Richness"),
                           (ax2c, es_ncom, "N common species"),
                           (ax3c, es_bp, "Berger-Parker dominance")]:
        if es is not None:
            ax.errorbar(es["year"], es["coef"],
                        yerr=[es["coef"]-es["ci_lo"], es["ci_hi"]-es["coef"]],
                        fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(2011.5, color="red", linewidth=1.2, linestyle="--", alpha=0.9, label="BWMA 2012")
        ax.axvline(2015.5, color="#4d9221", linewidth=1.0, linestyle="--", alpha=0.7,
                   label="BWTS adoption")
        ax.set_xlabel("Year")
        ax.set_ylabel(r"Coefficient on $\sqrt{BWE^{drift}}$ $\times$ Year")
        ax.set_title(title)
        ax.set_xticks(ALL_YEARS)
        ax.tick_params(axis="x", rotation=45)
    ax3c.legend(fontsize=8, loc="upper left")
    plt.savefig(FIG / "fig_es_composition.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: fig_es_composition.png (2 top + 1 centered)")

    # ==================================================================
    # PART 3b: BWE volume figure (Caribbean) + BWTS adoption figure (routes)
    # ==================================================================
    # fig_bwe_volumes: bars of annual Caribbean BWE volume (US arrivals)
    # fig_bwts_adoption: two-line BWTS adoption share for transit vs
    #                    non-transit routes, computed at the vessel-year level.
    print("\n" + "=" * 70)
    print("PART 3b: BWE volumes + BWTS adoption figures")
    print("=" * 70)

    nbic_path = ROOT / "Data" / "Raw" / "nbic_tank_level_ballast.csv"
    if nbic_path.exists():
        nbic = pd.read_csv(nbic_path, low_memory=False)
        nbic["BWE_MT"] = pd.to_numeric(nbic["BWE_MT"], errors="coerce").fillna(0)
        nbic["BWT_MT"] = pd.to_numeric(nbic["BWT_MT"], errors="coerce").fillna(0)
        nbic["BWE_Date"] = pd.to_datetime(nbic["BWE_Date"], errors="coerce")
        nbic["Arrival_Date"] = pd.to_datetime(nbic["Arrival_Date"], errors="coerce")
        nbic["year"] = nbic["BWE_Date"].dt.year
        # Fallback to Arrival_Date if BWE_Date is missing
        mask = nbic["year"].isna()
        nbic.loc[mask, "year"] = nbic.loc[mask, "Arrival_Date"].dt.year
        nbic["BWE_Lat"] = pd.to_numeric(nbic["BWE_Lat"], errors="coerce")
        nbic["BWE_Lon"] = pd.to_numeric(nbic["BWE_Lon"], errors="coerce")

        # Filter to US arrivals, 2007-2019
        nbic_us = nbic[(nbic["Arrival_Country"] == "US") & nbic["year"].between(2007, 2019)].copy()

        # ---------- fig_bwe_volumes: Caribbean BWE volume bars ----------
        carib = nbic_us[
            (nbic_us["BWE_Lat"].between(0, 35)) &
            (nbic_us["BWE_Lon"].between(-120, -55)) &
            (nbic_us["BWE_MT"] > 0)
        ]
        bwe_yr = carib.groupby("year")["BWE_MT"].sum() / 1e6  # millions MT

        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        color_bwe = "#2166ac"
        ax1.bar(bwe_yr.index, bwe_yr.values, color=color_bwe, alpha=0.8, width=0.7)
        ax1.set_xlabel("Year")
        ax1.set_ylabel("BWE volume in Caribbean (million MT)")
        ax1.set_xticks(range(2007, 2020))
        ax1.tick_params(axis="x", rotation=45)
        ax1.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
        ax1.axvline(2015.5, color="#4d9221", linewidth=1.0, linestyle="--", alpha=0.7)
        ax1.text(2011.7, bwe_yr.max() * 0.95, "2012\nregulation",
                 fontsize=8, color="red", alpha=0.8)
        ax1.text(2015.7, bwe_yr.max() * 0.95, "BWTS\nadoption",
                 fontsize=8, color="#4d9221", alpha=0.8)

        plt.tight_layout()
        plt.savefig(FIG / "fig_bwe_volumes.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: fig_bwe_volumes.png  "
              f"({bwe_yr[2007]:.1f}M -> {bwe_yr[2019]:.1f}M MT)")

        # ---------- fig_bwts_adoption: transit vs non-transit routes ----------
        # Classify each vessel by whether its historical BWE events happened
        # in the Caribbean/Pacific transit bbox. A vessel with >50% of its
        # BWE events inside the bbox is a "transit route" vessel; otherwise
        # it is "non-transit" (mostly Atlantic-Europe or Pacific-Asia routes).
        bwe_events = nbic_us[
            (nbic_us["BWE_MT"] > 0) &
            nbic_us["BWE_Lat"].notna() &
            nbic_us["BWE_Lon"].notna()
        ].copy()
        bwe_events["in_bbox"] = (
            bwe_events["BWE_Lat"].between(0, 35) &
            bwe_events["BWE_Lon"].between(-120, -55)
        ).astype(int)

        vessel_class = bwe_events.groupby("IMO_Number").agg(
            n_events=("in_bbox", "size"),
            n_in_bbox=("in_bbox", "sum"),
        )
        vessel_class["frac_bbox"] = vessel_class["n_in_bbox"] / vessel_class["n_events"]
        vessel_class["is_transit"] = vessel_class["frac_bbox"] > 0.5
        print(f"  Vessels classified: "
              f"{vessel_class['is_transit'].sum()} transit, "
              f"{(~vessel_class['is_transit']).sum()} non-transit")

        # Merge classification back to all tank events
        nbic_cls = nbic_us.merge(
            vessel_class[["is_transit"]],
            left_on="IMO_Number", right_index=True, how="inner"
        )

        # Per (vessel, year, route-class): does the vessel use BWTS?
        vessel_year = (
            nbic_cls.groupby(["IMO_Number", "year", "is_transit"])
            .agg(has_bwt=("BWT_MT", lambda x: (x > 0).any()))
            .reset_index()
        )

        # Annual adoption share per route class
        adopt_transit = (
            vessel_year[vessel_year["is_transit"]]
            .groupby("year")["has_bwt"].mean() * 100
        )
        adopt_nontransit = (
            vessel_year[~vessel_year["is_transit"]]
            .groupby("year")["has_bwt"].mean() * 100
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(adopt_transit.index, adopt_transit.values, "o-",
                color="#b2182b", linewidth=2, markersize=6,
                label="Transit routes (Caribbean / Pacific)")
        ax.plot(adopt_nontransit.index, adopt_nontransit.values, "s-",
                color="#2166ac", linewidth=2, markersize=6,
                label="Non-transit routes (Atlantic / Asia-Pacific)")
        ax.set_xlabel("Year")
        ax.set_ylabel("Share of vessels with BWTS use (%)")
        ax.set_xticks(range(2007, 2020))
        ax.tick_params(axis="x", rotation=45)
        ax.axvline(2011.5, color="red", linewidth=1.2, linestyle="--", alpha=0.9)
        ax.axvline(2015.5, color="#4d9221", linewidth=1.0, linestyle="--", alpha=0.7)
        ymax = max(adopt_transit.max(), adopt_nontransit.max()) * 1.15
        ax.set_ylim(0, max(ymax, 5))
        ax.text(2011.7, ymax * 0.9, "2012\nregulation",
                fontsize=8, color="red", alpha=0.8)
        ax.text(2015.7, ymax * 0.9, "BWTS\nadoption",
                fontsize=8, color="#4d9221", alpha=0.8)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(FIG / "fig_bwts_adoption.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: fig_bwts_adoption.png  "
              f"(transit 2019: {adopt_transit.get(2019, np.nan):.1f}%, "
              f"non-transit 2019: {adopt_nontransit.get(2019, np.nan):.1f}%)")
    else:
        print(f"  Skipped: {nbic_path.name} not found")

    # ==================================================================
    # PART 4: Robustness — all on 2007-2019 with merged sqrt(BWE) spec
    # ==================================================================
    print("\n" + "=" * 70)
    print("PART 4: Robustness tables (2007-2019, sqrt BWE era interactions)")
    print("=" * 70)

    # --- 4a. Lagrangian vs Naive (inner-join to ensure identical samples) ---
    print("\n--- Lagrangian vs Naive ---")
    bwe_file = PROCESSED / "D1_segment_BWE.csv"
    if bwe_file.exists():
        bwe_seg = pd.read_csv(bwe_file)
        bwe_seg["segment_id"] = bwe_seg["segment_id"].astype(str)

        # If unified panel already has bwe_naive_300km, don't double-merge.
        if "bwe_naive_300km" in mpanel.columns:
            mpanel_naive = mpanel.dropna(subset=["bwe_naive_300km"]).copy()
        else:
            naive_cols = bwe_seg[["segment_id", "year", "bwe_naive_300km"]].copy()
            mpanel_naive = mpanel.merge(naive_cols, on=["segment_id", "year"], how="inner")

        n_before = len(mpanel)
        n_after = len(mpanel_naive)
        print(f"  Lagrangian vs naive sample: {n_before:,} -> {n_after:,} rows "
              f"({100*n_after/n_before:.1f}% retained)")

        mpanel_naive["sqrt_bwe_naive"] = np.sqrt(mpanel_naive["bwe_naive_300km"].clip(lower=0))
        mpanel_naive["exchange_x_sqrt_naive"] = mpanel_naive["exchange_era"] * mpanel_naive["sqrt_bwe_naive"]
        mpanel_naive["treatment_x_sqrt_naive"] = mpanel_naive["treatment_era"] * mpanel_naive["sqrt_bwe_naive"]

        # Run BOTH Lagrangian and naive on the exact same sample (mpanel_naive)
        xvars_lag_same = ["exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe", "mean_sst"]
        xvars_naive = ["exchange_x_sqrt_naive", "treatment_x_sqrt_naive", "sqrt_bwe_naive", "mean_sst"]

        res_lag_same = run_ppml(mpanel_naive, "occurence", xvars_lag_same, fe_occ, CLUSTER, "Lagrangian (naive sample)")
        res_naive    = run_ppml(mpanel_naive, "occurence", xvars_naive,    fe_occ, CLUSTER, "Naive 300km")

        lines = []
        lines.append(r"\begin{tabular}{l*{2}{c}}")
        lines.append(r"\hline\hline")
        lines.append(r" & (1) Lagrangian & (2) Naive 300km \\")
        lines.append(r"\hline")
        for var_lag, var_na, label in [
            ("exchange_x_sqrt", "exchange_x_sqrt_naive", r"Exchange era (2012--15) $\times$ $\sqrt{BWE}$"),
            ("treatment_x_sqrt", "treatment_x_sqrt_naive", r"Treatment era (2016--19) $\times$ $\sqrt{BWE}$"),
        ]:
            c1, s1 = fmt_cell(res_lag_same, var_lag)
            c2, s2 = fmt_cell(res_naive, var_na)
            lines.append(f"{label} & {c1} & {c2} \\\\")
            lines.append(f" & {s1} & {s2} \\\\")
        lines.append(r"\addlinespace")
        lines.append(f"Observations & {nobs(res_lag_same)} & {nobs(res_naive)} \\\\")
        # Clusters row for parallel structure with Tables 1-2
        lines.append(
            f"Clusters (country $\\times$ basin) & "
            f"{mpanel_naive[CLUSTER].nunique()} & {mpanel_naive[CLUSTER].nunique()} \\\\")
        lines.append(r"\hline")
        lines.append(r"Segment FE & \cmark{} & \cmark{} \\")
        lines.append(r"Year FE & \cmark{} & \cmark{} \\")
        lines.append(r"Species FE & \cmark{} & \cmark{} \\")
        lines.append(r"\hline\hline")
        lines.append(r"\end{tabular}")
        (APPENDIX / "tab_lagrangian_naive.tex").write_text("\n".join(lines), encoding="utf-8")
        print(f"  Saved: tab_lagrangian_naive.tex")
    else:
        print(f"  Skipped: {bwe_file.name} not found")

    # --- 4b. LOO Occurrence (drop each country, re-fit main spec) ---
    print("\n--- LOO Occurrence ---")
    top_countries = mpanel.groupby("iso3").size().sort_values(ascending=False).head(10).index.tolist()

    lines = []
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Dropped & Obs.\ dropped & Exchange $\hat{\beta}$ & (SE) & Treatment $\hat{\beta}$ & (SE) \\")
    lines.append(r"\hline")
    c_ex, s_ex = fmt_cell(res_occ, "exchange_x_sqrt")
    c_tr, s_tr = fmt_cell(res_occ, "treatment_x_sqrt")
    lines.append(f"\\textit{{Full sample}} & --- & {c_ex} & {s_ex} & {c_tr} & {s_tr} \\\\")
    lines.append(r"\hline")
    for c in top_countries:
        sub = mpanel[mpanel["iso3"] != c].copy()
        n_dropped = len(mpanel[mpanel["iso3"] == c])
        res = run_ppml(sub, "occurence", xvars, fe_occ, CLUSTER, f"LOO Occ drop {c}")
        if res and "exchange_x_sqrt" in res:
            c1, s1 = fmt_cell(res, "exchange_x_sqrt")
            c2, s2 = fmt_cell(res, "treatment_x_sqrt")
            lines.append(f"{c} & {n_dropped:,} & {c1} & {s1} & {c2} & {s2} \\\\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    (APPENDIX / "tab_loo_occurrence.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: tab_loo_occurrence.tex")

    # --- 4c. LOO Shannon ---
    print("\n--- LOO Shannon ---")
    sha_data = msy.dropna(subset=["shannon"]).copy()
    top_sy = sha_data.groupby("iso3").size().sort_values(ascending=False).head(10).index.tolist()

    lines = []
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\hline\hline")
    lines.append(r"Dropped & Obs.\ dropped & Exchange $\hat{\beta}$ & (SE) & Treatment $\hat{\beta}$ & (SE) \\")
    lines.append(r"\hline")
    c_ex, s_ex = fmt_cell(res_sha, "exchange_x_sqrt")
    c_tr, s_tr = fmt_cell(res_sha, "treatment_x_sqrt")
    lines.append(f"\\textit{{Full sample}} & --- & {c_ex} & {s_ex} & {c_tr} & {s_tr} \\\\")
    lines.append(r"\hline")
    for c in top_sy:
        sub = sha_data[sha_data["iso3"] != c].copy()
        n_dropped = len(sha_data[sha_data["iso3"] == c])
        res = run_ppml(sub, "shannon", xvars, fe_py, CLUSTER, f"LOO Sha drop {c}")
        if res and "exchange_x_sqrt" in res:
            c1, s1 = fmt_cell(res, "exchange_x_sqrt")
            c2, s2 = fmt_cell(res, "treatment_x_sqrt")
            lines.append(f"{c} & {n_dropped:,} & {c1} & {s1} & {c2} & {s2} \\\\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    (APPENDIX / "tab_loo_shannon.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: tab_loo_shannon.tex")

    # --- 4d. No-port and port interaction ---
    print("\n--- No-port subsample and interaction ---")
    mpanel["exchange_x_sqrt_x_port"] = mpanel["exchange_x_sqrt"] * mpanel["has_port"]
    mpanel["treatment_x_sqrt_x_port"] = mpanel["treatment_x_sqrt"] * mpanel["has_port"]
    mpanel["sqrt_bwe_x_port"] = mpanel["sqrt_bwe"] * mpanel["has_port"]
    xvars_inter = xvars + ["exchange_x_sqrt_x_port", "treatment_x_sqrt_x_port", "sqrt_bwe_x_port"]
    res_inter = run_ppml(mpanel, "occurence", xvars_inter, fe_occ, CLUSTER, "Port interaction")

    mpanel_np = mpanel[mpanel["has_port"] == 0].copy()
    res_np = run_ppml(mpanel_np, "occurence", xvars, fe_occ, CLUSTER, "No-port")

    lines = []
    lines.append(r"\begin{tabular}{l*{2}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r" & (1) Interaction & (2) No-Port \\")
    lines.append(r"\hline")
    for var, label in [
        ("exchange_x_sqrt", r"Exchange era (2012--15) $\times$ $\sqrt{BWE^{drift}}$"),
        ("treatment_x_sqrt", r"Treatment era (2016--19) $\times$ $\sqrt{BWE^{drift}}$"),
    ]:
        c1, s1 = fmt_cell(res_inter, var)
        c2, s2 = fmt_cell(res_np, var)
        lines.append(f"{label} & {c1} & {c2} \\\\")
        lines.append(f" & {s1} & {s2} \\\\")
    if res_inter and "exchange_x_sqrt_x_port" in res_inter:
        c1, s1 = fmt_cell(res_inter, "exchange_x_sqrt_x_port")
        lines.append(f"$\\quad\\times$ has\\_port (Exchange) & {c1} & \\\\")
        lines.append(f" & {s1} & \\\\")
    if res_inter and "treatment_x_sqrt_x_port" in res_inter:
        c1, s1 = fmt_cell(res_inter, "treatment_x_sqrt_x_port")
        lines.append(f"$\\quad\\times$ has\\_port (Treatment) & {c1} & \\\\")
        lines.append(f" & {s1} & \\\\")
    lines.append(r"\addlinespace")
    lines.append(f"Observations & {nobs(res_inter)} & {nobs(res_np)} \\\\")
    lines.append(
        f"Clusters (country $\\times$ basin) & "
        f"{mpanel[CLUSTER].nunique()} & {mpanel_np[CLUSTER].nunique()} \\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE & \cmark{} & \cmark{} \\")
    lines.append(r"Year FE & \cmark{} & \cmark{} \\")
    lines.append(r"Species FE & \cmark{} & \cmark{} \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    (APPENDIX / "tab_D1_noport.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: tab_D1_noport.tex")

    # --- 4e. Monitoring control (Occurrence / Abundance / Shannon + log_n_native) ---
    # log_n_native comes from the balanced panel; merge at runtime
    print("\n--- Monitoring control: Occurrence / Abundance / Shannon ---")
    bal_for_monitor = PROCESSED / "D1_segment_balanced.csv"
    have_monitor = False
    if "log_n_native" in mpanel.columns:
        log_nn_occ = mpanel[["segment_id", "year", "log_n_native"]].drop_duplicates()
        log_nn_sy = mpanel.groupby(["segment_id", "year"])["log_n_native"].first().reset_index()
        have_monitor = True
    elif bal_for_monitor.exists():
        dfb_mon = pd.read_csv(bal_for_monitor)
        if "log_n_native" in dfb_mon.columns:
            dfb_mon["segment_id"] = dfb_mon["segment_id"].astype(str)
            log_nn_sy = dfb_mon[["segment_id", "year", "log_n_native"]].drop_duplicates()
            log_nn_sy["log_n_native"] = pd.to_numeric(log_nn_sy["log_n_native"], errors="coerce")
            log_nn_occ = log_nn_sy
            have_monitor = True

    if have_monitor:
        # Occurrence panel with monitoring control
        mpanel_mon = mpanel.merge(log_nn_occ, on=["segment_id", "year"],
                                   how="left", suffixes=("", "_dup"))
        if "log_n_native_dup" in mpanel_mon.columns:
            mpanel_mon["log_n_native"] = mpanel_mon["log_n_native"].fillna(mpanel_mon["log_n_native_dup"])
            mpanel_mon = mpanel_mon.drop(columns=["log_n_native_dup"])
        mpanel_mon["log_n_native"] = mpanel_mon["log_n_native"].fillna(0)

        # Segment-year panel with monitoring control
        msy_mon = msy.merge(log_nn_sy, on=["segment_id", "year"], how="left")
        msy_mon["log_n_native"] = msy_mon["log_n_native"].fillna(0)

        xvars_mon = xvars + ["log_n_native"]

        res_occ_mon = run_ppml(mpanel_mon.dropna(subset=["occurence"]),
                                "occurence", xvars_mon, fe_occ, CLUSTER,
                                "Occ + monitoring")
        res_ab_mon = run_ppml(msy_mon.dropna(subset=["total_abundance"]),
                               "total_abundance", xvars_mon, fe_py, CLUSTER,
                               "Abundance + monitoring")
        res_sha_mon = run_ppml(msy_mon.dropna(subset=["shannon"]),
                                "shannon", xvars_mon, fe_py, CLUSTER,
                                "Shannon + monitoring")

        mlines = []
        mlines.append(r"\begin{tabular}{l*{3}{c}}")
        mlines.append(r"\hline\hline")
        mlines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
        mlines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{Abundance}&\multicolumn{1}{c}{Shannon H$'$}\\")
        mlines.append(r"\hline")
        for var, label in [
            ("exchange_x_sqrt", r"Exchange era (2012--15) $\times$ $\sqrt{BWE^{drift}}$"),
            ("treatment_x_sqrt", r"Treatment era (2016--19) $\times$ $\sqrt{BWE^{drift}}$"),
            ("sqrt_bwe", r"$\sqrt{BWE^{drift}}$ (levels)"),
            ("mean_sst", "Sea surface temp."),
            ("log_n_native", r"$\log(n^{native})$"),
        ]:
            c1, s1 = fmt_cell(res_occ_mon, var)
            c2, s2 = fmt_cell(res_ab_mon, var)
            c3, s3 = fmt_cell(res_sha_mon, var)
            mlines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
            mlines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")
        mlines.append(r"\addlinespace")
        mlines.append(f"Observations&{nobs(res_occ_mon):>21s}&{nobs(res_ab_mon):>21s}&{nobs(res_sha_mon):>21s}\\\\")
        mlines.append(
            f"Clusters (country $\\times$ basin)&"
            f"{mpanel_mon.dropna(subset=['occurence','sqrt_bwe','mean_sst','log_n_native'])[CLUSTER].nunique():>21d}&"
            f"{msy_mon.dropna(subset=['total_abundance','sqrt_bwe','mean_sst','log_n_native'])[CLUSTER].nunique():>21d}&"
            f"{msy_mon.dropna(subset=['shannon','sqrt_bwe','mean_sst','log_n_native'])[CLUSTER].nunique():>21d}\\\\")
        mlines.append(r"\hline")
        mlines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
        mlines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
        mlines.append(r"Species FE            &    \cmark{}&            &            \\")
        mlines.append(r"\hline\hline")
        mlines.append(r"\end{tabular}")
        (APPENDIX / "tab_D1_monitoring.tex").write_text("\n".join(mlines), encoding="utf-8")
        print(f"  Saved: tab_D1_monitoring.tex (3 cols)")
    else:
        print("  Skipped: log_n_native not in unified panel")

    # --- 4f. Falsification: does treatment predict monitoring (n_native)? ---
    print("\n--- Falsification (treatment predicts n_native?) ---")
    bal_path = PROCESSED / "D1_segment_balanced.csv"
    if bal_path.exists():
        dfb = pd.read_csv(bal_path)
        for col in ["n_native", "bwe_drift", "mean_sst"]:
            if col in dfb.columns:
                dfb[col] = pd.to_numeric(dfb[col], errors="coerce")
        dfb["segment_id"] = dfb["segment_id"].astype(str)

        # Build era interactions on balanced panel
        dfb["exchange_era"] = ((dfb["year"] >= 2012) & (dfb["year"] <= 2015)).astype(int)
        dfb["treatment_era"] = (dfb["year"] >= 2016).astype(int)
        dfb["sqrt_bwe"] = np.sqrt(dfb["bwe_drift"].clip(lower=0))
        dfb["exchange_x_sqrt"] = dfb["exchange_era"] * dfb["sqrt_bwe"]
        dfb["treatment_x_sqrt"] = dfb["treatment_era"] * dfb["sqrt_bwe"]

        xvars_fals = ["exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe"]
        res_fals = run_ppml(dfb, "n_native", xvars_fals, fe_py, CLUSTER, "Falsification")
        if res_fals and "exchange_x_sqrt" in res_fals:
            p_ex = res_fals["exchange_x_sqrt"]["pval"]
            p_tr = res_fals["treatment_x_sqrt"]["pval"]
            b_ex = res_fals["exchange_x_sqrt"]["coef"]
            b_tr = res_fals["treatment_x_sqrt"]["coef"]
            verdict = "PASS" if (p_ex > 0.10 and p_tr > 0.10) else "WARNING"
            print(f"  Exchange era: beta={b_ex:+.4f}, p={p_ex:.3f}")
            print(f"  Treatment era: beta={b_tr:+.4f}, p={p_tr:.3f}  ({verdict})")

            # Save falsification p-values to macro file for main2.tex
            # Use \renewcommand to override placeholders declared in main2.tex preamble
            macro_text = "\n".join([
                r"% Auto-generated by 3_estimate.py - do not edit by hand",
                r"\renewcommand{\falsExchCoef}{" + f"{b_ex:+.4f}" + "}",
                r"\renewcommand{\falsExchP}{"    + f"{p_ex:.3f}"  + "}",
                r"\renewcommand{\falsTreatCoef}{" + f"{b_tr:+.4f}" + "}",
                r"\renewcommand{\falsTreatP}{"    + f"{p_tr:.3f}"  + "}",
                "",
            ])
            (APPENDIX / "falsification_macros.tex").write_text(macro_text, encoding="utf-8")
            print(f"  Saved: falsification_macros.tex")
    else:
        print(f"  Skipped: {bal_path.name} not found")

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  3_estimate.py complete in {elapsed/60:.1f} minutes")
    print(f"{'=' * 70}")
