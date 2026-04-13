"""
6_lagrangian_sensitivity.py
===========================
Sensitivity analysis: re-run particle tracking with alternative advection
horizons (30, 90 days) and re-estimate the Shannon PPML to check robustness.

Produces:
  Output/Appendix/tab_lagrangian_sensitivity.tex

Usage:
  python Code/6_lagrangian_sensitivity.py
  (runs sequentially: 30-day simulation → estimation, then 90-day → estimation)

Runtime: ~7 hours (2 × ~3.5h particle simulation)
"""

import subprocess
import sys
import time
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "Code"
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX = ROOT / "Output" / "Appendix"
PYTHON = sys.executable

sys.path.insert(0, str(CODE))


def run_particle_tracking(advection_days, kh=50):
    """Run particle tracking with given parameters."""
    print(f"\n{'=' * 72}")
    print(f"  Particle tracking: {advection_days} days, K_h={kh}")
    print(f"{'=' * 72}")
    t0 = time.time()
    result = subprocess.run(
        [PYTHON, str(CODE / "4_particle_tracking.py"),
         "--segment-km", "25",
         "--advection-days", str(advection_days),
         "--diffusion-kh", str(kh)],
        cwd=str(ROOT),
    )
    elapsed = (time.time() - t0) / 60
    print(f"  Done ({elapsed:.1f} min)")
    if result.returncode != 0:
        print(f"  FAILED")
        return None
    return True


def estimate_shannon(advection_days, kh=50):
    """Re-estimate Shannon PPML using the alternative BWE_drift."""
    # The particle tracking with non-default params saves to
    # D1_segment_data.csv (overwrites). We read and estimate here.
    import pyfixest as pf

    df = pd.read_csv(PROCESSED / "D1_segment_data.csv")
    for col in ["occurence", "bwe_drift", "mean_sst", "policy_x_bwe_drift",
                "shannon", "new_arrivals"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["segment_id"] = df["segment_id"].astype(str)

    treat_var = "policy_x_bwe_drift"

    # Shannon (segment-year level)
    agg = {"shannon": "first", "bwe_drift": "first",
           "policy_x_bwe_drift": "first", "mean_sst": "mean",
           "iso3": "first"}
    df_sy = df.groupby(["segment_id", "year"]).agg(agg).reset_index()
    sha = df_sy.dropna(subset=["shannon", treat_var, "bwe_drift", "mean_sst"])

    xvars = [treat_var, "bwe_drift", "mean_sst"]
    try:
        m = pf.fepois(f"shannon ~ {' + '.join(xvars)} | segment_id + year",
                      data=sha, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        coef = m.coef()[treat_var]
        se = m.se()[treat_var]
        pval = m.pvalue()[treat_var]
        n = m._N
        n_clusters = sha["iso3"].nunique()
        print(f"  Shannon: coef={coef:.4f} (SE={se:.4f}), p={pval:.4f}, "
              f"N={n}, clusters={n_clusters}")
        return {"coef": coef, "se": se, "pval": pval, "n": n,
                "clusters": n_clusters}
    except Exception as e:
        print(f"  Shannon estimation failed: {e}")
        return None


def estimate_occurrence(advection_days, kh=50):
    """Re-estimate Occurrence PPML using the alternative BWE_drift."""
    import pyfixest as pf

    df = pd.read_csv(PROCESSED / "D1_segment_data.csv")
    for col in ["occurence", "bwe_drift", "mean_sst", "policy_x_bwe_drift"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["segment_id"] = df["segment_id"].astype(str)
    df["species"] = df["species"].astype(str)

    treat_var = "policy_x_bwe_drift"
    xvars = [treat_var, "bwe_drift", "mean_sst"]
    try:
        m = pf.fepois(f"occurence ~ {' + '.join(xvars)} | segment_id + year + species",
                      data=df, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        coef = m.coef()[treat_var]
        se = m.se()[treat_var]
        pval = m.pvalue()[treat_var]
        n = m._N
        print(f"  Occurrence: coef={coef:.4f} (SE={se:.4f}), p={pval:.4f}, N={n}")
        return {"coef": coef, "se": se, "pval": pval, "n": n}
    except Exception as e:
        print(f"  Occurrence estimation failed: {e}")
        return None


def stars(p):
    if p < 0.01: return r"\sym{***}"
    if p < 0.05: return r"\sym{**}"
    if p < 0.10: return r"\sym{*}"
    return ""


if __name__ == "__main__":
    # Save baseline data before overwriting
    baseline_data = PROCESSED / "D1_segment_data.csv"
    baseline_bak = PROCESSED / "D1_segment_data_baseline.csv"
    if baseline_data.exists() and not baseline_bak.exists():
        import shutil
        shutil.copy2(baseline_data, baseline_bak)
        print(f"  Backed up baseline data to {baseline_bak.name}")

    # Also back up balanced panel
    bal_data = PROCESSED / "D1_segment_balanced.csv"
    bal_bak = PROCESSED / "D1_segment_balanced_baseline.csv"
    if bal_data.exists() and not bal_bak.exists():
        import shutil
        shutil.copy2(bal_data, bal_bak)

    configs = [
        (30, 50, "30 days"),
        (90, 50, "90 days"),
    ]

    results = []

    for advection_days, kh, label in configs:
        ok = run_particle_tracking(advection_days, kh)
        if ok:
            res_sha = estimate_shannon(advection_days, kh)
            res_occ = estimate_occurrence(advection_days, kh)
            results.append({
                "label": label,
                "advection": advection_days,
                "kh": kh,
                "shannon": res_sha,
                "occurrence": res_occ,
            })

    # Restore baseline data
    import shutil
    if baseline_bak.exists():
        shutil.copy2(baseline_bak, baseline_data)
        print(f"\n  Restored baseline data from {baseline_bak.name}")
    if bal_bak.exists():
        shutil.copy2(bal_bak, bal_data)

    # Build sensitivity table
    print(f"\n{'=' * 72}")
    print("  Sensitivity results")
    print(f"{'=' * 72}")

    lines = []
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\hline\hline")
    lines.append(r" & Advection & Shannon H$'$ & Occurrence \\")
    lines.append(r" & (days) & $\hat{\beta}$ (SE) & $\hat{\beta}$ (SE) \\")
    lines.append(r"\hline")

    # Baseline row — UPDATE MANUALLY after re-running 5_segment_estimation.py
    # Read current values from tab_D1_segments.tex (Columns 1 and 3).
    lines.append(r"Baseline & 60 & 0.0082\sym{***} & 0.0102 \\")
    lines.append(r" & & (0.0009) & (0.0087) \\")
    lines.append("[0.5em]")

    for r in results:
        sha = r["shannon"]
        occ = r["occurrence"]
        sha_str = f"{sha['coef']:.4f}{stars(sha['pval'])}" if sha else "--"
        sha_se = f"({sha['se']:.4f})" if sha else ""
        occ_str = f"{occ['coef']:.4f}{stars(occ['pval'])}" if occ else "--"
        occ_se = f"({occ['se']:.4f})" if occ else ""
        lines.append(f"  & {r['advection']} & {sha_str} & {occ_str} \\\\")
        lines.append(f" & & {sha_se} & {occ_se} \\\\")

    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "tab_lagrangian_sensitivity.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"  Saved: tab_lagrangian_sensitivity.tex")

    for r in results:
        sha = r["shannon"]
        occ = r["occurrence"]
        print(f"  {r['label']}: Shannon={sha['coef']:.4f} (p={sha['pval']:.4f}), "
              f"Occ={occ['coef']:.4f} (p={occ['pval']:.4f})"
              if sha and occ else f"  {r['label']}: FAILED")
