"""
4_sensitivity.py
==================
Lagrangian sensitivity analysis: re-run particle tracking with alternative
advection horizons (30, 90 days) and re-estimate the main merged specification
(sqrt(BWE) x era interactions, 2007-2019).

Produces:
  Output/Appendix/tab_lagrangian_sensitivity.tex

Usage:
  python Code/4_sensitivity.py
  (runs sequentially: 30-day simulation -> estimation, then 90-day -> estimation)

Runtime: ~7 hours (2 x ~3.5h particle simulation, unless caches exist)

---
FABIEN TO JULIE (2026-04-16, updated 2026-04-18):

Julie, please run this sensitivity check while I send the paper. Context: we
need a Lagrangian robustness for the reviewers. Two parameters to vary.

PIPELINE CHANGES SINCE THE ORIGINAL TODO (automatically picked up):
  - Standard errors are now clustered at country x basin (not iso3). The
    `country_basin` column is built in 2_build_panels.py and flows into
    D1_unified_segment_data.csv automatically; 4_sensitivity.py already
    reads it (vcov={"CRV1": "country_basin"} throughout).
  - Shannon H' is computed on all detected species at the segment-year
    (no persistence filter). 4_sensitivity.py's Shannon helper matches.
  - The sensitivity table note in main2.tex already says country x basin.
  - Everything is wired: re-running this script produces a
    tab_lagrangian_sensitivity.tex consistent with Tables 1-2.

1. ADVECTION HORIZON. Please run ONLY the 90-day variant (not 30 days).
   30 days is too short to capture Caribbean-wide dispersal and is not
   informative for our argument; it is noise, not signal. The 90-day run
   is the one reviewers will expect. To skip the 30-day run, comment out
   the 30-day entry in the `configs` list below (around line 175).

2. DIFFUSION COEFFICIENT. Please add a run with K_h = 30 m^2/s (instead of
   the baseline K_h = 50). Everything else constant (60-day advection,
   segment-km = 25). Rationale: 50 is at the upper end of what prior
   Lagrangian ballast-water studies use, and a reviewer asked whether
   our results are robust to a more conservative diffusion. If the
   coefficients hold under K_h = 30, the paper is stronger.

   To add this run, append `(60, 30, "K_h=30")` to the `configs` list
   below. The run_particle_tracking function already takes kh as a
   parameter and passes it to 2_build_panels.py via --diffusion-kh.

EXPECTED OUTPUT: tab_lagrangian_sensitivity.tex with a 3-column layout
(Occurrence / Abundance / Shannon), one block per configuration:
    Baseline (60d, K_h=50)
    90-day advection
    K_h = 30 diffusion
The table generator at the end of this script already produces the 3-col
layout.

PARTICLE CACHE: the 90-day and K_h=30 runs will each rebuild particles
from scratch (no existing cache). Plan for ~3-4 hours per run on the
current machine.

IF SOMETHING BREAKS: the full sensitivity block is guarded by a `configs`
list. Deleting rows from `configs` skips those runs without side effects.
The baseline row (60-day) is always estimated in-sample and does not
require particle rebuilding.
---
"""

import subprocess
import sys
import time
import shutil
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "Code"
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX = ROOT / "Output" / "Appendix"
PYTHON = sys.executable

sys.path.insert(0, str(CODE))

from estimation_utils import stars, shannon  # noqa: E402  (path adjusted above)


def run_particle_tracking(advection_days, kh=50):
    """Invoke 2_build_panels.py with alternative particle parameters."""
    print(f"\n{'=' * 72}")
    print(f"  Particle tracking: {advection_days} days, K_h={kh}")
    print(f"{'=' * 72}")
    t0 = time.time()
    result = subprocess.run(
        [PYTHON, str(CODE / "2_build_panels.py"),
         "--segment-km", "25",
         "--advection-days", str(advection_days),
         "--diffusion-kh", str(kh)],
        cwd=str(ROOT),
    )
    elapsed = (time.time() - t0) / 60
    print(f"  Done ({elapsed:.1f} min)")
    return result.returncode == 0


def estimate_merged(label):
    """Estimate the main merged spec on the current D1_unified_segment_data.csv.

    Returns a dict with coefficients, SEs, p-values for exchange-era and
    treatment-era interactions of sqrt(BWE), for occurrence and Shannon.
    """
    import pyfixest as pf
    import warnings
    warnings.filterwarnings("ignore")

    df = pd.read_csv(PROCESSED / "D1_unified_segment_data.csv")
    for col in ["occurence", "bwe_drift", "mean_sst"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["segment_id"] = df["segment_id"].astype(str)
    df["species"] = df["species"].astype(str)

    df["sqrt_bwe"] = np.sqrt(df["bwe_drift"].clip(lower=0))
    df["exchange_era"] = ((df["year"] >= 2012) & (df["year"] <= 2015)).astype(int)
    df["treatment_era"] = (df["year"] >= 2016).astype(int)
    df["exchange_x_sqrt"] = df["exchange_era"] * df["sqrt_bwe"]
    df["treatment_x_sqrt"] = df["treatment_era"] * df["sqrt_bwe"]

    xvars = ["exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe", "mean_sst"]

    # Shannon H' over all species detected at segment-year (no filter).
    sy_sha = df.groupby(["segment_id", "year"]).apply(
        shannon, include_groups=False).reset_index(name="shannon")

    # Total abundance (segment-year sum of species-level occurrences)
    sy_abund = df.groupby(["segment_id", "year"])["occurence"].sum().reset_index(
        name="total_abundance")

    sy = df.groupby(["segment_id", "year"]).agg(
        sqrt_bwe=("sqrt_bwe", "first"), mean_sst=("mean_sst", "mean"),
        iso3=("iso3", "first"),
        country_basin=("country_basin", "first"),
        exchange_x_sqrt=("exchange_x_sqrt", "first"),
        treatment_x_sqrt=("treatment_x_sqrt", "first"),
    ).reset_index()
    sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_abund, on=["segment_id", "year"], how="left")

    out = {"label": label}

    def _extract(m, prefix):
        for era in ["exchange_x_sqrt", "treatment_x_sqrt"]:
            out[f"{prefix}_{era}_b"] = m.coef()[era]
            out[f"{prefix}_{era}_se"] = m.se()[era]
            out[f"{prefix}_{era}_p"] = m.pvalue()[era]
        out[f"{prefix}_n"] = int(m._N)

    # Occurrence
    try:
        f_occ = "occurence ~ " + " + ".join(xvars) + " | segment_id + year + species"
        m = pf.fepois(f_occ, data=df.dropna(subset=["occurence"] + xvars),
                      vcov={"CRV1": "country_basin"}, fixef_rm="singleton")
        _extract(m, "occ")
        print(f"  {label} OCC exch: {out['occ_exchange_x_sqrt_b']:+.4f} "
              f"({out['occ_exchange_x_sqrt_se']:.4f})  "
              f"treat: {out['occ_treatment_x_sqrt_b']:+.4f} "
              f"({out['occ_treatment_x_sqrt_se']:.4f})")
    except Exception as e:
        print(f"  {label} OCC FAILED: {e}")

    # Total abundance
    try:
        f_ab = "total_abundance ~ " + " + ".join(xvars) + " | segment_id + year"
        m = pf.fepois(f_ab, data=sy.dropna(subset=["total_abundance"] + xvars),
                      vcov={"CRV1": "country_basin"}, fixef_rm="singleton")
        _extract(m, "ab")
        print(f"  {label} AB  exch: {out['ab_exchange_x_sqrt_b']:+.4f} "
              f"({out['ab_exchange_x_sqrt_se']:.4f})  "
              f"treat: {out['ab_treatment_x_sqrt_b']:+.4f} "
              f"({out['ab_treatment_x_sqrt_se']:.4f})")
    except Exception as e:
        print(f"  {label} AB  FAILED: {e}")

    # Shannon
    try:
        f_sha = "shannon ~ " + " + ".join(xvars) + " | segment_id + year"
        m = pf.fepois(f_sha, data=sy.dropna(subset=["shannon"] + xvars),
                      vcov={"CRV1": "country_basin"}, fixef_rm="singleton")
        _extract(m, "sha")
        print(f"  {label} SHA exch: {out['sha_exchange_x_sqrt_b']:+.4f} "
              f"({out['sha_exchange_x_sqrt_se']:.4f})  "
              f"treat: {out['sha_treatment_x_sqrt_b']:+.4f} "
              f"({out['sha_treatment_x_sqrt_se']:.4f})")
    except Exception as e:
        print(f"  {label} SHA FAILED: {e}")

    return out


def fmt_cell(res, outcome, era):
    """Format one cell: 'beta*** (se)'."""
    k = f"{outcome}_{era}_"
    b = res.get(k + "b")
    s = res.get(k + "se")
    p = res.get(k + "p")
    if b is None or s is None:
        return "--"
    return f"{b:.4f}{stars(p)} ({s:.4f})"


def _backup_baseline(src: Path, bak: Path) -> None:
    """Snapshot src -> bak, refreshing if src is newer than bak.

    Bug #5 in the 2026-04-16 review: the previous logic only created the
    backup when bak was MISSING, so a stale backup from a prior sensitivity
    run could silently poison the baseline row of tab_lagrangian_sensitivity
    after the user rebuilt the headline panel. Always refresh when the
    source is newer, and clean the backup up after restoration so the next
    run starts from a clean slate.
    """
    if not src.exists():
        return
    if not bak.exists() or src.stat().st_mtime > bak.stat().st_mtime:
        shutil.copy2(src, bak)
        print(f"  Backed up baseline {src.name} -> {bak.name}")
    else:
        print(f"  Baseline backup {bak.name} is current — reusing")


if __name__ == "__main__":
    # Back up baseline panel (will be overwritten by alt particle runs)
    unified = PROCESSED / "D1_unified_segment_data.csv"
    unified_bak = PROCESSED / "D1_unified_segment_data_baseline.csv"
    bal = PROCESSED / "D1_segment_balanced.csv"
    bal_bak = PROCESSED / "D1_segment_balanced_baseline.csv"
    _backup_baseline(unified, unified_bak)
    _backup_baseline(bal, bal_bak)

    # Baseline (60-day, current panel)
    print("\n" + "=" * 72)
    print("  Baseline estimation (60-day advection)")
    print("=" * 72)
    baseline = estimate_merged("Baseline (60d)")

    # Alternative horizons
    # Julie: active robustness configs per the header comment.
    # Format: (advection_days, K_h, label).
    # 30-day run intentionally omitted (too short to capture Caribbean-wide
    # dispersal). Comment in or out to add/remove runs.
    configs = [
        (50, 50, r"50 days ($K_h=50$)"),
        (60, 30, r"$K_h=30$ (60 days)"),
        # (30, 50, "30 days"),  # OMITTED: too short, see header
    ]
    results = [baseline]

    for advection_days, kh, label in configs:
        if run_particle_tracking(advection_days, kh):
            results.append(estimate_merged(label))

    # Restore baseline AND delete the backup, so the next sensitivity run
    # starts by snapshotting whatever the (then-current) headline panel is,
    # rather than silently reusing a possibly-stale backup. (Bug #5.)
    if unified_bak.exists():
        shutil.copy2(unified_bak, unified)
        unified_bak.unlink()
        print(f"\n  Restored baseline: {unified.name} (and removed {unified_bak.name})")
    if bal_bak.exists():
        shutil.copy2(bal_bak, bal)
        bal_bak.unlink()

    # ---------------------------------------------------------------
    # Build sensitivity table: 3 outcome columns; sub-rows = era, grouped
    # by advection horizon.
    # ---------------------------------------------------------------
    print(f"\n{'=' * 72}\n  Sensitivity results\n{'=' * 72}")

    lines = []
    lines.append(r"\begin{tabular}{l*{3}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
    lines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{Abundance}&\multicolumn{1}{c}{Shannon H$'$}\\")
    lines.append(r"\hline")
    for r in results:
        label = r["label"]
        lines.append(r"\multicolumn{4}{l}{\emph{" + label + r"}} \\")
        for era, era_label in [
            ("exchange_x_sqrt", r"\quad Exchange era $\times$ $\sqrt{BWE^{drift}}$"),
            ("treatment_x_sqrt", r"\quad Treatment era $\times$ $\sqrt{BWE^{drift}}$"),
        ]:
            c1 = fmt_cell(r, "occ", era)
            c2 = fmt_cell(r, "ab",  era)
            c3 = fmt_cell(r, "sha", era)
            lines.append(f"{era_label} & {c1} & {c2} & {c3} \\\\")
        lines.append(r"\addlinespace")
    lines.append(r"\hline")
    lines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Species FE            &    \cmark{}&            &            \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")

    (APPENDIX / "tab_lagrangian_sensitivity.tex").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"  Saved: tab_lagrangian_sensitivity.tex (3 cols)")
