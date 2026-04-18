"""
master.py — Full replication pipeline for main2.tex.
All estimation is Python + R. No Stata.

COMPLETE RUN ORDER:
─────────────────────────────────────────────────────────────────────────────
Step 0   0_obis_download.R      OBIS WRiMS + ALL marine/brackish records
                                  for the Caribbean (2007-2019). [MANUAL R]
                                  Section 1 -> IS_region_total.csv
                                  Section 2 -> obis_all_caribbean.csv

Step 1   1_estim_D1.py          Descriptive figure: BWE by EEZ.
                                  (BWTS adoption + BWE volume figures are
                                  emitted by 3_estimate.py Part 3b — they
                                  share the same NBIC tank-level load.)

Step 2   2_build_panels.py      Data construction: segments, particles,
                                  IAS/OBIS, unified 2007-2019 panel. NO estimation.

Step 3   3_estimate.py          All estimation: merged √BWE spec (exchange-era
                                  + treatment-era), composition table, event
                                  study, robustness (LOO, no-port, monitoring,
                                  Lagrangian vs naive), falsification,
                                  counterfactual. 2007-2019.

Step 4   4_sensitivity.py       Lagrangian sensitivity: 90d advection + K_h=30
                                  diffusion. SKIPPED BY DEFAULT (~7h runtime
                                  when caches need rebuilding); pass
                                  --with-sensitivity to enable. The output
                                  table tab_lagrangian_sensitivity.tex is
                                  currently commented out of main2.tex
                                  (Julie TODO).

Step 5   5_appendix.py          Descriptive stats + overdispersion figure.

Step 6   6_triple_diff.py       Triple-difference placebo using Caribbean-native
                                  species as an internal control group. Produces
                                  tab_triple_diff.tex, lionfish_macros.tex,
                                  triplediff_macros.tex, species_classification.csv.

Opt     placebo_ri.py          Randomization inference (Fisher permutation,
                                  1,000 draws) for the headline coefficients.
                                  Opt-in via --with-placebos (~15-30 min).
                                  Produces placebo_ri_macros.tex.

Opt     placebo_rotate.py      Rotated-currents physical placebo (HYCOM u,v
                                  negated 180 deg). Opt-in via --with-placebos
                                  (~3-4 h cold, cached afterwards). Produces
                                  placebo_rotate_macros.tex. Uses separate
                                  cache files (particle_finals_rotated.npz)
                                  so the baseline pipeline caches are untouched.
─────────────────────────────────────────────────────────────────────────────

Usage:
    python Code/master.py                      # default: skip Step 4 + placebos (~30 min)
    python Code/master.py --with-sensitivity   # also run Step 4 (+~7 h)
    python Code/master.py --with-placebos      # also run RI + rotation placebos (+~3-4 h cold)
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "Code"
PROCESSED = ROOT / "Data" / "Processed"
PYTHON = sys.executable

# Outputs of the manual R step that the Python pipeline depends on.
# If either is missing, Step 2 (and downstream) will crash deep in the run;
# fail fast at the top instead.
R_REQUIRED_OUTPUTS = [
    PROCESSED / "IS_region_total.csv",
    PROCESSED / "obis_all_caribbean.csv",
]


def run_step(name, script):
    """Run a Python script and report status."""
    print(f"\n{'=' * 72}")
    print(f"  {name}: {script}")
    print(f"{'=' * 72}")
    t0 = time.time()
    result = subprocess.run(
        [PYTHON, str(CODE / script)],
        cwd=str(ROOT),
    )
    elapsed = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f"  FAILED ({elapsed:.1f} min)")
        sys.exit(1)
    print(f"  Done ({elapsed:.1f} min)")


def run_r_step(name, script):
    """Run an R script via conda r-env and report status."""
    print(f"\n{'=' * 72}")
    print(f"  {name}: {script}")
    print(f"{'=' * 72}")
    t0 = time.time()
    result = subprocess.run(
        ["conda", "run", "-n", "r-env", "Rscript", str(CODE / script)],
        cwd=str(ROOT),
    )
    elapsed = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f"  FAILED ({elapsed:.1f} min)")
        sys.exit(1)
    print(f"  Done ({elapsed:.1f} min)")


def check_r_outputs():
    """Fail fast if the manual R prerequisite has not been run."""
    missing = [p for p in R_REQUIRED_OUTPUTS if not p.exists()]
    if missing:
        print("\n" + "=" * 72)
        print("  ERROR: required R-step outputs are missing:")
        for p in missing:
            print(f"    {p.relative_to(ROOT)}")
        print("\n  Run the manual R step first:")
        print("    conda run -n r-env Rscript Code/0_obis_download.R")
        print("=" * 72)
        sys.exit(1)


if __name__ == "__main__":
    with_sensitivity = "--with-sensitivity" in sys.argv
    with_placebos = "--with-placebos" in sys.argv

    print(f"Python: {PYTHON}")
    print(f"Root:   {ROOT}")
    print(f"Target: Article/main2.tex")
    print(f"Sensitivity (Step 4): {'ENABLED' if with_sensitivity else 'SKIPPED (use --with-sensitivity to enable; ~7h runtime)'}")
    print(f"Placebos (RI + rotation): {'ENABLED' if with_placebos else 'SKIPPED (use --with-placebos to enable; ~3-4h cold)'}")

    # Precondition: manual R step (Step 0) must have been run.
    check_r_outputs()

    # Step 1: Descriptive figures
    run_step("Step 1: Descriptive figures",     "1_estim_D1.py")

    # Step 2: Data construction (segments, particles, panels)
    run_step("Step 2: Build panels",            "2_build_panels.py")

    # Step 3: All estimation (merged √BWE spec + robustness)
    run_step("Step 3: Estimation",              "3_estimate.py")

    # Step 4: Sensitivity — opt-in only. Skipping saves ~7h on default runs.
    # The output (tab_lagrangian_sensitivity.tex) is currently commented out
    # of main2.tex anyway; enable this only when Julie reruns sensitivity.
    if with_sensitivity:
        run_step("Step 4: Lagrangian sensitivity",  "4_sensitivity.py")
    else:
        print(f"\n{'=' * 72}")
        print("  Step 4: Lagrangian sensitivity — SKIPPED (default).")
        print("  Pass --with-sensitivity to enable (~7h runtime).")
        print(f"{'=' * 72}")

    # Step 5: Appendix
    run_step("Step 5: Appendix",                "5_appendix.py")

    # Step 6: Triple-difference placebo with native species control
    run_step("Step 6: Triple-diff placebo",     "6_triple_diff.py")

    # Step 7: CR3 cluster-jackknife SEs for Tables 1, 2, 3 (R, uses clubSandwich).
    # Runs after 6_triple_diff.py because it reads triple-diff panel CSVs.
    run_r_step("Step 7: CR3 jackknife SEs",     "cluster_cr3.R")

    # Opt-in: randomization-inference and rotated-currents physical placebos.
    # These validate the §4 identification but do not gate the pipeline —
    # their outputs (placebo_ri_macros.tex, placebo_rotate_macros.tex) are
    # consumed by Table~\ref{tab:inference_placebo} with \providecommand
    # fallbacks in the preamble, so main2.tex compiles either way.
    if with_placebos:
        run_step("Placebo 1: Randomization inference", "placebo_ri.py")
        run_step("Placebo 2: Rotated-currents (180 deg)", "placebo_rotate.py")
    else:
        print(f"\n{'=' * 72}")
        print("  Placebos (RI + rotation) — SKIPPED (default).")
        print("  Pass --with-placebos to enable (~3-4h cold; cached after first run).")
        print(f"{'=' * 72}")

    print(f"\n{'=' * 72}")
    print("  Pipeline complete. Compile with:")
    print("    cd Article && pdflatex main2 && biber main2 && pdflatex main2 && pdflatex main2")
    print(f"{'=' * 72}")
