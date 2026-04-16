"""
master.py — Full replication pipeline for main2.tex.
All estimation is Python + R. No Stata.

COMPLETE RUN ORDER:
─────────────────────────────────────────────────────────────────────────────
Step 0a  0_a_construct_IAS_datasets.R  IAS datasets from OBIS/WRiMS [MANUAL R]
Step 0b  0_b_obis_all.R               ALL OBIS marine records 2007-2019 [MANUAL R]

Step 1   1_prepa_data.py        Data prep (prereq for step 2)
Step 2   2_estim_D1.py          Descriptive figures: BWTS adoption, BWE by EEZ

Step 3   3_build_panels.py      Data construction: segments, particles, IAS/OBIS,
                                  unified 2007-2019 panel. NO estimation.

Step 4   4_estimate.py          All estimation: merged √BWE spec (exchange-era +
                                  treatment-era), composition table, event study,
                                  robustness (LOO, no-port, monitoring, Lagrangian
                                  vs naive), falsification, counterfactual. 2007-2019.

Step 5   5_sensitivity.py       Lagrangian sensitivity: 90d advection + K_h=30
                                  diffusion (Julie TODO; ~7h runtime when caches
                                  need rebuilding). 30d run intentionally omitted.

Step 6   6_appendix.py          Descriptive stats + overdispersion figure.

Step 7   7_triple_diff.py       Triple-difference placebo using Caribbean-native
                                  species as an internal control group. Produces
                                  tab_triple_diff.tex, lionfish_macros.tex,
                                  triplediff_macros.tex, species_classification.csv.

NOT IN MASTER (run manually):
Step 8   8_placebo_pathway.py   Standalone non-ballast pathway placebo (Julie
                                  TODO). Tests whether species dispersing via
                                  hull fouling / aquarium release show the 2012
                                  break. A clean null defends BWE-channel
                                  specificity.
─────────────────────────────────────────────────────────────────────────────
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "Code"
PYTHON = sys.executable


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


if __name__ == "__main__":
    print(f"Python: {PYTHON}")
    print(f"Root:   {ROOT}")
    print(f"Target: Article/main2.tex")

    # Steps 1-2: Data prep + descriptive figures
    run_step("Step 1: Data preparation",       "1_prepa_data.py")
    run_step("Step 2: Descriptive figures",     "2_estim_D1.py")

    # Step 3: Data construction (segments, particles, panels)
    print(f"\n{'=' * 72}")
    print("  Step 3: Data construction (2007-2019)")
    print("  Requires manual R steps:")
    print("    conda run -n r-env Rscript Code/0_a_construct_IAS_datasets.R")
    print("    conda run -n r-env Rscript Code/0_b_obis_all.R")
    print(f"{'=' * 72}")
    run_step("Step 3: Build panels",            "3_build_panels.py")

    # Step 4: All estimation (merged √BWE spec + robustness)
    run_step("Step 4: Estimation",              "4_estimate.py")

    # Step 5: Sensitivity (optional, ~7h)
    run_step("Step 5: Lagrangian sensitivity",  "5_sensitivity.py")

    # Step 6: Appendix
    run_step("Step 6: Appendix",               "6_appendix.py")

    # Step 7: Triple-difference placebo with native species control
    run_step("Step 7: Triple-diff placebo",    "7_triple_diff.py")

    print(f"\n{'=' * 72}")
    print("  Pipeline complete. Compile with:")
    print("    cd Article && pdflatex main2 && biber main2 && pdflatex main2 && pdflatex main2")
    print(f"{'=' * 72}")
