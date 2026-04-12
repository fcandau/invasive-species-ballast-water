"""
master.py — Full replication pipeline for main2.tex.
All estimation is Python + R. No Stata.

COMPLETE RUN ORDER:
─────────────────────────────────────────────────────────────────────────────
Step 0a  0_a_construct_IAS_datasets.R  IAS datasets from OBIS/WRiMS [MANUAL R]
Step 0b  0_b_obis_all.R               ALL OBIS marine records 2007-2015 [MANUAL R]
Step 9x  9_extended_obis_download.R    OBIS 2016-2019 download [MANUAL R]

Step 1   1_prepa_data.py        Data prep (prereq for step 2)
Step 2   2_estim_D1.py          Descriptive figures: BWTS adoption, BWE by EEZ

Step 4   4_particle_tracking.py Lagrangian D1 neighbor: segments, particles,
                                  treatment, monitoring denominator

Step 5   5_segment_estimation.py D1 neighbor: 3-col table (bootstrap p,
                                   mean DV, clusters) + composition + ES +
                                   LOO (occ + Shannon) + monitoring ctrl + robustness

Step 6   6_lagrangian_sensitivity.py  Sensitivity: 30d + 90d advection
                                       (reruns particle tracking + estimation)

Step 7   7_appendix.py          Descriptive stats (5 panels incl. segments)
                                  + Bartik persistence filter + overdispersion fig
                                  RUNS LAST: segment panel needs D1_segment_data.csv
                                  produced by step 4.

Step 9   9_unified_lagrangian.py Extended analysis (2007-2019): table + ES
─────────────────────────────────────────────────────────────────────────────

NOT needed for main2.tex:
  3_estim_D2.py          D2 estimation (removed from paper)
  8_us_lagrangian.py     US coastline Lagrangian (exploratory)
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "Code"
PYTHON = sys.executable  # uses whichever python launched this script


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

    # Steps 4-6: Lagrangian segment pipeline (requires step 0b)
    print(f"\n{'=' * 72}")
    print("  Steps 4-6: Lagrangian pipeline (2007-2015)")
    print("  Requires manual R steps:")
    print("    conda run -n r-env Rscript Code/0_a_construct_IAS_datasets.R")
    print("    conda run -n r-env Rscript Code/0_b_obis_all.R")
    print(f"{'=' * 72}")
    run_step("Step 4: Particle tracking",       "4_particle_tracking.py")
    run_step("Step 5: Segment estimation",      "5_segment_estimation.py")
    run_step("Step 6: Lagrangian sensitivity",  "6_lagrangian_sensitivity.py")

    # Step 7: Appendix descriptive stats (runs LAST because the segment
    # panel of the descriptive-stats table requires D1_segment_data.csv
    # produced by step 4).
    run_step("Step 7: Appendix",               "7_appendix.py")

    # Step 9: Extended analysis (2007-2019)
    print(f"\n{'=' * 72}")
    print("  Step 9: Extended analysis (2007-2019)")
    print("  Requires manual R step:")
    print("    conda run -n r-env Rscript Code/9_extended_obis_download.R")
    print(f"{'=' * 72}")
    run_step("Step 9: Unified Lagrangian",      "9_unified_lagrangian.py")

    print(f"\n{'=' * 72}")
    print("  Pipeline complete. Compile with:")
    print("    cd Article && pdflatex main2 && biber main2 && pdflatex main2 && pdflatex main2")
    print(f"{'=' * 72}")
