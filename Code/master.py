"""
master.py — Full replication pipeline for main.tex.
All estimation is Python + R. No Stata.

COMPLETE RUN ORDER:
─────────────────────────────────────────────────────────────────────────────
Step 0a  0_a_construct_IAS_datasets.R  IAS datasets from OBIS/WRiMS [MANUAL R]
Step 0b  0_b_obis_all.R               ALL OBIS marine records [MANUAL R]

Step 1   1_prepa_data.py        Data prep → D1_data.csv, D2_US_data.csv,
                                  D2_noUS_data.csv

Step 2   2_estim_D1.py          D1 US: 3-col table + event study + balanced zeros
                                  + descriptive figures (BWTS adoption, BWE by EEZ)

Step 3   3_estim_D2.py          D2: US 3-col + Bartik 3-col + baseline/portFE/excl-transit
                                  + Bartik LOO + Bartik yearly + Bartik balanced zeros
                                  + Rotemberg weights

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
─────────────────────────────────────────────────────────────────────────────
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

    # Steps 1-3: Data prep + D1/D2 estimation
    run_step("Step 1: Data preparation",       "1_prepa_data.py")
    run_step("Step 2: D1 estimation + desc.",   "2_estim_D1.py")
    run_step("Step 3: D2 estimation",          "3_estim_D2.py")

    # Steps 4-6: Lagrangian segment pipeline (requires step 0b)
    print(f"\n{'=' * 72}")
    print("  Steps 4-6: Lagrangian pipeline")
    print("  Requires manual R step 0b:")
    print("    Rscript Code/0_b_obis_all.R")
    print(f"{'=' * 72}")
    run_step("Step 4: Particle tracking",       "4_particle_tracking.py")
    run_step("Step 5: Segment estimation",      "5_segment_estimation.py")
    run_step("Step 6: Lagrangian sensitivity",  "6_lagrangian_sensitivity.py")

    # Step 7: Appendix descriptive stats (runs LAST because the segment
    # panel of the descriptive-stats table requires D1_segment_data.csv
    # produced by step 4).
    run_step("Step 7: Appendix",               "7_appendix.py")

    print(f"\n{'=' * 72}")
    print("  Pipeline complete.")
    print(f"{'=' * 72}")
