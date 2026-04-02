/*==============================================================================
  master.do  —  Full replication pipeline for main.tex
  "Clean Ports, Exported Invasions? The U.S. Ballast Water Management Act"
  Candau, Lafferrere, Schlick

  Python scripts are called via Stata's -shell- command.
  R script (3_c_staggered_sun.R) must be run manually in RStudio.

  COMPLETE RUN ORDER:
  ─────────────────────────────────────────────────────────────────────────────
  Step 0   0_construct_IAS_datasets.R  IAS datasets construction [RUN MANUALLY in R]

  Step 1   1_prepa_data.py        Data prep → D1_data.csv, D1_data_balanced.csv,
                                    D2_US_data.csv, D2_noUS_data.csv (incl. bartik)

  Step 2   2_estim_D1.do          D1 baseline tables + event studies + robustness

  Step 3a  3_a_staggered.py       Staggered DiD data prep + stat_desc figure

  Step 3b  3_b_staggered.do       Staggered DiD adoption event study
                                    (partners vs neighbors, 2-panel figure)

  Step 3c  3_c_staggered_sun.R    Sun & Abraham + Callaway & Sant'Anna robustness
            [RUN MANUALLY]

  Step 4   4_estim_D2.py          D2 regressions + Bartik + LOO + yearly profile
                                    (Tables/3_tab_all_D2.tex,
                                     Tables/3_tab_bartik_D2.tex,
                                     Appendix/3_tab_D2_panels_BC.tex,
                                     Appendix/5b_tab_loo_D2.tex,
                                     Appendix/5c_fig_yearly_D2.png)

  Step 5a  5_a_appendix.py        Descriptive stats + D2/D1 persistence filters
                                    (Appendix/6_stat_desc_all.tex,
                                     6_subsample_neighbors.tex,
                                     Figures/3_occ_distribution.png,
                                     Appendix/6b_tab_persist_D2.tex,
                                     Appendix/6c_tab_persist_D1.tex)

  (4_b_appendix.do merged into 2_estim_D1.do — balanced panel now Part 3 of Step 2)
  ─────────────────────────────────────────────────────────────────────────────
==============================================================================*/

clear all
set more off

* --- Paths (auto-detect user) ------------------------------------------------
if "`c(username)'" == "fcanda01" {
    global root   "C:\Users\fcanda01\Desktop\Recherche\Invasive"
    global python "C:\Users\fcanda01\AppData\Local\anaconda3\envs\r-env\python.exe"
}
else if "`c(username)'" == "charl" {
    global root   "C:\Users\charl\Documents\Research\Working_paper\invasive_species\invasive-species-ballast-water"
    global python "C:\Users\charl\anaconda3\envs\invasive_species\python.exe"
}
else {
    di as error "Unknown user `c(username)'. Add your paths to master.do lines 48-52."
    error 198
}
global code "$root\Code"


* ==============================================================================
*   Step 0: Data preparation (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 1: Data preparation (1_prepa_data.py)"
di as txt "============================================"

shell "$python" "$code\1_prepa_data.py"

* Verify outputs exist
cap confirm file "$root\Data\Processed\D1_data.csv"
if _rc {
    di as error "ERROR: D1_data.csv not found. Step 0 failed."
    error 601
}
cap confirm file "$root\Data\Processed\D2_noUS_data.csv"
if _rc {
    di as error "ERROR: D2_noUS_data.csv not found. Step 0 failed."
    error 601
}
di as txt "Step 1 complete."


* ==============================================================================
*   Step 2: D1 estimation + robustness (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 2: D1 estimation + robustness (2_estim_D1.do)"
di as txt "============================================"

do "$code\2_estim_D1.do"

cap confirm file "$root\Output\Tables\4_tab_D1_trend.tex"
if _rc {
    di as error "WARNING: 4_tab_D1_trend.tex not found."
}
di as txt "Step 2 complete."


* ==============================================================================
*   Step 3a: Staggered DiD data preparation (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 3a: Staggered data prep (3_a_staggered.py)"
di as txt "============================================"

shell "$python" "$code\3_a_staggered.py"

di as txt "Step 3a complete."


* ==============================================================================
*   Step 3b: Staggered DiD estimation — adoption (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 3b: Staggered DiD (3_b_staggered.do)"
di as txt "============================================"

do "$code\3_b_staggered.do"

cap confirm file "$root\Output\Figures\2_SDID_adoption.png"
if _rc {
    di as error "WARNING: 2_SDID_adoption.png not found."
}
di as txt "Step 3b complete."
di as txt "  NOTE: Run 3_c_staggered_sun.R manually in RStudio for Appendix E."


* ==============================================================================
*   Step 4: D2 estimation + Bartik + robustness (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 4: D2 estimation + Bartik (4_estim_D2.py)"
di as txt "============================================"

shell "$python" "$code\4_estim_D2.py"

cap confirm file "$root\Output\Tables\3_tab_all_D2.tex"
if _rc {
    di as error "ERROR: 3_tab_all_D2.tex not found. Step 3 failed."
    error 601
}
cap confirm file "$root\Output\Tables\3_tab_bartik_D2.tex"
if _rc {
    di as error "WARNING: 3_tab_bartik_D2.tex not found."
}
di as txt "Step 4 complete."


* ==============================================================================
*   Step 5a: Appendix — descriptive stats + persistence filters (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 5a: Appendix (5_a_appendix.py)"
di as txt "============================================"

shell "$python" "$code\5_a_appendix.py"

cap confirm file "$root\Output\Appendix\6_stat_desc_all.tex"
if _rc {
    di as error "ERROR: 6_stat_desc_all.tex not found. Step 4a failed."
    error 601
}
di as txt "Step 5a complete."


* Step 5b removed: 4_b_appendix.do merged into 2_estim_D1.do (Part 3).


* ==============================================================================
*   Done
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Pipeline complete"
di as txt "============================================"
di as txt ""
di as txt "MAIN TEXT tables:"
di as txt "  Tables/4_tab_D1_trend.tex        (D1 trend-adjusted, PPML)"
di as txt "  Tables/3_tab_all_D2.tex           (D2 Panel A, 3-col PPML)"
di as txt "  Tables/3_tab_bartik_D2.tex        (D2 Bartik + Port FE, 3-col)"
di as txt ""
di as txt "APPENDIX outputs (11 items):"
di as txt "  Map: maritime_routes_connection.png"
di as txt "  Fig: scatter_plot_shipping_deadweight.png"
di as txt "  Fig: 2_D1_ballast_water_exchange_by_zone.png"
di as txt "  Tab: 6_stat_desc_all.tex"
di as txt "  Tab: 6_subsample_neighbors.tex"
di as txt "  Tab: D1 Specification Sensitivity (4b_quad_trend + 4c_no_arrivals + 4_pretrend_F)"
di as txt "  Tab: 1_tab_D1_loo.tex"
di as txt "  Tab: D1 Detection Artifacts (6_tab_zero + 6c_persist_D1)"
di as txt "  Tab: 3_tab_D2_panels_BC.tex"
di as txt "  Tab: D2 Robustness (5b_loo_D2 + 6b_persist_D2)"
di as txt "  Fig: 5c_fig_yearly_D2.png"
di as txt "  Tab: 2_groupe_SDID.tex"
di as txt "  Fig: 2_robustness_estimators.png [from R]"
