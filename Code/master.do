/*==============================================================================
  master.do

  Runs the full estimation pipeline in order.
  Python scripts are called via Stata's -shell- command.
  R script (2_c_staggered_sun.R) must be run manually in RStudio.

  Run order:
    0_prepa_data.py      → prepares D1_data.csv, D1_data_balanced.csv,
                            D2_US_data.csv, D2_noUS_data.csv
    1_estim_D1.do        → D1 main table (Output/Tables/)
    2_a_staggered.py     → staggered DiD data prep + Figures/2_stat_desc.png
    2_b_staggered.do     → staggered DiD adoption + eviction event studies
    2_c_staggered_sun.R  → Sun & Abraham + Callaway & Sant'Anna (run in RStudio)
    3_a_estim_D2.do      → D2 US fragments, BWE treatment (Output/Tables/)
    3_b_estim_D2.py      → D2 merged table (Output/Tables/, Output/Appendix/)
    4_robustness_D1.do   → D1 event studies + trend table (Output/Figures/, Output/Appendix/)
    5_robustness_D2.py   → D2 Oster (2019) stability test (Output/Tables/)
    6_appendix.py        → descriptive stats + diagnostics (Output/Appendix/)
    6_appendix_BWTS.do   → D2 US nb_bwts robustness table (Output/Appendix/)
    6_appendix_zero.do   → D1 balanced panel with zeros robustness (Output/Appendix/)
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root   "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global code   "$root\Code"
global python "C:\Users\fcanda01\AppData\Local\anaconda3\envs\r-env\python.exe"


* ==============================================================================
*   Step 0: Data preparation (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 0: Data preparation (0_prepa_data.py)"
di as txt "============================================"

shell "$python" "$code\0_prepa_data.py"

* Verify outputs exist
cap confirm file "$root\Data\Processed\D1_data.csv"
if _rc {
    di as error "ERROR: D1_data.csv not found. Step 0 failed."
    error 601
}
cap confirm file "$root\Data\Processed\D2_US_data.csv"
if _rc {
    di as error "ERROR: D2_US_data.csv not found. Step 0 failed."
    error 601
}
cap confirm file "$root\Data\Processed\D2_noUS_data.csv"
if _rc {
    di as error "ERROR: D2_noUS_data.csv not found. Step 0 failed."
    error 601
}
di as txt "Step 0 complete."


* ==============================================================================
*   Step 1: D1 estimation (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 1: D1 estimation (1_estim_D1.do)"
di as txt "============================================"

do "$code\1_estim_D1.do"

di as txt "Step 1 complete."


* ==============================================================================
*   Step 2a: Staggered DiD data preparation (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 2a: Staggered data prep (2_a_staggered.py)"
di as txt "============================================"

shell "$python" "$code\2_a_staggered.py"

di as txt "Step 2a complete."


* ==============================================================================
*   Step 2b: Staggered DiD estimation — adoption + eviction (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 2b: Staggered DiD (2_b_staggered.do)"
di as txt "============================================"

do "$code\2_b_staggered.do"

cap confirm file "$root\Output\Figures\2_SDID_adoption.png"
if _rc {
    di as error "WARNING: 2_SDID_adoption.png not found."
}
cap confirm file "$root\Output\Figures\2_SDID_eviction.png"
if _rc {
    di as error "WARNING: 2_SDID_eviction.png not found."
}
di as txt "Step 2b complete."
di as txt "  NOTE: Run 2_c_staggered_sun.R manually in RStudio for Appendix E."


* ==============================================================================
*   Step 3a: D2 US estimation (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 3a: D2 US estimation (3_a_estim_D2.do)"
di as txt "============================================"

do "$code\3_a_estim_D2.do"

di as txt "Step 3a complete."


* ==============================================================================
*   Step 3b: D2 Partners/Neighbors (Python — must run after Step 3a)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 3b: D2 merged table (3_b_estim_D2.py)"
di as txt "============================================"

shell "$python" "$code\3_b_estim_D2.py"

cap confirm file "$root\Output\Tables\3_tab_all_D2.tex"
if _rc {
    di as error "ERROR: 3_tab_all_D2.tex not found. Step 3b failed."
    error 601
}
di as txt "Step 3b complete."


* ==============================================================================
*   Step 4: D1 robustness — event studies + trend table (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 4: D1 robustness (4_robustness_D1.do)"
di as txt "============================================"

do "$code\4_robustness_D1.do"

di as txt "Step 4 complete."


* ==============================================================================
*   Step 5: D2 robustness — Oster (2019) stability test (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 5: D2 robustness (5_robustness_D2.py)"
di as txt "============================================"

shell "$python" "$code\5_robustness_D2.py"

cap confirm file "$root\Output\Tables\5_tab_oster.tex"
if _rc {
    di as error "ERROR: 5_tab_oster.tex not found. Step 5 failed."
    error 601
}
di as txt "Step 5 complete."


* ==============================================================================
*   Step 6a: Appendix — descriptive stats + diagnostics (Python)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 6a: Appendix (6_appendix.py)"
di as txt "============================================"

shell "$python" "$code\6_appendix.py"

cap confirm file "$root\Output\Appendix\6_stat_desc_D1.tex"
if _rc {
    di as error "ERROR: 6_stat_desc_D1.tex not found. Step 6a failed."
    error 601
}
di as txt "Step 6a complete."


* ==============================================================================
*   Step 6b: Appendix — D2 US BWTS vessel count robustness (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 6b: BWTS robustness (6_appendix_BWTS.do)"
di as txt "============================================"

do "$code\6_appendix_BWTS.do"

cap confirm file "$root\Output\Appendix\6_tab_BWTS.tex"
if _rc {
    di as error "WARNING: 6_tab_BWTS.tex not found. BWTS table may have failed."
}
di as txt "Step 6b complete."


* ==============================================================================
*   Step 6c: Appendix — D1 balanced panel with zeros robustness (Stata)
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Step 6c: Balanced panel (6_appendix_zero.do)"
di as txt "============================================"

do "$code\6_appendix_zero.do"

cap confirm file "$root\Output\Appendix\6_tab_zero.tex"
if _rc {
    di as error "WARNING: 6_tab_zero.tex not found. Balanced panel table may have failed."
}
di as txt "Step 6c complete."


* ==============================================================================
*   Done
* ==============================================================================
di as txt ""
di as txt "============================================"
di as txt "  Pipeline complete"
di as txt "============================================"
di as txt ""
di as txt "Main-text outputs:"
di as txt "  $root\Output\Appendix\1_tab_all_D1.tex"
di as txt "  $root\Output\Figures\2_stat_desc.png"
di as txt "  $root\Output\Figures\2_SDID_adoption.png"
di as txt "  $root\Output\Figures\2_SDID_eviction.png"
di as txt "  $root\Output\Tables\3_tab_all_D2.tex"
di as txt "  $root\Output\Tables\5_tab_oster.tex"
di as txt "  $root\Output\Figures\4_dt_occ.png"
di as txt "  $root\Output\Figures\4_dt_sha.png"
di as txt "  $root\Output\Figures\4_dt_det.png"
di as txt ""
di as txt "Appendix outputs:"
di as txt "  $root\Output\Tables\4_tab_D1_trend.tex"
di as txt "  $root\Output\Appendix\1_tab_all_D1.tex"
di as txt "  $root\Output\Appendix\1_tab_D1_survey_nb.tex"
di as txt "  $root\Output\Appendix\1_tab_D1_loo.tex"
di as txt "  $root\Output\Appendix\2_D1_ballast_water_exchange_by_zone.png"
di as txt "  $root\Output\Appendix\2_groupe_SDID.tex"
di as txt "  $root\Output\Appendix\2_robustness_estimators.png  (from R)"
di as txt "  $root\Output\Appendix\3_tab_D2_survey_noUS.tex"
di as txt "  $root\Output\Appendix\4_es_occ.png"
di as txt "  $root\Output\Appendix\4_es_sha.png"
di as txt "  $root\Output\Appendix\4_es_det.png"
di as txt "  $root\Output\Appendix\4_honestdid_occ_rm.png"
di as txt "  $root\Output\Appendix\4_honestdid_sha_rm.png"
di as txt "  $root\Output\Appendix\4_honestdid_det_rm.png"
di as txt "  $root\Output\Appendix\6_stat_desc_D1.tex"
di as txt "  $root\Output\Appendix\6_stat_desc_D2.tex"
di as txt "  $root\Output\Appendix\6_subsample_neighbors.tex"
di as txt "  $root\Output\Appendix\6_subsample_partners.tex"
di as txt "  $root\Output\Appendix\6_subsample_diag.tex"
di as txt "  $root\Output\Appendix\6_dep_var_distributions.png"
di as txt "  $root\Output\Appendix\6_treatment_distributions.png"
di as txt "  $root\Output\Appendix\6_panel_completeness.png"
di as txt "  $root\Output\Appendix\6_tab_BWTS.tex"
di as txt "  $root\Output\Appendix\6_tab_zero.tex"
