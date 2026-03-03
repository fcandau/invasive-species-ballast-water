/*==============================================================================
  1_estim_D1.do

  D1 Policy Estimation -- Port-Species-Year Data, 2007-2015
  Estimators: OLS (reghdfe) and PPML (ppmlhdfe) for all panels.
  Treatment: BWE (ballast water exchanged, co-authors' original definition).
    OLS:  log_bwe = log(BWE in MT + 1)
    PPML: bwe in levels (millions MT)

  Produces a panel table (4 columns):
    Cols 1-2: US (OLS, PPML)
    Cols 3-4: Neighbors (OLS, PPML)
    Panel A: Occurrence   (port x species x year, port + species + year FE)
    Panel B: Shannon H'   (port-year, port + year FE)
    Panel C: New Arrivals (port-year, port + year FE)

  US regressions control for vessel arrivals (in levels) to separate BWE
  treatment from general shipping intensity (hull fouling, cargo pathways).

  Output:
    $appendix/1_tab_all_D1.tex          (baseline panel table — Appendix C)
    $appendix/1_tab_D1_survey_nb.tex    (robustness: Neighbors with survey)
    $appendix/1_tab_D1_loo.tex          (leave-one-out diagnostic, Panel C)

  Source data: Data/Processed/D1_data.csv (prepared dataset)
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root      "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global raw       "$root\Data\Raw"
global processed "$root\Data\Processed"
global output    "$root\Output"
global tables    "$root\Output\Tables"
global appendix  "$root\Output\Appendix"

cap mkdir "$processed"
cap mkdir "$tables"
cap mkdir "$appendix"


* ==============================================================================
*   Helper: store treatment coefficient after reghdfe or ppmlhdfe
*   Usage: store_treat <prefix> <bwe_var>
*     where bwe_var is "log_bwe" (OLS) or "bwe" (PPML)
* ==============================================================================
cap program drop store_treat
program define store_treat
    args prefix bwevar
    * Store coefficient, SE, N for 1.policy#c.<bwevar>
    scalar b_`prefix'  = _b[1.policy#c.`bwevar']
    scalar se_`prefix' = _se[1.policy#c.`bwevar']
    scalar n_`prefix'  = e(N)
    local t = scalar(b_`prefix') / scalar(se_`prefix')
    scalar p_`prefix'  = 2 * (1 - normal(abs(`t')))
    di as txt "  Stored: `prefix'  b=" %9.4f scalar(b_`prefix') ///
              "  se=" %9.4f scalar(se_`prefix') "  N=" %12.0fc scalar(n_`prefix')
end


* ==============================================================================
*   Step 1: Load prepared data
* ==============================================================================

import delimited "$processed\D1_data.csv", clear

* Keep estimation sample: 2007-2015 (drop 2005-2006 due to left-censoring
* of first detections at sample start; policy = 2012)
keep if year > 2006 & year < 2016

* Destring variables that may have been imported as strings
destring bwe log_bwe mean_sst mean_bathymetry occurence first_detect new_arrivals ///
    richness all_period policy keep_flag shannon n_arrivals survey, replace force

* log_survey already computed in 0_prepa_data.py and imported from CSV
destring log_survey, replace force

* Create FE groupings
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
egen FE_s = group(species)
egen FE_c = group(iso_a2)

save "$processed\D1_estimation.dta", replace


* ==============================================================================
*   Panel A: Occurrence (port-year-species level, port + species + year FE)
* ==============================================================================

di as txt ""
di as txt "=== Panel A: Occurrence ==="

* --- US OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
reghdfe occurence i.policy##c.log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_us_ols log_bwe

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
ppmlhdfe occurence i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_us bwe

* --- Neighbors OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
reghdfe occurence i.policy##c.log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_nb_ols log_bwe

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
ppmlhdfe occurence i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_nb bwe


* ==============================================================================
*   Panel B: Shannon (port-year level, port + year FE)
* ==============================================================================

di as txt ""
di as txt "=== Panel B: Shannon ==="

* --- US OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (first) shannon n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe shannon i.policy##c.log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_us_ols log_bwe

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (first) shannon n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe shannon i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_us bwe

* --- Neighbors OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe shannon i.policy##c.log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_nb_ols log_bwe

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe shannon i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_nb bwe


* ==============================================================================
*   Panel C: New Arrivals (port-year level, port + year FE)
* ==============================================================================

di as txt ""
di as txt "=== Panel C: New Arrivals ==="

* --- US OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe new_arrivals i.policy##c.log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_us_ols log_bwe

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe new_arrivals i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_us bwe

* --- Neighbors OLS (log_bwe) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe new_arrivals i.policy##c.log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_nb_ols log_bwe

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe new_arrivals i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_nb bwe


* ==============================================================================
*   Build 4-column panel table
* ==============================================================================

di as txt ""
di as txt "=== Building panel table ==="

* Helper: format one cell (coef with stars)
cap program drop fmt_cell
program define fmt_cell, rclass
    args prefix
    local b  = scalar(b_`prefix')
    local se = scalar(se_`prefix')
    local p  = scalar(p_`prefix')
    local bstr:  display %9.4f `b'
    local sestr: display %9.4f `se'
    local star ""
    if `p' < 0.01      local star "\sym{***}"
    else if `p' < 0.05 local star "\sym{**}"
    else if `p' < 0.10 local star "\sym{*}"
    * Pad to 21 chars
    return local coef  "      `bstr'`star'"
    return local se    "    (`sestr')         "
end

* Helper: format N with commas
cap program drop fmt_n
program define fmt_n, rclass
    args prefix
    local nval = scalar(n_`prefix')
    local nstr: display %12.0fc `nval'
    local nstr = strtrim("`nstr'")
    return local nobs "`nstr'"
end


tempname fh
file open `fh' using "$appendix/1_tab_all_D1.tex", write replace

* --- Header ---
file write `fh' "\begin{tabular}{l*{4}{c}}" _n
file write `fh' "\hline\hline" _n
file write `fh' "            "
file write `fh' "&\multicolumn{2}{c}{\textbf{US}}"
file write `fh' "&\multicolumn{2}{c}{\textbf{Neighbors}}"
file write `fh' "\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{(1)}"
file write `fh' "&\multicolumn{1}{c}{(2)}"
file write `fh' "&\multicolumn{1}{c}{(3)}"
file write `fh' "&\multicolumn{1}{c}{(4)}\\" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{OLS}"
file write `fh' "&\multicolumn{1}{c}{PPML}"
file write `fh' "&\multicolumn{1}{c}{OLS}"
file write `fh' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh' "\hline" _n

* --- Write one panel (4 columns: US OLS, US PPML, NB OLS, NB PPML) ---
cap program drop write_panel
program define write_panel
    args fh letter title prefix
    * Panel header
    file write `fh' "\multicolumn{5}{l}{\textit{Panel `letter': `title'}}\\[0.5em]" _n

    * Coefficient row
    file write `fh' "D1 Policy $\times$ BWE"
    foreach s in us_ols us nb_ols nb {
        fmt_cell `prefix'_`s'
        file write `fh' "&" (r(coef))
    }
    file write `fh' "\\" _n

    * SE row
    file write `fh' "            "
    foreach s in us_ols us nb_ols nb {
        fmt_cell `prefix'_`s'
        file write `fh' "&" (r(se))
    }
    file write `fh' "\\" _n

    * Observations row
    file write `fh' "[0.5em]" _n
    file write `fh' "Observations"
    foreach s in us_ols us nb_ols nb {
        fmt_n `prefix'_`s'
        local nval = r(nobs)
        file write `fh' "&" _skip(10) "`nval'"
    }
    file write `fh' "\\" _n
end

* --- Panel A: Occurrence ---
write_panel `fh' A Occurrence occ
file write `fh' "[1em]" _n

* --- Panel B: Shannon ---
write_panel `fh' B "Shannon Diversity (H$'$)" sha
file write `fh' "[1em]" _n

* --- Panel C: New Arrivals ---
write_panel `fh' C "New Arrivals" det

* --- FE block ---
file write `fh' "\hline" _n

file write `fh' "Port FE     "
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n

file write `fh' "Year FE     "
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n

file write `fh' "Species FE  "
file write `fh' "&    Panel A" "&    Panel A" "&    Panel A" "&    Panel A"
file write `fh' "\\" _n

file write `fh' "\hline\hline" _n
file write `fh' "\end{tabular}" _n

* Notes as LaTeX comments (include bootstrap p-values)
file write `fh' "% Notes: Each panel reports the coefficient on D1 Policy x BWE" _n
file write `fh' "% from a separate regression." _n
file write `fh' "% Cols 1,3: OLS (reghdfe). Cols 2,4: PPML (ppmlhdfe)." _n
file write `fh' "% OLS: treatment = log(BWE MT + 1). PPML: treatment = BWE (millions MT, levels)." _n
file write `fh' "% US controls (not shown): BWE, vessel arrivals, survey effort, bathymetry, SST." _n
file write `fh' "% Neighbor controls (not shown): BWE, bathymetry, SST." _n
file write `fh' "% Panel A: port-species-year level.  Panels B, C: collapsed to port-year level." _n
file write `fh' "% Standard errors clustered at port level in parentheses." _n
file write `fh' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh'

di as txt "Baseline table: $appendix/1_tab_all_D1.tex"


* ==============================================================================
*   ROBUSTNESS: Neighbors with survey effort control (OLS + PPML)
* ==============================================================================

di as txt ""
di as txt "=== Robustness: Neighbors with survey effort control ==="

* --- Occurrence OLS (log_bwe, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
reghdfe occurence i.policy##c.log_bwe c.year#c.log_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat sv_occ_nb_ols log_bwe

* --- Occurrence PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
ppmlhdfe occurence i.policy##c.bwe c.year#c.bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat sv_occ_nb bwe

* --- Shannon OLS (log_bwe, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (first) shannon survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe shannon i.policy##c.log_bwe c.year#c.log_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sv_sha_nb_ols log_bwe

* --- Shannon PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (first) shannon survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe shannon i.policy##c.bwe c.year#c.bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sv_sha_nb bwe

* --- New Arrivals OLS (log_bwe, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (first) new_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
reghdfe new_arrivals i.policy##c.log_bwe c.year#c.log_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sv_det_nb_ols log_bwe

* --- New Arrivals PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (first) new_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe new_arrivals i.policy##c.bwe c.year#c.bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sv_det_nb bwe


* --- Build robustness panel table (2 columns: NB OLS + NB PPML with survey) ---

tempname fh2
file open `fh2' using "$appendix/1_tab_D1_survey_nb.tex", write replace

* Header
file write `fh2' "\begin{tabular}{l*{2}{c}}" _n
file write `fh2' "\hline\hline" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{2}{c}{\textbf{Neighbors}}"
file write `fh2' "\\\cmidrule(lr){2-3}" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{1}{c}{(1)}"
file write `fh2' "&\multicolumn{1}{c}{(2)}\\" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{1}{c}{OLS}"
file write `fh2' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh2' "\hline" _n

* Helper for 2-col robustness panels
cap program drop write_panel_sv
program define write_panel_sv
    args fh letter title prefix_ols prefix_ppml
    file write `fh' "\multicolumn{3}{l}{\textit{Panel `letter': `title'}}\\[0.5em]" _n

    file write `fh' "D1 Policy $\times$ BWE"
    fmt_cell `prefix_ols'
    file write `fh' "&" (r(coef))
    fmt_cell `prefix_ppml'
    file write `fh' "&" (r(coef))
    file write `fh' "\\" _n

    file write `fh' "            "
    fmt_cell `prefix_ols'
    file write `fh' "&" (r(se))
    fmt_cell `prefix_ppml'
    file write `fh' "&" (r(se))
    file write `fh' "\\" _n

    file write `fh' "[0.5em]" _n
    file write `fh' "Observations"
    fmt_n `prefix_ols'
    local nval = r(nobs)
    file write `fh' "&" _skip(10) "`nval'"
    fmt_n `prefix_ppml'
    local nval = r(nobs)
    file write `fh' "&" _skip(10) "`nval'"
    file write `fh' "\\" _n
end

write_panel_sv `fh2' A Occurrence sv_occ_nb_ols sv_occ_nb
file write `fh2' "[1em]" _n
write_panel_sv `fh2' B "Shannon Diversity (H$'$)" sv_sha_nb_ols sv_sha_nb
file write `fh2' "[1em]" _n
write_panel_sv `fh2' C "New Arrivals" sv_det_nb_ols sv_det_nb

* FE block
file write `fh2' "\hline" _n
file write `fh2' "Port FE     " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh2' "Year FE     " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh2' "Species FE  " "&    Panel A"  "&    Panel A"  "\\" _n
file write `fh2' "Year $\times$ BWE trend" "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh2' "\hline\hline" _n
file write `fh2' "\end{tabular}" _n

* Notes
file write `fh2' "% Robustness: Neighbors regressions with GBIF survey effort control (trend-adjusted)." _n
file write `fh2' "% All regressions include a linear Year x BWE trend interaction." _n
file write `fh2' "% Sample restricted to port-years with positive survey observations." _n
file write `fh2' "% Col 1: OLS (reghdfe). Col 2: PPML (ppmlhdfe)." _n
file write `fh2' "% OLS: treatment = log(BWE MT + 1). PPML: treatment = BWE (millions MT, levels)." _n
file write `fh2' "% Controls (not shown): BWE, Year x BWE, survey effort (levels), bathymetry, SST." _n
file write `fh2' "% Standard errors clustered at port level in parentheses." _n
file write `fh2' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh2'

di as txt "Robustness table: $appendix/1_tab_D1_survey_nb.tex"


* ==============================================================================
*   APPENDIX: Leave-one-out diagnostic for US Panel C (New Arrivals)
*
*   Drops each US port one at a time and re-estimates OLS and PPML.
*   Shows which ports drive the coefficient on Policy x BWE.
* ==============================================================================

di as txt ""
di as txt "=== Leave-one-out: US Panel C ==="

* Prepare collapsed port-year data for the loop
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

* Open output file
tempname fh3
file open `fh3' using "$appendix/1_tab_D1_loo.tex", write replace

file write `fh3' "\begin{tabular}{lcccc}" _n
file write `fh3' "\hline\hline" _n
file write `fh3' "            "
file write `fh3' "&\multicolumn{2}{c}{OLS}"
file write `fh3' "&\multicolumn{2}{c}{PPML}"
file write `fh3' "\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}" _n
file write `fh3' "Dropped Port"
file write `fh3' "&$\hat{\beta}$&(SE)"
file write `fh3' "&$\hat{\beta}$&(SE)"
file write `fh3' "\\" _n
file write `fh3' "\hline" _n

* Full sample reference row
file write `fh3' "\textit{Full sample}"
file write `fh3' "&" %9.4f (scalar(b_det_us_ols))
file write `fh3' "&(" %9.4f (scalar(se_det_us_ols)) ")"
file write `fh3' "&" %9.4f (scalar(b_det_us))
file write `fh3' "&(" %9.4f (scalar(se_det_us)) ")"
file write `fh3' "\\" _n
file write `fh3' "\hline" _n

* Loop over ports
levelsof arrival_port_official, local(ports)
foreach p of local ports {
    * OLS (log_bwe)
    qui reghdfe new_arrivals i.policy##c.log_bwe n_arrivals survey ///
        mean_bathymetry mean_sst if arrival_port_official != "`p'", ///
        ab(FE_i FE_t) vce(cluster FE_i)
    local b_ols  = _b[1.policy#c.log_bwe]
    local se_ols = _se[1.policy#c.log_bwe]

    * PPML (bwe levels, capture in case of convergence failure)
    local b_ppml  = .
    local se_ppml = .
    capture ppmlhdfe new_arrivals i.policy##c.bwe n_arrivals survey ///
        mean_bathymetry mean_sst if arrival_port_official != "`p'", ///
        ab(FE_i FE_t) vce(cluster FE_i)
    if _rc == 0 {
        local b_ppml  = _b[1.policy#c.bwe]
        local se_ppml = _se[1.policy#c.bwe]
    }

    * Write row
    file write `fh3' "`p'"
    file write `fh3' "&" %9.4f (`b_ols')
    file write `fh3' "&(" %9.4f (`se_ols') ")"
    if `b_ppml' != . {
        file write `fh3' "&" %9.4f (`b_ppml')
        file write `fh3' "&(" %9.4f (`se_ppml') ")"
    }
    else {
        file write `fh3' "&---&---"
    }
    file write `fh3' "\\" _n

    di as txt "  Drop `p': OLS b=" %9.4f `b_ols' "  PPML b=" %9.4f `b_ppml'
}

file write `fh3' "\hline\hline" _n
file write `fh3' "\end{tabular}" _n

* Notes
file write `fh3' "% Leave-one-out diagnostic for US Panel C (New Arrivals)." _n
file write `fh3' "% Each row drops one US port and re-estimates the regression." _n
file write `fh3' "% OLS: reghdfe with port + year FE, clustered at port level." _n
file write `fh3' "% PPML: ppmlhdfe with port + year FE, clustered at port level." _n
file write `fh3' "% OLS: treatment = log(BWE MT + 1). PPML: treatment = BWE (millions MT, levels)." _n
file write `fh3' "% Controls: BWE, vessel arrivals, survey effort, bathymetry, SST." _n
file write `fh3' "% --- indicates PPML convergence failure." _n

file close `fh3'

di as txt "LOO table: $appendix/1_tab_D1_loo.tex"


* --- Clean up -----------------------------------------------------------------
cap erase "$processed\D1_estimation.dta"

di as txt ""
di as txt "=== D1 estimation complete ==="
di as txt "Baseline table: $appendix/1_tab_all_D1.tex"
di as txt "Robustness:  $appendix/1_tab_D1_survey_nb.tex"
di as txt "LOO table:   $appendix/1_tab_D1_loo.tex"
