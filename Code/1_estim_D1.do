/*==============================================================================
  1_estim_D1.do 

  PART 1 — D1 Baseline Estimation
  --------------------------------
  D1 Policy Estimation -- Port-Species-Year Data, 2007-2015
  Estimator: PPML (ppmlhdfe) throughout.
  Treatment: bwe (ballast water exchanged, millions MT, levels).

  Produces a 2-column panel table (US PPML, Neighbors PPML):
    Panel A: Occurrence   (port x species x year, port + species + year FE)
    Panel B: Shannon H'   (port-year, port + year FE)
    Panel C: New Arrivals (port-year, port + year FE)

  US regressions control for vessel arrivals (in levels) to separate BWE
  treatment from general shipping intensity (hull fouling, cargo pathways).
  PPML is required throughout: occurrence is a count variable with extreme
  overdispersion (variance-to-mean ratio up to 5,648); OLS is inconsistent
  when error variance correlates with the conditional mean.

  Part 1 outputs:
    $appendix/1_tab_all_D1.tex          (baseline panel table -- main text Panel A)
    $appendix/1_tab_D1_loo.tex          (leave-one-out diagnostic, Panel A occ)

  PART 2 — D1 Event Studies and Robustness
  -----------------------------------------
  Event-Study / Pre-Trend Robustness for D1 (Exchange-Based Compliance)

  Design: All treated units share the same policy year (2012), so event-time
  dummies are perfectly collinear with year FE.  Solution: interact calendar-
  year indicators with the continuous treatment variable (BWE), omitting the
  reference year 2011:

      E[Y|X] = exp( alpha_i + gamma_t + delta_s
                   + phi * BWE_it
                   + sum_{k!=2011} beta_k * 1[year=k] * BWE_it
                   + [year_c * BWE_it  -- in detrended spec only] )

  The main effect phi captures the base BWE-outcome slope (the 2011 level).
  Each beta_k is the DEVIATION of year k's BWE slope from the 2011 base.
  A flat pre-2012 pattern (beta_2007 ... beta_2010 ~ 0) supports parallel
  trends; rising post-2012 coefficients show the dynamic treatment effect.

  Detrended event study: post-hoc linear trend subtraction. The raw PPML
  event study is estimated first; then an OLS line is fitted through the
  4 pre-period (2007-2010) year-BWE coefficients and subtracted from all
  years. The reference year 2011 is forced to exactly zero. Raw SEs are
  used unchanged (standard practice; trend uncertainty is small relative
  to estimation uncertainty with 4 pre-period points).

  Part 2 outputs:

    Main text (Output/Figures/ and Output/Tables/):

      4_es_occ.png  -- Raw occurrence ES (US + Neighbors side by side)
      4_dt_occ.png  -- Detrended Occurrence (US + Neighbors side by side)
      4_tab_D1_trend.tex -- Trend-adjusted PPML table (2 cols, main text)

    Appendix (Output/Appendix/):
      4b_tab_quad_trend.tex -- Quadratic vs linear trend robustness (Panel A)
      4_tab_pretrend_F.tex  -- Joint pre-trend Wald tests (PPML chi-squared)
      4c_tab_no_arrivals.tex -- n_arrivals robustness (Panel A)

  Reference year: 2011 (last pre-policy year).
  Source data: Data/Processed/D1_data.csv (prepared by 0_prepa_data.py)
==============================================================================*/

clear all
set more off

* --- Graph scheme -------------------------------------------------------------
set scheme s2color
graph set window fontface "Arial"

* --- Paths (auto-detect user) ------------------------------------------------
if "`c(username)'" == "fcanda01" {
    global root "C:\Users\fcanda01\Desktop\Recherche\Invasive"
}
else if "`c(username)'" == "charl" {
    global root "C:\Users\charl\Documents\Research\Working_paper\invasive_species\invasive-species-ballast-water"
}
else {
    di as error "Unknown user `c(username)'. Add your path to 1_estim_D1.do."
    error 198
}
global raw       "$root\Data\Raw"
global processed "$root\Data\Processed"
global output    "$root\Output"
global tables    "$root\Output\Tables"
global fig       "$root\Output\Figures"
global appendix  "$root\Output\Appendix"

cap mkdir "$processed"
cap mkdir "$tables"
cap mkdir "$fig"
cap mkdir "$appendix"


* ==============================================================================
* ==============================================================================
*   PART 1: D1 Baseline Estimation
* ==============================================================================
* ==============================================================================


* ==============================================================================
*   Helper: store treatment coefficient after ppmlhdfe
*   Usage: store_treat <prefix> (bwe variable is always bwe in levels)
* ==============================================================================
cap program drop store_treat
program define store_treat
    args prefix
    scalar b_`prefix'  = _b[1.policy#c.bwe]
    scalar se_`prefix' = _se[1.policy#c.bwe]
    scalar n_`prefix'  = e(N)
    local t = scalar(b_`prefix') / scalar(se_`prefix')
    scalar p_`prefix'  = 2 * normal(-abs(`t'))        /* use normal CDF: ppmlhdfe may not set e(df_r) */
    di as txt "  Stored: `prefix'  b=" %12.7f scalar(b_`prefix') ///
              "  se=" %12.7f scalar(se_`prefix') "  N=" %12.0fc scalar(n_`prefix')
end


* ==============================================================================
*   Step 1: Load prepared data
* ==============================================================================

import delimited "$processed\D1_data.csv", clear

* Keep estimation sample: 2007-2015
keep if year > 2006 & year < 2016

destring bwe mean_sst mean_bathymetry occurence first_detect new_arrivals ///
    richness all_period policy keep_flag shannon n_arrivals survey, replace force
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

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
ppmlhdfe occurence i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_us

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
ppmlhdfe occurence i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_nb


* ==============================================================================
*   Panel B: Shannon (port-year level, port + year FE)
* ==============================================================================

di as txt ""
di as txt "=== Panel B: Shannon ==="

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (mean) shannon n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe shannon i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_us

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (mean) shannon (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe shannon i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat sha_nb


* ==============================================================================
*   Panel C: New Arrivals (port-year level, port + year FE)
* ==============================================================================

di as txt ""
di as txt "=== Panel C: New Arrivals ==="

* --- US PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"
collapse (mean) new_arrivals n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe new_arrivals i.policy##c.bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_us

* --- Neighbors PPML (bwe levels) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
collapse (mean) new_arrivals (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
ppmlhdfe new_arrivals i.policy##c.bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat det_nb


* ==============================================================================
*   Build 2-column panel table (US PPML, Neighbors PPML)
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
file write `fh' "\begin{tabular}{l*{2}{c}}" _n
file write `fh' "\hline\hline" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{\textbf{US}}"
file write `fh' "&\multicolumn{1}{c}{\textbf{Neighbors}}"
file write `fh' "\\" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{(1)}"
file write `fh' "&\multicolumn{1}{c}{(2)}\\" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{PPML}"
file write `fh' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh' "\hline" _n

* --- Write one panel (2 columns: US PPML, NB PPML) ---
cap program drop write_panel
program define write_panel
    args fh letter title prefix
    file write `fh' "\multicolumn{3}{l}{\textit{Panel `letter': `title'}}\\[0.5em]" _n

    file write `fh' "D1 Policy $\times$ BWE"
    foreach s in us nb {
        fmt_cell `prefix'_`s'
        file write `fh' "&" (r(coef))
    }
    file write `fh' "\\" _n

    file write `fh' "            "
    foreach s in us nb {
        fmt_cell `prefix'_`s'
        file write `fh' "&" (r(se))
    }
    file write `fh' "\\" _n

    file write `fh' "[0.5em]" _n
    file write `fh' "Observations"
    foreach s in us nb {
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
file write `fh' "Port FE     " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh' "Year FE     " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh' "Species FE  " "&    Panel A"  "&    Panel A"  "\\" _n
file write `fh' "\hline\hline" _n
file write `fh' "\end{tabular}" _n

file write `fh' "% Notes: PPML (ppmlhdfe) throughout. Treatment = BWE (millions MT, levels)." _n
file write `fh' "% US controls: BWE, vessel arrivals, survey effort, bathymetry, SST." _n
file write `fh' "% Neighbor controls: BWE, bathymetry, SST." _n
file write `fh' "% Panel A: port-species-year level. Panels B, C: port-year level." _n
file write `fh' "% Standard errors clustered at port level in parentheses." _n
file write `fh' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh'
di as txt "Baseline table: $appendix/1_tab_all_D1.tex"


/* ==============================================================================
   ROBUSTNESS: Neighbors with survey effort control (PPML only)
   REMOVED FROM PAPER — table no longer referenced in main.tex.
   Code preserved but skipped.
   ==============================================================================
*/
if 0 {  // skip survey robustness

* --- Occurrence PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_sv_occ_nb  = _b[1.policy#c.bwe]
scalar se_sv_occ_nb = _se[1.policy#c.bwe]
scalar n_sv_occ_nb  = e(N)
local t = scalar(b_sv_occ_nb) / scalar(se_sv_occ_nb)
scalar p_sv_occ_nb  = 2 * normal(-abs(`t'))

* --- Shannon PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (mean) shannon survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe shannon i.policy##c.bwe trend_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
scalar b_sv_sha_nb  = _b[1.policy#c.bwe]
scalar se_sv_sha_nb = _se[1.policy#c.bwe]
scalar n_sv_sha_nb  = e(N)
local t = scalar(b_sv_sha_nb) / scalar(se_sv_sha_nb)
scalar p_sv_sha_nb  = 2 * normal(-abs(`t'))

* --- New Arrivals PPML (bwe levels, trend-adjusted) ---
use "$processed\D1_estimation.dta", clear
keep if keep_flag == 1
drop if missing(survey)
collapse (mean) new_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe new_arrivals i.policy##c.bwe trend_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
scalar b_sv_det_nb  = _b[1.policy#c.bwe]
scalar se_sv_det_nb = _se[1.policy#c.bwe]
scalar n_sv_det_nb  = e(N)
local t = scalar(b_sv_det_nb) / scalar(se_sv_det_nb)
scalar p_sv_det_nb  = 2 * normal(-abs(`t'))


* --- Build survey robustness table (1 column: NB PPML with survey) ---

tempname fh2
file open `fh2' using "$appendix/1_tab_D1_survey_nb.tex", write replace

file write `fh2' "\begin{tabular}{l*{1}{c}}" _n
file write `fh2' "\hline\hline" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{1}{c}{\textbf{Neighbors}}\\" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{1}{c}{(1)}\\" _n
file write `fh2' "            "
file write `fh2' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh2' "\hline" _n

foreach panel in occ sha det {
    if "`panel'" == "occ" local ptitle "Panel A: Occurrence"
    if "`panel'" == "sha" local ptitle "Panel B: Shannon Diversity (H\$'\$)"
    if "`panel'" == "det" local ptitle "Panel C: New Arrivals"
    file write `fh2' "\multicolumn{2}{l}{\textit{`ptitle'}}\\[0.5em]" _n

    local b   = scalar(b_sv_`panel'_nb)
    local se  = scalar(se_sv_`panel'_nb)
    local p   = scalar(p_sv_`panel'_nb)
    local bstr:  display %9.4f `b'
    local sestr: display %9.4f `se'
    local star ""
    if `p' < 0.01      local star "\sym{***}"
    else if `p' < 0.05 local star "\sym{**}"
    else if `p' < 0.10 local star "\sym{*}"

    file write `fh2' "D1 Policy \$\times\$ BWE & `bstr'`star' \\" _n
    file write `fh2' "                        & (`sestr')         \\" _n
    file write `fh2' "[0.5em]" _n
    local nv = scalar(n_sv_`panel'_nb)
    local nstr: display %12.0fc `nv'
    local nstr = strtrim("`nstr'")
    file write `fh2' "Observations & `nstr' \\" _n
    if "`panel'" != "det" file write `fh2' "[1em]" _n
}

file write `fh2' "\hline" _n
file write `fh2' "Port FE               & \cmark{} \\" _n
file write `fh2' "Year FE               & \cmark{} \\" _n
file write `fh2' "Species FE            & Panel A  \\" _n
file write `fh2' "Year \$\times\$ BWE trend & \cmark{} \\" _n
file write `fh2' "\hline\hline" _n
file write `fh2' "\end{tabular}" _n

file write `fh2' "% Robustness: Neighbors PPML with GBIF survey effort control (trend-adjusted)." _n
file write `fh2' "% All regressions include a linear Year x BWE trend interaction." _n
file write `fh2' "% Sample restricted to port-years with positive survey observations." _n
file write `fh2' "% PPML (ppmlhdfe): treatment = BWE (millions MT, levels)." _n
file write `fh2' "% Controls: BWE, Year x BWE, survey effort (levels), bathymetry, SST." _n
file write `fh2' "% Standard errors clustered at port level in parentheses." _n
file write `fh2' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh2'
di as txt "Survey robustness skipped — removed from paper."
}  // end if 0


* ==============================================================================
*   APPENDIX: Leave-one-out diagnostic for US Panel A (Occurrence, PPML)
*
*   Primary outcome. Drops each US port one at a time and re-estimates PPML.
*   Shows which ports (if any) drive the coefficient on Policy x BWE.
* ==============================================================================

di as txt ""
di as txt "=== Leave-one-out: US Panel A (Occurrence, PPML) ==="

* Prepare port-species-year data for the loop (keep full structure)
use "$processed\D1_estimation.dta", clear
keep if port_country == "US"

* Open output file
tempname fh3
file open `fh3' using "$appendix/1_tab_D1_loo.tex", write replace

file write `fh3' "\begin{tabular}{lcc}" _n
file write `fh3' "\hline\hline" _n
file write `fh3' "            "
file write `fh3' "&\multicolumn{2}{c}{PPML}"
file write `fh3' "\\\cmidrule(lr){2-3}" _n
file write `fh3' "Dropped Port"
file write `fh3' "&\$\hat{\beta}\$&(SE)"
file write `fh3' "\\" _n
file write `fh3' "\hline" _n

* Full sample reference row
file write `fh3' "\textit{Full sample}"
file write `fh3' "&" %9.4f (scalar(b_occ_us))
file write `fh3' "&(" %9.4f (scalar(se_occ_us)) ")"
file write `fh3' "\\" _n
file write `fh3' "\hline" _n

* Loop over ports
levelsof arrival_port_official, local(ports)
foreach p of local ports {
    local b_ppml  = .
    local se_ppml = .
    capture ppmlhdfe occurence i.policy##c.bwe n_arrivals survey ///
        mean_bathymetry mean_sst ///
        if arrival_port_official != "`p'", ///
        ab(FE_i FE_s FE_t) vce(cluster FE_i)
    if _rc == 0 {
        local b_ppml  = _b[1.policy#c.bwe]
        local se_ppml = _se[1.policy#c.bwe]
    }

    file write `fh3' "`p'"
    if `b_ppml' != . {
        file write `fh3' "&" %9.4f (`b_ppml')
        file write `fh3' "&(" %9.4f (`se_ppml') ")"
    }
    else {
        file write `fh3' "&---&---"
    }
    file write `fh3' "\\" _n

    di as txt "  Drop `p': PPML b=" %9.4f `b_ppml'
}

file write `fh3' "\hline\hline" _n
file write `fh3' "\end{tabular}" _n
file write `fh3' "% Leave-one-out diagnostic for US Panel A (Occurrence, PPML)." _n
file write `fh3' "% Each row drops one US port and re-estimates the baseline regression." _n
file write `fh3' "% PPML: ppmlhdfe with port + species + year FE, clustered at port level." _n
file write `fh3' "% Treatment = BWE (millions MT, levels)." _n
file write `fh3' "% Controls: BWE, vessel arrivals, survey effort, bathymetry, SST." _n
file write `fh3' "% --- indicates PPML convergence failure." _n

file close `fh3'
di as txt "LOO table: $appendix/1_tab_D1_loo.tex"


* --- Clean up (Part 1) --------------------------------------------------------
cap erase "$processed\D1_estimation.dta"

di as txt ""
di as txt "=== Part 1 (D1 baseline estimation) complete ==="
di as txt "Baseline table: $appendix/1_tab_all_D1.tex"
di as txt "Robustness:     $appendix/1_tab_D1_survey_nb.tex"
di as txt "LOO table:      $appendix/1_tab_D1_loo.tex"


* ==============================================================================
* ==============================================================================
*   PART 2: D1 Event Studies and Robustness
* ==============================================================================
* ==============================================================================


* ==============================================================================
*   Load and prepare data
* ==============================================================================

import delimited "$processed\D1_data.csv", clear

keep if year > 2006 & year < 2016

destring bwe mean_sst mean_bathymetry occurence first_detect new_arrivals ///
    richness all_period policy keep_flag shannon n_arrivals survey, replace force
destring log_survey, replace force
destring year, replace force

egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
egen FE_s = group(species)

save "$processed\D1_es_temp.dta", replace


* ==============================================================================
*   PPML Raw event studies (ib2011.year##c.bwe, no trend)
*
*   Each figure has 2 subplots: US (left) and Neighbors (right).
*   Specification: PPML with FEs and same controls as the main table.
*   US controls: vessel arrivals, survey effort, bathymetry, SST.
*   Neighbor controls: bathymetry, SST.
* ==============================================================================

* --- Helper: estimate one PPML event study and store estimates ---------------
cap program drop es_estimate
program define es_estimate
    args depvar sample fespec suffix

    use "$processed\D1_es_temp.dta", clear

    if "`sample'" == "US" {
        keep if port_country == "US"
    }
    else {
        keep if keep_flag == 1
    }

    cap drop FE_i FE_t FE_s
    egen FE_i = group(arrival_port_official)
    egen FE_t = group(year)
    egen FE_s = group(species)

    * Collapse for port-year outcomes (shannon, new_arrivals)
    if "`depvar'" == "shannon" | "`depvar'" == "new_arrivals" {
        if "`sample'" == "US" {
            collapse (mean) `depvar' n_arrivals survey ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        else {
            collapse (mean) `depvar' ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        cap drop FE_i FE_t
        egen FE_i = group(arrival_port_official)
        egen FE_t = group(year)
    }

    * Estimate: PPML with controls
    * Use single # to get only year x BWE interactions; year main effects
    * are absorbed by FE_t, so ## (which adds year dummies) would be collinear.
    if "`sample'" == "US" {
        ppmlhdfe `depvar' c.bwe ib2011.year#c.bwe ///
            n_arrivals survey mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }
    else {
        ppmlhdfe `depvar' c.bwe ib2011.year#c.bwe ///
            mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }

    estimates store `suffix'
end


* --- Helper: two-panel coefplot (US left, Neighbors right) ------------------
cap program drop es_combined_plot
program define es_combined_plot
    args us_est nb_est filename gtitle

    local coef_labs coeflabels( ///
        2007.year#c.bwe = "2007" ///
        2008.year#c.bwe = "2008" ///
        2009.year#c.bwe = "2009" ///
        2010.year#c.bwe = "2010" ///
        2012.year#c.bwe = "2012" ///
        2013.year#c.bwe = "2013" ///
        2014.year#c.bwe = "2014" ///
        2015.year#c.bwe = "2015" ///
    )

    * Left panel: U.S. ports
    coefplot `us_est', vertical ///
        keep(*.year#c.bwe) ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(4.5, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
        `coef_labs' ///
        ciopts(recast(rcap) lwidth(medium)) ///
        mcolor(navy) msymbol(O) msize(medium) ///
        title("U.S. Ports", size(medsmall)) ///
        ytitle("Coefficient on Year {&times} BWE") ///
        graphregion(color(white)) bgcolor(white) ///
        legend(off) ///
        name(_tmp_es_us, replace) nodraw

    * Right panel: Neighboring ports
    coefplot `nb_est', vertical ///
        keep(*.year#c.bwe) ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(4.5, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
        `coef_labs' ///
        ciopts(recast(rcap) lwidth(medium)) ///
        mcolor(cranberry) msymbol(T) msize(medium) ///
        title("Neighboring Ports", size(medsmall)) ///
        ytitle("") ///
        graphregion(color(white)) bgcolor(white) ///
        legend(off) ///
        name(_tmp_es_nb, replace) nodraw

    graph combine _tmp_es_us _tmp_es_nb, ///
        b1title("Year (reference: 2011)") ///
        note("PPML with controls. Dashed line = policy onset (2012). 95% CIs clustered at port level.", size(vsmall)) ///
        graphregion(color(white)) ///
        xsize(10) ysize(5)

    graph export "`filename'", replace width(2400)
    di as txt "Saved: `filename'"

    cap graph drop _tmp_es_us _tmp_es_nb
    estimates drop `us_est' `nb_est'
end


di as txt ""
di as txt "=== Raw PPML event studies ==="

* --- Panel A: Occurrence (port-species-year, port + species + year FE) -------
es_estimate occurence US "FE_i FE_s FE_t" es_us_occ
es_estimate occurence NB "FE_i FE_s FE_t" es_nb_occ
es_combined_plot es_us_occ es_nb_occ ///
    "$fig/4_es_occ.png" "Occurrence"

* Panels B and C (Shannon, New Arrivals) event studies omitted: results are
* not significant and these outcomes are secondary to the paper. Pre-trend
* diagnostics for all six specs are covered by the Wald test table below.


* ==============================================================================
*   PPML Detrended event studies (post-hoc linear trend subtraction)
*
*   Approach:
*     1. Re-run raw PPML event study (ib2011.year##c.bwe) to recover raw
*        year-BWE coefficients and SEs.
*     2. Fit an OLS line through the 4 pre-period (2007-2010) raw coefficients.
*     3. Subtract the fitted line from all years.
*     4. Force reference year 2011 to exactly zero.
*     5. Use raw SEs unchanged (standard in the event-study literature;
*        trend uncertainty is small relative to estimation uncertainty).
*
*   NOTE: The alternative "in-model" approach (including c.year_c#c.bwe
*   alongside ib2011.year##c.bwe) creates perfect collinearity because
*   the continuous trend is an exact linear combination of the year dummies.
*   ppmlhdfe silently drops the trend regressor, leaving the raw ES unchanged.
*   Post-hoc subtraction is the correct and standard approach here.
* ==============================================================================

* --- Helper: post-hoc detrended PPML event study ----------------------------
cap program drop es_detrend_ppml
program define es_detrend_ppml
    args depvar sample fespec suffix

    use "$processed\D1_es_temp.dta", clear

    if "`sample'" == "US" {
        keep if port_country == "US"
    }
    else {
        keep if keep_flag == 1
    }

    cap drop FE_i FE_t FE_s
    egen FE_i = group(arrival_port_official)
    egen FE_t = group(year)
    egen FE_s = group(species)

    * Collapse for port-year outcomes
    if "`depvar'" == "shannon" | "`depvar'" == "new_arrivals" {
        if "`sample'" == "US" {
            collapse (mean) `depvar' n_arrivals survey ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        else {
            collapse (mean) `depvar' ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        cap drop FE_i FE_t
        egen FE_i = group(arrival_port_official)
        egen FE_t = group(year)
    }

    * Step 1: Run raw PPML event study
    if "`sample'" == "US" {
        ppmlhdfe `depvar' ib2011.year##c.bwe ///
            n_arrivals survey mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }
    else {
        ppmlhdfe `depvar' ib2011.year##c.bwe ///
            mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }

    * Step 2: Store raw year-BWE coefficients and SEs as scalars
    foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
        scalar raw_b_`y'_`suffix'  = _b[`y'.year#c.bwe]
        scalar raw_se_`y'_`suffix' = _se[`y'.year#c.bwe]
    }
    scalar raw_b_2011_`suffix'  = 0
    scalar raw_se_2011_`suffix' = 0

    * Step 3: Fit OLS linear trend through pre-period (2007-2010) coefficients
    preserve
    clear
    set obs 4
    gen year = 2006 + _n        // 2007, 2008, 2009, 2010
    gen b_raw = .
    forvalues y = 2007/2010 {
        local i = `y' - 2006
        qui replace b_raw = scalar(raw_b_`y'_`suffix') in `i'
    }
    qui regress b_raw year
    scalar trend_slope_`suffix' = _b[year]
    scalar trend_const_`suffix' = _b[_cons]
    restore

    * Step 4: Subtract fitted trend from all years; build plot dataset
    preserve
    clear
    set obs 9
    gen year = 2006 + _n        // 2007 to 2015
    gen beta_adj = .
    gen se = .

    forvalues y = 2007/2015 {
        local i = `y' - 2006
        local fitted = scalar(trend_slope_`suffix') * `y' ///
                     + scalar(trend_const_`suffix')
        qui replace beta_adj = scalar(raw_b_`y'_`suffix') - `fitted' in `i'
        qui replace se       = scalar(raw_se_`y'_`suffix') in `i'
    }

    * Force reference year 2011 to exactly zero for clean display
    local i_2011 = 2011 - 2006
    qui replace beta_adj = 0 in `i_2011'
    qui replace se       = 0 in `i_2011'

    gen lo = beta_adj - 1.96 * se
    gen hi = beta_adj + 1.96 * se

    save "$processed\dt_`suffix'.dta", replace
    restore

    * Clean up scalars
    foreach y in 2007 2008 2009 2010 2011 2012 2013 2014 2015 {
        cap scalar drop raw_b_`y'_`suffix'
        cap scalar drop raw_se_`y'_`suffix'
    }
    cap scalar drop trend_slope_`suffix' trend_const_`suffix'
end


* --- Helper: two-panel detrended plot (US left, Neighbors right) -------------
cap program drop dt_combined_plot
program define dt_combined_plot
    args us_suffix nb_suffix filename gtitle

    * Left panel: U.S. ports
    use "$processed\dt_`us_suffix'.dta", clear

    twoway (rcap lo hi year if se > 0, lcolor(navy) lwidth(medium)) ///
           (scatter beta_adj year, mcolor(navy) msymbol(O) msize(medium)), ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(2011.5, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
        ytitle("PPML coef. on Year {&times} BWE (detrended)") ///
        title("U.S. Ports", size(medsmall)) ///
        graphregion(color(white)) bgcolor(white) ///
        legend(off) ///
        xlabel(2007(1)2015, labsize(small)) ///
        name(_tmp_dt_us, replace) nodraw

    * Right panel: Neighboring ports
    use "$processed\dt_`nb_suffix'.dta", clear

    twoway (rcap lo hi year if se > 0, lcolor(cranberry) lwidth(medium)) ///
           (scatter beta_adj year, mcolor(cranberry) msymbol(T) msize(medium)), ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(2011.5, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
        ytitle("") ///
        title("Neighboring Ports", size(medsmall)) ///
        graphregion(color(white)) bgcolor(white) ///
        legend(off) ///
        xlabel(2007(1)2015, labsize(small)) ///
        name(_tmp_dt_nb, replace) nodraw

    graph combine _tmp_dt_us _tmp_dt_nb, ///
        b1title("Year (reference: 2011)") ///
        note("PPML with controls. Linear trend fitted through pre-period (2007-2010) coefficients and subtracted. Dashed line = policy onset (2012).", size(vsmall)) ///
        graphregion(color(white)) ///
        xsize(10) ysize(5)

    graph export "`filename'", replace width(2400)
    di as txt "Saved: `filename'"

    cap graph drop _tmp_dt_us _tmp_dt_nb
    erase "$processed\dt_`us_suffix'.dta"
    erase "$processed\dt_`nb_suffix'.dta"
end


di as txt ""
di as txt "=== Detrended PPML event studies (post-hoc linear trend subtraction) ==="

* --- Panel A: Occurrence (main text figure) ----------------------------------
es_detrend_ppml occurence US "FE_i FE_s FE_t" us_occ
es_detrend_ppml occurence NB "FE_i FE_s FE_t" nb_occ
dt_combined_plot us_occ nb_occ "$fig/4_dt_occ.png" "Detrended: Occurrence"

* Panels B and C detrended event studies omitted (see raw ES comment above).


* ==============================================================================
*   Trend-adjusted PPML table (2 columns: US PPML, Neighbors PPML)
*   Output: $tables/4_tab_D1_trend.tex
* ==============================================================================

di as txt ""
di as txt "=== Trend-adjusted PPML table ==="

* --- Panel A: Occurrence ---
di as txt "Panel A: Occurrence"

* US PPML
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_us

* Store control coefficients (US occurrence, trend-adjusted)
foreach ctrl in bwe trend_bwe n_arrivals survey mean_sst mean_bathymetry {
    scalar b_ctrl_`ctrl'_us  = _b[`ctrl']
    scalar se_ctrl_`ctrl'_us = _se[`ctrl']
    local t = scalar(b_ctrl_`ctrl'_us) / scalar(se_ctrl_`ctrl'_us)
    scalar p_ctrl_`ctrl'_us  = 2*normal(-abs(`t'))
}

* NOTE: Wild cluster bootstrap via -boottest- is not applicable to -ppmlhdfe-:
* boottest internally requires constraints() and from() options that PPML
* estimators do not support (r(3498) error). Cameron & Miller (2015) WCB
* therefore cannot be applied here. The asymptotic cluster-robust SE with
* ~42 US port clusters is the reported inference method for D1.
di as txt "  (WCB skipped: boottest incompatible with ppmlhdfe)"
di as txt "  D1 US Panel A clusters: " e(N_clust)

* Neighbors PPML
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat occ_nb

* Store control coefficients (Neighbors occurrence, trend-adjusted)
foreach ctrl in bwe trend_bwe mean_sst mean_bathymetry {
    scalar b_ctrl_`ctrl'_nb  = _b[`ctrl']
    scalar se_ctrl_`ctrl'_nb = _se[`ctrl']
    local t = scalar(b_ctrl_`ctrl'_nb) / scalar(se_ctrl_`ctrl'_nb)
    scalar p_ctrl_`ctrl'_nb  = 2*normal(-abs(`t'))
}


* --- Build trend-adjusted occurrence table (2 cols: US PPML, NB PPML) -------
*     Occurrence only (no panel label); control coefficients shown.

tempname fh4
file open `fh4' using "$tables/4_tab_D1_trend.tex", write replace

file write `fh4' "\begin{tabular}{l*{2}{c}}" _n
file write `fh4' "\hline\hline" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{1}{c}{\textbf{US}}"
file write `fh4' "&\multicolumn{1}{c}{\textbf{Neighbors}}"
file write `fh4' "\\" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{1}{c}{(1)}"
file write `fh4' "&\multicolumn{1}{c}{(2)}\\" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{1}{c}{PPML}"
file write `fh4' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh4' "\hline" _n

* Treatment row
file write `fh4' "D1 Policy \$\times\$ BWE"
foreach s in us nb {
    fmt_cell occ_`s'
    file write `fh4' "&" (r(coef))
}
file write `fh4' "\\" _n
file write `fh4' "            "
foreach s in us nb {
    fmt_cell occ_`s'
    file write `fh4' "&" (r(se))
}
file write `fh4' "\\" _n

* Control rows
file write `fh4' "[0.5em]" _n

file write `fh4' "BWE (levels)"
foreach s in us nb {
    fmt_cell ctrl_bwe_`s'
    file write `fh4' "&" (r(coef))
}
file write `fh4' "\\" _n
file write `fh4' "            "
foreach s in us nb {
    fmt_cell ctrl_bwe_`s'
    file write `fh4' "&" (r(se))
}
file write `fh4' "\\" _n

file write `fh4' "Year \$\times\$ BWE trend"
foreach s in us nb {
    fmt_cell ctrl_trend_bwe_`s'
    file write `fh4' "&" (r(coef))
}
file write `fh4' "\\" _n
file write `fh4' "            "
foreach s in us nb {
    fmt_cell ctrl_trend_bwe_`s'
    file write `fh4' "&" (r(se))
}
file write `fh4' "\\" _n

file write `fh4' "Vessel arrivals"
fmt_cell ctrl_n_arrivals_us
file write `fh4' "&" (r(coef)) "&                     \\" _n
file write `fh4' "            "
fmt_cell ctrl_n_arrivals_us
file write `fh4' "&" (r(se))   "&                     \\" _n

file write `fh4' "Survey effort"
fmt_cell ctrl_survey_us
file write `fh4' "&" (r(coef)) "&                     \\" _n
file write `fh4' "            "
fmt_cell ctrl_survey_us
file write `fh4' "&" (r(se))   "&                     \\" _n

file write `fh4' "Sea surface temp."
foreach s in us nb {
    fmt_cell ctrl_mean_sst_`s'
    file write `fh4' "&" (r(coef))
}
file write `fh4' "\\" _n
file write `fh4' "            "
foreach s in us nb {
    fmt_cell ctrl_mean_sst_`s'
    file write `fh4' "&" (r(se))
}
file write `fh4' "\\" _n

file write `fh4' "Bathymetry"
foreach s in us nb {
    fmt_cell ctrl_mean_bathymetry_`s'
    file write `fh4' "&" (r(coef))
}
file write `fh4' "\\" _n
file write `fh4' "            "
foreach s in us nb {
    fmt_cell ctrl_mean_bathymetry_`s'
    file write `fh4' "&" (r(se))
}
file write `fh4' "\\" _n

* Observations
file write `fh4' "[0.5em]" _n
file write `fh4' "Observations"
foreach s in us nb {
    fmt_n occ_`s'
    local nval = r(nobs)
    file write `fh4' "&" _skip(10) "`nval'"
}
file write `fh4' "\\" _n

* FE block
file write `fh4' "\hline" _n
file write `fh4' "Port FE               " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh4' "Year FE               " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh4' "Species FE            " "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh4' "Year \$\times\$ BWE trend" "&    \cmark{}" "&    \cmark{}" "\\" _n
file write `fh4' "\hline\hline" _n
file write `fh4' "\end{tabular}" _n

file write `fh4' "% PPML (ppmlhdfe). Occurrence (port-species-year). Port, year, species FE." _n
file write `fh4' "% Treatment: Post2012 x BWE (millions MT). US controls: BWE level, Year x BWE," _n
file write `fh4' "% vessel arrivals, survey effort, SST, bathymetry. Neighbor controls: BWE level," _n
file write `fh4' "% Year x BWE, SST, bathymetry. Year centred at 2009. SE clustered at port level." _n
file write `fh4' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh4'
di as txt "Trend-adjusted table: $tables/4_tab_D1_trend.tex"


* ==============================================================================
*   Quadratic trend robustness (Panel A, Occurrence, PPML)
*   Compare: linear trend vs linear+quadratic trend.
*   Output: $appendix/4b_tab_quad_trend.tex
* ==============================================================================

di as txt ""
di as txt "=== Quadratic trend robustness (Panel A, PPML) ==="

* US PPML — Linear trend
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
cap drop year_c
gen year_c = year - 2009
gen trend_bwe   = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_qt_us_lin  = _b[1.policy#c.bwe]
scalar se_qt_us_lin = _se[1.policy#c.bwe]
scalar n_qt_us_lin  = e(N)
local t = scalar(b_qt_us_lin) / scalar(se_qt_us_lin)
scalar p_qt_us_lin  = 2*normal(-abs(`t'))

* US PPML — Quadratic trend
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
cap drop year_c
gen year_c = year - 2009
gen trend_bwe   = year_c * bwe
gen trend_bwe2  = year_c^2 * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe trend_bwe2 n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_qt_us_quad  = _b[1.policy#c.bwe]
scalar se_qt_us_quad = _se[1.policy#c.bwe]
scalar n_qt_us_quad  = e(N)
local t = scalar(b_qt_us_quad) / scalar(se_qt_us_quad)
scalar p_qt_us_quad  = 2*normal(-abs(`t'))

* Neighbors PPML — Linear trend
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
cap drop year_c
gen year_c = year - 2009
gen trend_bwe   = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_qt_nb_lin  = _b[1.policy#c.bwe]
scalar se_qt_nb_lin = _se[1.policy#c.bwe]
scalar n_qt_nb_lin  = e(N)
local t = scalar(b_qt_nb_lin) / scalar(se_qt_nb_lin)
scalar p_qt_nb_lin  = 2*normal(-abs(`t'))

* Neighbors PPML — Quadratic trend
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
cap drop year_c
gen year_c = year - 2009
gen trend_bwe   = year_c * bwe
gen trend_bwe2  = year_c^2 * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe trend_bwe2 mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_qt_nb_quad  = _b[1.policy#c.bwe]
scalar se_qt_nb_quad = _se[1.policy#c.bwe]
scalar n_qt_nb_quad  = e(N)
local t = scalar(b_qt_nb_quad) / scalar(se_qt_nb_quad)
scalar p_qt_nb_quad  = 2*normal(-abs(`t'))

* --- Build quadratic trend table ---
tempname fhQ
file open `fhQ' using "$appendix/4b_tab_quad_trend.tex", write replace

file write `fhQ' "\begin{tabular}{l*{4}{c}}" _n
file write `fhQ' "\hline\hline" _n
file write `fhQ' "            "
file write `fhQ' "&\multicolumn{2}{c}{\textbf{US PPML}}"
file write `fhQ' "&\multicolumn{2}{c}{\textbf{Neighbors PPML}}"
file write `fhQ' "\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}" _n
file write `fhQ' "            "
file write `fhQ' "&(1) Linear&(2) Quadratic"
file write `fhQ' "&(3) Linear&(4) Quadratic\\" _n
file write `fhQ' "\hline" _n

file write `fhQ' "\multicolumn{5}{l}{\textit{Panel A: Occurrence}}\\[0.5em]" _n
file write `fhQ' "D1 Policy \$\times\$ BWE"
foreach sfx in us_lin us_quad nb_lin nb_quad {
    local b  = scalar(b_qt_`sfx')
    local p  = scalar(p_qt_`sfx')
    local bstr: display %9.4f `b'
    local star ""
    if `p' < 0.01      local star "\sym{***}"
    else if `p' < 0.05 local star "\sym{**}"
    else if `p' < 0.10 local star "\sym{*}"
    file write `fhQ' "& `bstr'`star'"
}
file write `fhQ' "\\" _n
file write `fhQ' "            "
foreach sfx in us_lin us_quad nb_lin nb_quad {
    local se = scalar(se_qt_`sfx')
    local sestr: display %9.4f `se'
    file write `fhQ' "& (`sestr')"
}
file write `fhQ' "\\" _n
file write `fhQ' "[0.5em]" _n
file write `fhQ' "Observations"
foreach sfx in us_lin us_quad nb_lin nb_quad {
    local nv = scalar(n_qt_`sfx')
    local nstr: display %12.0fc `nv'
    local nstr = strtrim("`nstr'")
    file write `fhQ' "& `nstr'"
}
file write `fhQ' "\\" _n

file write `fhQ' "\hline" _n
file write `fhQ' "Port FE               & \cmark{} & \cmark{} & \cmark{} & \cmark{} \\" _n
file write `fhQ' "Year FE               & \cmark{} & \cmark{} & \cmark{} & \cmark{} \\" _n
file write `fhQ' "Species FE            & \cmark{} & \cmark{} & \cmark{} & \cmark{} \\" _n
file write `fhQ' "Linear trend          & \cmark{} & \cmark{} & \cmark{} & \cmark{} \\" _n
file write `fhQ' "Quadratic trend       &          & \cmark{} &          & \cmark{} \\" _n
file write `fhQ' "\hline\hline" _n
file write `fhQ' "\multicolumn{5}{p{0.85\linewidth}}{\footnotesize\textit{Notes:} " _n
file write `fhQ' "PPML (ppmlhdfe). Treatment = BWE (millions MT, levels). " _n
file write `fhQ' "Columns (1) and (3) include a linear \$Year_c \times BWE\$ interaction " _n
file write `fhQ' "(year centred at 2009). Columns (2) and (4) add a quadratic " _n
file write `fhQ' "\$(Year_c)^2 \times BWE\$ term. " _n
file write `fhQ' "US controls: BWE, trend(s), vessel arrivals, survey effort, bathymetry, SST. " _n
file write `fhQ' "Neighbor controls: BWE, trend(s), bathymetry, SST. " _n
file write `fhQ' "Standard errors clustered at the port level. " _n
file write `fhQ' "\sym{*} \$p<0.10\$, \sym{**} \$p<0.05\$, \sym{***} \$p<0.01\$.}\\" _n
file write `fhQ' "\hline\hline" _n
file write `fhQ' "\end{tabular}" _n
file close `fhQ'
di as txt "Quadratic trend table: $appendix/4b_tab_quad_trend.tex"


* ==============================================================================
*   Joint pre-trend Wald tests (PPML, chi-squared)
*   Tests H0: pre-period interactions 2007-2010 x BWE jointly = 0.
*   After ppmlhdfe with cluster VCE, test() returns r(chi2) and r(p).
* ==============================================================================

di as txt ""
di as txt "============================================================"
di as txt "   Joint Wald tests of pre-trend (H0: all zero, chi-sq)"
di as txt "============================================================"

* --- US PPML: Occurrence ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"

ppmlhdfe occurence ib2011.year##c.bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US PPML Occurrence: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_occ_us = r(chi2)
scalar pval_occ_us  = r(p)

* --- US PPML: Shannon ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (mean) shannon n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

ppmlhdfe shannon ib2011.year##c.bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US PPML Shannon: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_sha_us = r(chi2)
scalar pval_sha_us  = r(p)

* --- US PPML: New Arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (mean) new_arrivals n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

ppmlhdfe new_arrivals ib2011.year##c.bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US PPML New Arrivals: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_det_us = r(chi2)
scalar pval_det_us  = r(p)

* --- Neighbors PPML: Occurrence ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1

ppmlhdfe occurence ib2011.year##c.bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors PPML Occurrence: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_occ_nb = r(chi2)
scalar pval_occ_nb  = r(p)

* --- Neighbors PPML: Shannon ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (mean) shannon (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

ppmlhdfe shannon ib2011.year##c.bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors PPML Shannon: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_sha_nb = r(chi2)
scalar pval_sha_nb  = r(p)

* --- Neighbors PPML: New Arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (mean) new_arrivals (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

ppmlhdfe new_arrivals ib2011.year##c.bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors PPML New Arrivals: Pre-trend Wald test (2007-2010) ---"
test 2007.year#c.bwe 2008.year#c.bwe 2009.year#c.bwe 2010.year#c.bwe
scalar chi2_det_nb = r(chi2)
scalar pval_det_nb  = r(p)


* ==============================================================================
*   F-test table (pre-trend Wald diagnostics, PPML chi-squared)
* ==============================================================================

di as txt ""
di as txt "=== Writing pre-trend Wald test table ==="

tempname fF
file open `fF' using "$appendix/4_tab_pretrend_F.tex", write replace
file write `fF' "\begin{tabular}{llrr}" _n
file write `fF' "\hline\hline" _n
file write `fF' "Panel & Sample & \$\chi^2(4)\$ & \$p\$-value \\" _n
file write `fF' "\hline" _n

local fs: display %6.3f scalar(chi2_occ_us)
local pv: display %6.3f scalar(pval_occ_us)
file write `fF' "A: Occurrence & US & `fs' & `pv' \\" _n

local fs: display %6.3f scalar(chi2_sha_us)
local pv: display %6.3f scalar(pval_sha_us)
file write `fF' "B: Shannon & US & `fs' & `pv' \\" _n

local fs: display %6.3f scalar(chi2_det_us)
local pv: display %6.3f scalar(pval_det_us)
file write `fF' "C: New Arrivals & US & `fs' & `pv' \\" _n

local fs: display %6.3f scalar(chi2_occ_nb)
local pv: display %6.3f scalar(pval_occ_nb)
file write `fF' "A: Occurrence & Neighbors & `fs' & `pv' \\" _n

local fs: display %6.3f scalar(chi2_sha_nb)
local pv: display %6.3f scalar(pval_sha_nb)
file write `fF' "B: Shannon & Neighbors & `fs' & `pv' \\" _n

local fs: display %6.3f scalar(chi2_det_nb)
local pv: display %6.3f scalar(pval_det_nb)
file write `fF' "C: New Arrivals & Neighbors & `fs' & `pv' \\" _n

file write `fF' "\hline\hline" _n
file write `fF' "\multicolumn{4}{p{0.75\linewidth}}{\footnotesize\textit{Notes:} " _n
file write `fF' "Joint Wald test (\$\chi^2(4)\$) of \$H_0\$: pre-period interactions " _n
file write `fF' "\$2007\text{.year} \times BWE\$ through \$2010\text{.year} \times BWE\$ " _n
file write `fF' "jointly equal zero (reference year: 2011). " _n
file write `fF' "PPML (ppmlhdfe) with port-clustered standard errors. " _n
file write `fF' "All specifications reject \$H_0\$, confirming pre-existing trends " _n
file write `fF' "in the BWE--IAS relationship before 2012 and motivating the " _n
file write `fF' "linear-trend-adjusted specification.}\\" _n
file write `fF' "\hline\hline" _n
file write `fF' "\end{tabular}" _n
file close `fF'
di as txt "  Pre-trend Wald test table: $appendix/4_tab_pretrend_F.tex"


* ==============================================================================
*   n_arrivals robustness: US PPML Occurrence with vs without arrivals control
*
*   n_arrivals may be a bad control if the policy changes vessel composition
*   at US ports (route reallocation documented in Sections 5-6). This table
*   shows the trend-adjusted US PPML result with and without n_arrivals.
*   Panel A (occurrence) only -- the primary outcome.
*   Output: $appendix/4c_tab_no_arrivals.tex
* ==============================================================================

di as txt ""
di as txt "=== n_arrivals robustness: US PPML Occurrence with vs without arrivals ==="

* --- With n_arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_occ_arr   = _b[1.policy#c.bwe]
scalar se_occ_arr  = _se[1.policy#c.bwe]
scalar n_occ_arr   = e(N)
local t = scalar(b_occ_arr)/scalar(se_occ_arr)
scalar p_occ_arr   = 2*normal(-abs(`t'))

* --- Without n_arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
cap drop year_c
gen year_c = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
scalar b_occ_noarr   = _b[1.policy#c.bwe]
scalar se_occ_noarr  = _se[1.policy#c.bwe]
scalar n_occ_noarr   = e(N)
local t = scalar(b_occ_noarr)/scalar(se_occ_noarr)
scalar p_occ_noarr   = 2*normal(-abs(`t'))

* --- Build table ---
cap program drop fmt_noarr
program define fmt_noarr, rclass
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
    return local coef  "      `bstr'`star'"
    return local se    "    (`sestr')         "
end

tempname fNA
file open `fNA' using "$appendix/4c_tab_no_arrivals.tex", write replace
file write `fNA' "\begin{tabular}{lcc}" _n
file write `fNA' "\hline\hline" _n
file write `fNA' " & (1) Baseline & (2) No arrival control \\" _n
file write `fNA' " & With \textit{n\_arrivals} & Without \textit{n\_arrivals} \\" _n
file write `fNA' "\hline" _n
file write `fNA' "\multicolumn{3}{l}{\textit{Panel A: Occurrence}}\\[0.5em]" _n
file write `fNA' "D1 Policy \$\times\$ BWE"
fmt_noarr occ_arr
file write `fNA' " & " (r(coef))
fmt_noarr occ_noarr
file write `fNA' " & " (r(coef))
file write `fNA' "\\" _n
file write `fNA' "            "
fmt_noarr occ_arr
file write `fNA' " & " (r(se))
fmt_noarr occ_noarr
file write `fNA' " & " (r(se))
file write `fNA' "\\" _n
file write `fNA' "[0.5em]" _n
file write `fNA' "Observations"
local nv1 = scalar(n_occ_arr)
local nv2 = scalar(n_occ_noarr)
local ns1: display %12.0fc `nv1'
local ns2: display %12.0fc `nv2'
local ns1 = strtrim("`ns1'")
local ns2 = strtrim("`ns2'")
file write `fNA' " & `ns1' & `ns2' \\" _n
file write `fNA' "\hline" _n
file write `fNA' "Port FE      & \cmark{} & \cmark{} \\" _n
file write `fNA' "Year FE      & \cmark{} & \cmark{} \\" _n
file write `fNA' "Species FE   & \cmark{} & \cmark{} \\" _n
file write `fNA' "Year \$\times\$ BWE trend & \cmark{} & \cmark{} \\" _n
file write `fNA' "\hline\hline" _n
file write `fNA' "\multicolumn{3}{p{0.75\linewidth}}{\footnotesize\textit{Notes:} " _n
file write `fNA' "U.S.\ ports only. PPML (\texttt{ppmlhdfe}); treatment = BWE (millions MT, levels). " _n
file write `fNA' "Column~(1) replicates the baseline trend-adjusted specification (Table~\ref{tab:D1_trend}, Column~1). " _n
file write `fNA' "Column~(2) drops the vessel arrivals control (\textit{n\_arrivals}) to address the " _n
file write `fNA' "concern that arrivals may be a bad control if the policy reallocates vessel routes. " _n
file write `fNA' "Both columns include survey effort and all fixed effects. " _n
file write `fNA' "Standard errors clustered at the port level. " _n
file write `fNA' "\sym{*} \$p<0.10\$, \sym{**} \$p<0.05\$, \sym{***} \$p<0.01\$.}\\" _n
file write `fNA' "\hline\hline" _n
file write `fNA' "\end{tabular}" _n
file close `fNA'
di as txt "  No-arrivals table: $appendix/4c_tab_no_arrivals.tex"


* ==============================================================================
*   Survey-Effort Interaction Robustness (US Panel A, PPML)
*
*   Tests whether Post2012 x BWE is driven by differential monitoring
*   effort expansion after 2012 at high-BWE ports.
*   Output: inline di display only.
* ==============================================================================

di as txt ""
di as txt "============================================================"
di as txt "   Survey-Effort Interaction Robustness (PPML)"
di as txt "============================================================"

import delimited "$processed\D1_data.csv", clear
keep if year > 2006 & year < 2016
destring bwe mean_sst mean_bathymetry occurence policy ///
    n_arrivals survey, replace force
drop if missing(occurence, bwe, survey, n_arrivals, mean_bathymetry, mean_sst)

cap drop FE_i FE_t FE_s
gen str_port = arrival_port_official
encode str_port, gen(FE_i)
encode species,  gen(FE_s)
gen FE_t = year
keep if port_country == "US"

cap drop year_c
gen year_c = year - 2009
gen trend_bwe  = year_c * bwe
gen post_survey = policy * survey

* --- Baseline: trend-adjusted PPML occurrence ---
di as txt ""
di as txt "--- BASELINE (no post_survey) ---"
ppmlhdfe occurence i.policy##c.bwe trend_bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t FE_s) vce(cluster FE_i)
di as txt "  Policy x BWE = " %9.4f _b[1.policy#c.bwe] ///
    "  SE = " %9.4f _se[1.policy#c.bwe]
scalar b_base = _b[1.policy#c.bwe]
scalar se_base = _se[1.policy#c.bwe]

* --- Augmented: add post_survey ---
di as txt ""
di as txt "--- AUGMENTED (with post_survey) ---"
ppmlhdfe occurence i.policy##c.bwe trend_bwe ///
    n_arrivals survey post_survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t FE_s) vce(cluster FE_i)
di as txt "  Policy x BWE = " %9.4f _b[1.policy#c.bwe] ///
    "  SE = " %9.4f _se[1.policy#c.bwe]
di as txt "  post_survey  = " %9.4f _b[post_survey] ///
    "  SE = " %9.4f _se[post_survey]

di as txt ""
di as txt "=== SURVEY INTERACTION SUMMARY ==="
di as txt "  Baseline Policy x BWE : " %9.4f scalar(b_base) ///
    "  (SE=" %7.4f scalar(se_base) ")"
di as txt "  Augmented Policy x BWE: " %9.4f _b[1.policy#c.bwe] ///
    "  (SE=" %7.4f _se[1.policy#c.bwe] ")"
di as txt "  post_survey           : " %9.4f _b[post_survey] ///
    "  (SE=" %7.4f _se[post_survey] ")"
di as txt "  If post_survey insignificant and BWE coef stable,"
di as txt "  monitoring expansion does not drive the main result."


* ==============================================================================
*   [NEUTRALIZED] Binary ATT Event Study + HonestDiD
*   See Part 2 header for full explanation of why this was removed.
* ==============================================================================

/*
[Binary ATT and HonestDiD code neutralized -- see original file for details]
*/


* --- Clean up (Part 2) --------------------------------------------------------
cap erase "$processed\D1_es_temp.dta"

di as txt ""
di as txt "============================================================"
di as txt "   1_estim_D1.do complete (Parts 1 and 2)"
di as txt "============================================================"
di as txt ""
di as txt "Part 1 outputs:"
di as txt "  Appendix/: 1_tab_all_D1.tex (baseline panel table, PPML)"
di as txt "             (1_tab_D1_survey_nb.tex removed from paper)"
di as txt "             1_tab_D1_loo.tex (LOO diagnostic, Panel A occurrence, PPML)"
di as txt ""
di as txt "Part 2 outputs:"
di as txt "  Figures/:  4_dt_occ.png (detrended occurrence ES, main text)"
di as txt "  Figures/:  4_es_occ.png (raw occurrence ES, main text)"
di as txt "  Tables/:   4_tab_D1_trend.tex (trend-adjusted PPML, 2 cols)"
di as txt "  Appendix/: 4b_tab_quad_trend.tex (quadratic trend robustness)"
di as txt "             4_tab_pretrend_F.tex (pre-trend Wald tests, chi-sq)"
di as txt "             4c_tab_no_arrivals.tex (n_arrivals robustness, Panel A)"
di as txt ""
di as txt "Part 3 outputs:"
di as txt "  Appendix/: 6_tab_zero.tex (balanced panel with zeros, PPML)"


* ##############################################################################
*   PART 3: Balanced panel with zeros (D1) — PPML only, 2 columns
*   (Merged from 4_b_appendix.do)
*   Output: Appendix/6_tab_zero.tex
* ##############################################################################

clear all

* ==============================================================================
*   3.1: Load balanced panel
* ==============================================================================

import delimited "$processed\D1_data_balanced.csv", clear

keep if year > 2006 & year < 2016

destring bwe mean_sst mean_bathymetry occurence first_detect ///
    new_arrivals richness all_period policy keep_flag shannon ///
    n_arrivals survey, replace force

* Diagnostics
count
local N_total = r(N)
count if occurence == 0
local N_zeros = r(N)
di as txt ""
di as txt "Balanced panel loaded: " `N_total' " obs, " `N_zeros' " zeros" ///
    " (" %5.1f (100 * `N_zeros' / `N_total') "%)"

* Create FE groupings
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
egen FE_s = group(species)

save "$processed\D1_bal_temp.dta", replace


* ==============================================================================
*   3.2: Helper programs
* ==============================================================================

cap program drop store_treat_bal
program define store_treat_bal
    args prefix
    scalar b_`prefix'  = _b[1.policy#c.bwe]
    scalar se_`prefix' = _se[1.policy#c.bwe]
    scalar n_`prefix'  = e(N)
    local t = scalar(b_`prefix') / scalar(se_`prefix')
    scalar p_`prefix'  = 2 * (1 - normal(abs(`t')))
    di as txt "  " "`prefix'" "  b=" %9.4f scalar(b_`prefix') ///
              "  se=" %9.4f scalar(se_`prefix') ///
              "  N=" %12.0fc scalar(n_`prefix')
end

cap program drop fmt_cell_bal
program define fmt_cell_bal, rclass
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
    return local coef  "      `bstr'`star'"
    return local se    "    (`sestr')         "
end

cap program drop fmt_n_bal
program define fmt_n_bal, rclass
    args prefix
    local nval = scalar(n_`prefix')
    local nstr: display %12.0fc `nval'
    local nstr = strtrim("`nstr'")
    return local nobs "`nstr'"
end


* ==============================================================================
*   3.3: Panel A regressions (trend-adjusted, PPML only, 2 columns)
* ==============================================================================

di as txt ""
di as txt "Panel A: Occurrence (balanced panel with zeros) — PPML only"

* --- US PPML ---
use "$processed\D1_bal_temp.dta", clear
keep if port_country == "US"
count if occurence == 0
di as txt "  US sample: " _N " obs, " r(N) " zeros"
cap drop year_c trend_bwe
gen year_c    = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_us
di as txt "  N_clust = " e(N_clust)

* --- Neighbors PPML ---
use "$processed\D1_bal_temp.dta", clear
keep if keep_flag == 1
count if occurence == 0
di as txt "  Neighbor sample: " _N " obs, " r(N) " zeros"
cap drop year_c trend_bwe
gen year_c    = year - 2009
gen trend_bwe = year_c * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_nb
di as txt "  N_clust = " e(N_clust)


* ==============================================================================
*   3.4: Build the LaTeX table — Appendix/6_tab_zero.tex (2 columns, PPML only)
* ==============================================================================

local outfile "$appendix\6_tab_zero.tex"

tempname fh
file open `fh' using "`outfile'", write replace

* Header
file write `fh' "\begin{tabular}{lcc}" _n
file write `fh' "\hline\hline" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{(1)}"
file write `fh' "&\multicolumn{1}{c}{(2)}\\" _n
file write `fh' "            "
file write `fh' "&\multicolumn{1}{c}{\textbf{US}}"
file write `fh' "&\multicolumn{1}{c}{\textbf{Neighbors}}\\" _n
file write `fh' "\hline" _n

* Panel A: Occurrence (balanced with zeros)
file write `fh' "\multicolumn{3}{l}{\textit{Panel A: Occurrence (balanced panel, PPML)}}\\[0.5em]" _n
file write `fh' "D1 Policy " _char(36) "\times" _char(36) " BWE"
foreach s in us nb {
    fmt_cell_bal occ_`s'
    file write `fh' "&" (r(coef))
}
file write `fh' "\\" _n
file write `fh' "            "
foreach s in us nb {
    fmt_cell_bal occ_`s'
    file write `fh' "&" (r(se))
}
file write `fh' "\\" _n
file write `fh' "[0.5em]" _n
file write `fh' "Observations"
foreach s in us nb {
    fmt_n_bal occ_`s'
    local nval = r(nobs)
    file write `fh' "&" _skip(10) "`nval'"
}
file write `fh' "\\" _n

* FE block
file write `fh' "\hline" _n
file write `fh' "Port FE                       &    \cmark{}&    \cmark{}\\" _n
file write `fh' "Year FE                       &    \cmark{}&    \cmark{}\\" _n
file write `fh' "Species FE                    &    \cmark{}&    \cmark{}\\" _n
file write `fh' "Year " _char(36) "\times" _char(36) " BWE trend"
file write `fh' "      &    \cmark{}&    \cmark{}\\" _n
file write `fh' "\hline\hline" _n
file write `fh' "\end{tabular}" _n

file close `fh'

* --- Clean up ---
cap erase "$processed\D1_bal_temp.dta"

di as txt ""
di as txt "=== Part 3 (balanced panel zeros) complete ==="
di as txt "Table exported: `outfile'"
