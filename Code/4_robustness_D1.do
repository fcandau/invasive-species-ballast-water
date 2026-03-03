/*==============================================================================
  4_robustness_D1.do

  Event-Study / Pre-Trend Robustness for D1 (Exchange-Based Compliance)

  Design: All treated units share the same policy year (2012), so event-time
  dummies are perfectly collinear with year FE.  Solution: interact calendar-
  year indicators with the continuous treatment variable (BWE), omitting the
  reference year 2011:

      Y_{ist} = alpha_i + gamma_t + delta_s + phi * BWE_it + sum_{k!=2011} beta_k * 1[year=k] * BWE_it + eps

  The main effect phi captures the base BWE-outcome slope (the 2011 level).
  Each beta_k is the DEVIATION of year k's BWE slope from the 2011 base.
  A flat pre-2012 pattern (beta_2007 ... beta_2010 ~ 0) supports parallel
  trends; rising post-2012 coefficients show the dynamic treatment effect.

  IMPORTANT: Using ## (not #) ensures the main effect c.log_bwe is included.
  Without it, each year coef = total slope (not deviation), and the reference
  year implicitly has zero slope, producing spurious negative pre-trends.

  NOTE: Event studies include the same controls as the main specification
  (vessel arrivals + survey for US; bathymetry + SST for all ports),
  so the parallel-trends diagnostic mirrors the identifying variation
  in Table 1.

*  Outputs:

*    Main text (Output/Figures/ and Output/Tables/):

*      4_dt_occ.png — Detrended Occurrence (US + Neighbors side by side)

*      4_dt_sha.png — Detrended Shannon H' (US + Neighbors side by side)

*      4_dt_det.png — Detrended New Arrivals (US + Neighbors side by side)

*      4_tab_D1_trend.tex — Linear-trend-adjusted table (4 cols, main text)

*

*    Appendix (Output/Appendix/):

*      4_es_occ.png — Occurrence (US + Neighbors side by side, OLS, with controls)

*      4_es_sha.png — Shannon H' (US + Neighbors side by side, OLS, with controls)

*      4_es_det.png — New Arrivals (US + Neighbors side by side, OLS, with controls)
*      4_honestdid_occ_rm.png, 4_honestdid_sha_rm.png, 4_honestdid_det_rm.png — Rambachan & Roth (2023)


  Reference year: 2011 (last pre-policy year).
  Run AFTER 1_estim_D1.do (uses D1_data.csv from 0_prepa_data.py).
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root      "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global processed "$root\Data\Processed"
global output    "$root\Output"
global tables    "$root\Output\Tables"
global fig       "$root\Output\Figures"
global appendix  "$root\Output\Appendix"

cap mkdir "$fig"
cap mkdir "$appendix"

* --- Graph scheme -------------------------------------------------------------
set scheme s2color
graph set window fontface "Arial"


* ==============================================================================
*   Load and prepare data (same as 1_estim_D1.do)
* ==============================================================================

import delimited "$processed\D1_data.csv", clear

* Keep estimation sample: 2007-2015 (drop 2005-2006 due to left-censoring
* of first detections at sample start; policy = 2012)
keep if year > 2006 & year < 2016

destring bwe log_bwe mean_sst mean_bathymetry occurence first_detect new_arrivals ///
    richness all_period policy keep_flag shannon n_arrivals survey, replace force
destring log_survey, replace force

egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
egen FE_s = group(species)

save "$processed\D1_es_temp.dta", replace


* ==============================================================================
*   MAIN TEXT: 3 side-by-side event study figures (OLS, with controls)
*
*   Each figure has 2 subplots: US (left) and Neighbors (right).
*   Specification: OLS with FEs and same controls as the main table.
*   US controls: vessel arrivals, survey effort, bathymetry, SST.
*   Neighbor controls: bathymetry, SST.
* ==============================================================================

* --- Helper program: estimate one event study and store graph ----------------
cap program drop es_estimate
program define es_estimate
    args depvar sample bwevar fespec filename_suffix

    * Reload fresh data each time
    use "$processed\D1_es_temp.dta", clear

    * Apply sample filter
    if "`sample'" == "US" {
        keep if port_country == "US"
    }
    else {
        keep if keep_flag == 1
    }

    * Collapse for port-year outcomes (shannon, new_arrivals)
    if "`depvar'" == "shannon" | "`depvar'" == "new_arrivals" {
        if "`sample'" == "US" {
            collapse (first) `depvar' log_bwe n_arrivals survey ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        else {
            collapse (first) `depvar' log_bwe ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        egen FE_i = group(arrival_port_official)
        egen FE_t = group(year)
    }

    * Estimate: OLS with controls
    if "`sample'" == "US" {
        reghdfe `depvar' ib2011.year##c.`bwevar' ///
            n_arrivals survey mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }
    else {
        reghdfe `depvar' ib2011.year##c.`bwevar' ///
            mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }

    * Store for coefplot
    estimates store `filename_suffix'
end


* --- Helper program: combined 2-panel coefplot (US left, NB right) -----------
cap program drop es_combined_plot
program define es_combined_plot
    args bwevar us_est nb_est filename gtitle

    coefplot `us_est' `nb_est', vertical ///
        keep(*.year#c.`bwevar') ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(4.5, lcolor(cranberry) lpattern(dash) lwidth(medium)) ///
        coeflabels( ///
            2007.year#c.`bwevar' = "2007" ///
            2008.year#c.`bwevar' = "2008" ///
            2009.year#c.`bwevar' = "2009" ///
            2010.year#c.`bwevar' = "2010" ///
            2012.year#c.`bwevar' = "2012" ///
            2013.year#c.`bwevar' = "2013" ///
            2014.year#c.`bwevar' = "2014" ///
            2015.year#c.`bwevar' = "2015" ///
        ) ///
        ciopts(recast(rcap) lwidth(medium)) ///
        msymbol(O) msize(medium) ///
        xtitle("Year (ref = 2011)") ///
        ytitle("Coefficient on Year x BWE") ///
        title("`gtitle'", size(medium)) ///
        graphregion(color(white)) bgcolor(white) ///
        legend(order(2 "US" 4 "Neighbors") rows(1) position(6) size(small)) ///
        note("OLS with controls. Reference year: 2011. Dashed line = policy onset (2012).", size(vsmall))

    graph export "`filename'", replace width(2400)
    di as txt "Saved: `filename'"

    estimates drop `us_est' `nb_est'
end


* --- Panel A: Occurrence (port-species-year, port + species + year FE) -------
di as txt ""
di as txt "=== Raw event studies (OLS, with controls) ==="

es_estimate occurence US log_bwe "FE_i FE_s FE_t" es_us_occ
es_estimate occurence NB log_bwe "FE_i FE_s FE_t" es_nb_occ
es_combined_plot log_bwe es_us_occ es_nb_occ ///
    "$appendix/4_es_occ.png" "Occurrence"

* --- Panel B: Shannon (port-year, port + year FE) ---------------------------
es_estimate shannon US log_bwe "FE_i FE_t" es_us_sha
es_estimate shannon NB log_bwe "FE_i FE_t" es_nb_sha
es_combined_plot log_bwe es_us_sha es_nb_sha ///
    "$appendix/4_es_sha.png" "Shannon Diversity (H')"

* --- Panel C: New Arrivals (port-year, port + year FE) ----------------------
es_estimate new_arrivals US log_bwe "FE_i FE_t" es_us_det
es_estimate new_arrivals NB log_bwe "FE_i FE_t" es_nb_det
es_combined_plot log_bwe es_us_det es_nb_det ///
    "$appendix/4_es_det.png" "New Arrivals"


* ==============================================================================
*   APPENDIX: Detrended event studies (side-by-side US + Neighbors)
*
*   Post-estimation approach:
*     1. Run standard event study (ib2011.year##c.bwevar)
*     2. Extract year-specific coefficients
*     3. Fit a linear trend through pre-period coefficients (2007-2011)
*     4. Subtract trend from ALL coefficients
*     5. Plot detrended coefficients — pre-period should scatter around zero;
*        post-period shows discrete break above/beyond the linear pre-trend.
*
*   SE caveat: standard errors are NOT adjusted for trend estimation uncertainty.
*   This is the standard approximation in applied work (e.g., Dobkin et al. 2018).
* ==============================================================================

* --- Helper program: estimate, detrend, and save graph data ------------------
cap program drop es_detrend_data
program define es_detrend_data
    args depvar sample bwevar fespec suffix

    * Reload fresh data
    use "$processed\D1_es_temp.dta", clear

    * Apply sample filter
    if "`sample'" == "US" {
        keep if port_country == "US"
    }
    else {
        keep if keep_flag == 1
    }

    * Collapse for port-year outcomes
    if "`depvar'" == "shannon" | "`depvar'" == "new_arrivals" {
        if "`sample'" == "US" {
            collapse (first) `depvar' log_bwe n_arrivals survey ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        else {
            collapse (first) `depvar' log_bwe ///
                (mean) bwe mean_sst mean_bathymetry (first) policy, ///
                by(arrival_port_official year)
        }
        egen FE_i = group(arrival_port_official)
        egen FE_t = group(year)
    }

    * Estimate: OLS with controls
    if "`sample'" == "US" {
        reghdfe `depvar' ib2011.year##c.`bwevar' ///
            n_arrivals survey mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }
    else {
        reghdfe `depvar' ib2011.year##c.`bwevar' ///
            mean_bathymetry mean_sst, ///
            ab(`fespec') vce(cluster FE_i)
    }

    * Extract coefficients into scalars
    foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
        scalar es_b_`y'_`suffix' = _b[`y'.year#c.`bwevar']
        scalar es_se_`y'_`suffix' = _se[`y'.year#c.`bwevar']
    }
    scalar es_b_2011_`suffix' = 0
    scalar es_se_2011_`suffix' = 0

    * Build detrended dataset, save to temp file
    preserve
    clear
    set obs 9
    gen year = 2006 + _n
    gen beta = .
    gen se = .

    forvalues y = 2007/2015 {
        local i = `y' - 2006
        qui replace beta = scalar(es_b_`y'_`suffix') in `i'
        qui replace se = scalar(es_se_`y'_`suffix') in `i'
    }

    * Fit linear trend through pre-period + reference (2007-2011 = 5 points)
    qui reg beta year if year <= 2011
    qui predict trend_hat

    * Detrend all coefficients
    gen beta_adj = beta - trend_hat
    gen lo = beta_adj - 1.96 * se
    gen hi = beta_adj + 1.96 * se

    save "$processed\dt_`suffix'.dta", replace
    restore

    * Clean up scalars
    forvalues y = 2007/2015 {
        scalar drop es_b_`y'_`suffix'
        scalar drop es_se_`y'_`suffix'
    }
end


* --- Helper program: combined detrended 2-panel plot -------------------------
cap program drop dt_combined_plot
program define dt_combined_plot
    args us_suffix nb_suffix filename gtitle

    * Merge US and NB detrended data
    use "$processed\dt_`us_suffix'.dta", clear
    rename (beta_adj lo hi se) (beta_adj_us lo_us hi_us se_us)
    merge 1:1 year using "$processed\dt_`nb_suffix'.dta", nogen
    rename (beta_adj lo hi se) (beta_adj_nb lo_nb hi_nb se_nb)

    * Small horizontal offset to avoid overlap
    gen year_us = year - 0.1
    gen year_nb = year + 0.1

    twoway (rcap lo_us hi_us year_us if se_us > 0, lcolor(navy) lwidth(medium)) ///
           (scatter beta_adj_us year_us, mcolor(navy) msymbol(O) msize(medium)) ///
           (rcap lo_nb hi_nb year_nb if se_nb > 0, lcolor(cranberry) lwidth(medium)) ///
           (scatter beta_adj_nb year_nb, mcolor(cranberry) msymbol(T) msize(medium)), ///
        yline(0, lcolor(black) lwidth(thin)) ///
        xline(2011.5, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
        xtitle("Year") ///
        ytitle("Detrended coef. on Year x BWE") ///
        title("`gtitle'", size(medium)) ///
        graphregion(color(white)) bgcolor(white) ///
        legend(order(2 "US" 4 "Neighbors") rows(1) position(6) size(small)) ///
        xlabel(2007(1)2015, labsize(small)) ///
        note("OLS with controls. Linear pre-trend (2007-2011) removed. Dashed line = 2012 policy.", size(vsmall))

    graph export "`filename'", replace width(2400)
    di as txt "Saved: `filename'"

    * Clean up temp files
    erase "$processed\dt_`us_suffix'.dta"
    erase "$processed\dt_`nb_suffix'.dta"
end


di as txt ""
di as txt "=== Appendix: Detrended event studies ==="

* --- Panel A: Occurrence ---
es_detrend_data occurence US log_bwe "FE_i FE_s FE_t" us_occ
es_detrend_data occurence NB log_bwe "FE_i FE_s FE_t" nb_occ
dt_combined_plot us_occ nb_occ "$fig/4_dt_occ.png" "Detrended: Occurrence"

* --- Panel B: Shannon ---
es_detrend_data shannon US log_bwe "FE_i FE_t" us_sha
es_detrend_data shannon NB log_bwe "FE_i FE_t" nb_sha
dt_combined_plot us_sha nb_sha "$fig/4_dt_sha.png" "Detrended: Shannon Diversity (H')"

* --- Panel C: New Arrivals ---
es_detrend_data new_arrivals US log_bwe "FE_i FE_t" us_det
es_detrend_data new_arrivals NB log_bwe "FE_i FE_t" nb_det
dt_combined_plot us_det nb_det "$fig/4_dt_det.png" "Detrended: New Arrivals"


* ==============================================================================
*   APPENDIX: Linear-trend-adjusted main specification (robustness table)
*
*   Add c.year#c.log_bwe (or c.year#c.bwe for PPML) to the main DiD spec.
*   This is NOT collinear because i.policy is binary (not year dummies).
*   The coefficient on 1.policy#c.log_bwe now measures the DISCRETE BREAK
*   in the BWE slope at 2012, controlling for a linear trend.
*
*   Output: $appendix/4_tab_D1_trend.tex (4 columns: US OLS/PPML, NB OLS/PPML)
* ==============================================================================

di as txt ""
di as txt "=== Appendix: Linear-trend-adjusted main specification ==="

* Helper program
cap program drop store_treat_tr
program define store_treat_tr
    args prefix bwevar
    scalar b_`prefix'  = _b[1.policy#c.`bwevar']
    scalar se_`prefix' = _se[1.policy#c.`bwevar']
    scalar n_`prefix'  = e(N)
    local t = scalar(b_`prefix') / scalar(se_`prefix')
    scalar p_`prefix'  = 2 * (1 - normal(abs(`t')))
    di as txt "  Stored: `prefix'  b=" %9.4f scalar(b_`prefix') ///
              "  se=" %9.4f scalar(se_`prefix') "  N=" %12.0fc scalar(n_`prefix')
end

* --- Panel A: Occurrence ---
di as txt "Panel A: Occurrence"

* US OLS
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
gen trend_bwe = year * log_bwe
reghdfe occurence i.policy##c.log_bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_tr occ_us_ols log_bwe

* US PPML
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
gen trend_bwe = year * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_tr occ_us bwe

* Neighbors OLS
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
gen trend_bwe = year * log_bwe
reghdfe occurence i.policy##c.log_bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_tr occ_nb_ols log_bwe

* Neighbors PPML
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
gen trend_bwe = year * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_tr occ_nb bwe


* --- Panel B: Shannon ---
di as txt "Panel B: Shannon"

* US OLS
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) shannon n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * log_bwe
reghdfe shannon i.policy##c.log_bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr sha_us_ols log_bwe

* US PPML
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) shannon n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * bwe
ppmlhdfe shannon i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr sha_us bwe

* Neighbors OLS
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * log_bwe
reghdfe shannon i.policy##c.log_bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr sha_nb_ols log_bwe

* Neighbors PPML
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * bwe
ppmlhdfe shannon i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr sha_nb bwe


* --- Panel C: New Arrivals ---
di as txt "Panel C: New Arrivals"

* US OLS
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * log_bwe
reghdfe new_arrivals i.policy##c.log_bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr det_us_ols log_bwe

* US PPML
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals n_arrivals survey log_bwe ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * bwe
ppmlhdfe new_arrivals i.policy##c.bwe trend_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr det_us bwe

* Neighbors OLS
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * log_bwe
reghdfe new_arrivals i.policy##c.log_bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr det_nb_ols log_bwe

* Neighbors PPML
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
gen trend_bwe = year * bwe
ppmlhdfe new_arrivals i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
store_treat_tr det_nb bwe


* --- Build trend-adjusted robustness table ---

tempname fh4
file open `fh4' using "$tables/4_tab_D1_trend.tex", write replace

file write `fh4' "\begin{tabular}{l*{4}{c}}" _n
file write `fh4' "\hline\hline" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{2}{c}{\textbf{US}}"
file write `fh4' "&\multicolumn{2}{c}{\textbf{Neighbors}}"
file write `fh4' "\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{1}{c}{(1)}"
file write `fh4' "&\multicolumn{1}{c}{(2)}"
file write `fh4' "&\multicolumn{1}{c}{(3)}"
file write `fh4' "&\multicolumn{1}{c}{(4)}\\" _n
file write `fh4' "            "
file write `fh4' "&\multicolumn{1}{c}{OLS}"
file write `fh4' "&\multicolumn{1}{c}{PPML}"
file write `fh4' "&\multicolumn{1}{c}{OLS}"
file write `fh4' "&\multicolumn{1}{c}{PPML}\\" _n
file write `fh4' "\hline" _n

cap program drop fmt_cell_tr
program define fmt_cell_tr, rclass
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

cap program drop fmt_n_tr
program define fmt_n_tr, rclass
    args prefix
    local nval = scalar(n_`prefix')
    local nstr: display %12.0fc `nval'
    local nstr = strtrim("`nstr'")
    return local nobs "`nstr'"
end

cap program drop write_panel_tr
program define write_panel_tr
    args fh letter title prefix
    file write `fh' "\multicolumn{5}{l}{\textit{Panel `letter': `title'}}\\[0.5em]" _n
    file write `fh' "D1 Policy $\times$ BWE"
    foreach s in us_ols us nb_ols nb {
        fmt_cell_tr `prefix'_`s'
        file write `fh' "&" (r(coef))
    }
    file write `fh' "\\" _n
    file write `fh' "            "
    foreach s in us_ols us nb_ols nb {
        fmt_cell_tr `prefix'_`s'
        file write `fh' "&" (r(se))
    }
    file write `fh' "\\" _n
    file write `fh' "[0.5em]" _n
    file write `fh' "Observations"
    foreach s in us_ols us nb_ols nb {
        fmt_n_tr `prefix'_`s'
        local nval = r(nobs)
        file write `fh' "&" _skip(10) "`nval'"
    }
    file write `fh' "\\" _n
end

write_panel_tr `fh4' A Occurrence occ
file write `fh4' "[1em]" _n
write_panel_tr `fh4' B "Shannon Diversity (H$'$)" sha
file write `fh4' "[1em]" _n
write_panel_tr `fh4' C "New Arrivals" det

file write `fh4' "\hline" _n
file write `fh4' "Port FE     "
file write `fh4' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh4' "\\" _n
file write `fh4' "Year FE     "
file write `fh4' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh4' "\\" _n
file write `fh4' "Species FE  "
file write `fh4' "&    Panel A" "&    Panel A" "&    Panel A" "&    Panel A"
file write `fh4' "\\" _n
file write `fh4' "Year $\times$ BWE trend"
file write `fh4' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh4' "\\" _n
file write `fh4' "\hline\hline" _n
file write `fh4' "\end{tabular}" _n

file write `fh4' "% Robustness: Main D1 specification with linear trend control (year x BWE)." _n
file write `fh4' "% The coefficient on Post2012 x BWE measures the discrete break at 2012" _n
file write `fh4' "% above and beyond a linear trend in the BWE-IAS slope." _n
file write `fh4' "% Cols 1,3: OLS (reghdfe). Cols 2,4: PPML (ppmlhdfe)." _n
file write `fh4' "% OLS: treatment = log(BWE MT + 1). PPML: treatment = BWE (millions MT, levels)." _n
file write `fh4' "% US controls: BWE, year*BWE, vessel arrivals, survey effort, bathymetry, SST." _n
file write `fh4' "% Neighbor controls: BWE, year*BWE, bathymetry, SST." _n
file write `fh4' "% Standard errors clustered at port level in parentheses." _n
file write `fh4' "% * p<0.10, ** p<0.05, *** p<0.01." _n

file close `fh4'

di as txt "Trend-adjusted table: $tables/4_tab_D1_trend.tex"


* ==============================================================================
*   Joint pre-trend F-tests (formal)
*   Print to log; no separate table needed.
* ==============================================================================

di as txt ""
di as txt "============================================================"
di as txt "   Joint F-tests of pre-trend coefficients (H0: all zero)"
di as txt "============================================================"

* --- US OLS: Shannon ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) shannon log_bwe n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

reghdfe shannon ib2011.year##c.log_bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US OLS Shannon: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe

* --- US OLS: New Arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals log_bwe n_arrivals survey ///
    (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

reghdfe new_arrivals ib2011.year##c.log_bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US OLS New Arrivals: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe

* --- US OLS: Occurrence ---
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"

reghdfe occurence ib2011.year##c.log_bwe ///
    n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- US OLS Occurrence: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe

* --- Neighbors OLS: Shannon ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

reghdfe shannon ib2011.year##c.log_bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors OLS Shannon: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe

* --- Neighbors OLS: New Arrivals ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe (mean) bwe mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)

reghdfe new_arrivals ib2011.year##c.log_bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors OLS New Arrivals: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe

* --- Neighbors OLS: Occurrence ---
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1

reghdfe occurence ib2011.year##c.log_bwe ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)

di as txt ""
di as txt "--- Neighbors OLS Occurrence: Pre-trend test (2007-2010) ---"
test 2007.year#c.log_bwe 2008.year#c.log_bwe 2009.year#c.log_bwe 2010.year#c.log_bwe


* ==============================================================================
*   RAMBACHAN & ROTH (2023) — honestdid sensitivity analysis
*
*   Requires: ssc install honestdid, replace
*   See: https://github.com/mcaceresb/stata-honestdid
*
*   Uses manually constructed interaction variables so that coefficient
*   positions in e(b) are predictable for the pre()/post() arguments.
*   Interaction ordering: bwe_2007 ... bwe_2010 bwe_2012 ... bwe_2015
*     → pre(1/4) post(5/8), controls follow after position 8.
*
*   Delta(rm): relative magnitudes — post-treatment violations of parallel
*     trends bounded by M × max pre-treatment violation.
*
*   Each figure combines US (left) and Neighbors (right) side by side.
*   Output: 3 combined sensitivity plots in Appendix/.
* ==============================================================================

di as txt ""
di as txt "============================================================"
di as txt "   Rambachan & Roth (2023) HonestDiD sensitivity analysis"
di as txt "============================================================"

* --- Panel A: Occurrence (port-year-species level) ----------------------------

* US
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe occurence bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): US Occurrence ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_us_occ.gph", replace

* Neighbors
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe occurence bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): Neighbors Occurrence ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_nb_occ.gph", replace

* Combine
graph combine "$processed\hd_us_occ.gph" "$processed\hd_nb_occ.gph", ///
    cols(2) iscale(0.9) ycommon ///
    title("Panel A: Occurrence", size(medium)) ///
    note("Rambachan & Roth (2023) sensitivity: relative magnitudes (Delta_RM)." ///
         "Left: U.S. ports. Right: neighboring ports. OLS with controls.", size(vsmall))
graph export "$appendix\4_honestdid_occ_rm.png", replace width(3000)

* --- Panel B: Shannon Diversity (port-year level) -----------------------------

* US
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) shannon log_bwe n_arrivals survey ///
    (mean) mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe shannon bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): US Shannon ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_us_sha.gph", replace

* Neighbors
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) shannon log_bwe ///
    (mean) mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe shannon bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): Neighbors Shannon ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_nb_sha.gph", replace

* Combine
graph combine "$processed\hd_us_sha.gph" "$processed\hd_nb_sha.gph", ///
    cols(2) iscale(0.9) ycommon ///
    title("Panel B: Shannon Diversity (H')", size(medium)) ///
    note("Rambachan & Roth (2023) sensitivity: relative magnitudes (Delta_RM)." ///
         "Left: U.S. ports. Right: neighboring ports. OLS with controls.", size(vsmall))
graph export "$appendix\4_honestdid_sha_rm.png", replace width(3000)

* --- Panel C: New Arrivals (port-year level) ----------------------------------

* US
use "$processed\D1_es_temp.dta", clear
keep if port_country == "US"
collapse (first) new_arrivals log_bwe n_arrivals survey ///
    (mean) mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe new_arrivals bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe n_arrivals survey mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): US New Arrivals ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_us_det.gph", replace

* Neighbors
use "$processed\D1_es_temp.dta", clear
keep if keep_flag == 1
collapse (first) new_arrivals log_bwe ///
    (mean) mean_sst mean_bathymetry (first) policy, ///
    by(arrival_port_official year)
egen FE_i = group(arrival_port_official)
egen FE_t = group(year)
foreach y in 2007 2008 2009 2010 2012 2013 2014 2015 {
    gen bwe_`y' = log_bwe * (year == `y')
}
reghdfe new_arrivals bwe_2007 bwe_2008 bwe_2009 bwe_2010 ///
    bwe_2012 bwe_2013 bwe_2014 bwe_2015 ///
    log_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_t) vce(cluster FE_i)
di as txt "--- HonestDiD Delta(RM): Neighbors New Arrivals ---"
honestdid, pre(1/4) post(5/8) mvec(0.5(0.5)2) delta(rm) coefplot
graph save "$processed\hd_nb_det.gph", replace

* Combine
graph combine "$processed\hd_us_det.gph" "$processed\hd_nb_det.gph", ///
    cols(2) iscale(0.9) ycommon ///
    title("Panel C: New Arrivals", size(medium)) ///
    note("Rambachan & Roth (2023) sensitivity: relative magnitudes (Delta_RM)." ///
         "Left: U.S. ports. Right: neighboring ports. OLS with controls.", size(vsmall))
graph export "$appendix\4_honestdid_det_rm.png", replace width(3000)

* Clean up temp .gph files
foreach f in hd_us_occ hd_nb_occ hd_us_sha hd_nb_sha hd_us_det hd_nb_det {
    cap erase "$processed\`f'.gph"
}

di as txt ""
di as txt "HonestDiD sensitivity plots exported to $appendix"


* ==============================================================================
*   Clean up
* ==============================================================================

cap erase "$processed\D1_es_temp.dta"

di as txt ""
di as txt "============================================================"
di as txt "   4_robustness_D1.do complete"
di as txt "============================================================"
di as txt ""
di as txt "Main text outputs:"

di as txt "  Figures/:  4_dt_occ.png, 4_dt_sha.png, 4_dt_det.png (detrended event studies)"

di as txt "  Tables/:  4_tab_D1_trend.tex (trend-adjusted table)"

di as txt ""

di as txt "Appendix outputs:"

di as txt "  Appendix/:  4_es_occ.png, 4_es_sha.png, 4_es_det.png (raw event studies)"
di as txt "  Appendix/:  4_honestdid_occ_rm.png, 4_honestdid_sha_rm.png, 4_honestdid_det_rm.png (Rambachan & Roth 2023)"
di as txt ""
di as txt "Joint F-test results for pre-trends printed above in log."
