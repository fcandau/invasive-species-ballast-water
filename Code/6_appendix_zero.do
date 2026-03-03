/*==============================================================================
  6_appendix_zero.do

  Robustness: D1 Panel A (Occurrence) on a BALANCED panel with zeros.

  The baseline D1 panel contains only (port, species, year) cells where
  WRiMS reports at least one occurrence record (min occurrence = 1).
  This script re-estimates the trend-adjusted Panel A specification on a
  balanced panel where all species ever observed at a port are present
  in every year, with occurrence = 0 when the species was not recorded.

  Specification: identical to 4_tab_D1_trend.tex (Panel A only).
    OLS:  occurence ~ i.policy##c.log_bwe + trend_bwe + controls + FEs
    PPML: occurence ~ i.policy##c.bwe     + trend_bwe + controls + FEs
    FEs:  port + species + year (clustered at port)
    US controls:        n_arrivals, survey, mean_bathymetry, mean_sst
    Neighbor controls:  mean_bathymetry, mean_sst

  Output: Appendix/6_tab_zero.tex (4 columns: US OLS, US PPML, NB OLS, NB PPML)
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root      "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global processed "$root\Data\Processed"
global output    "$root\Output"
global appendix  "$root\Output\Appendix"

cap mkdir "$appendix"


* ==============================================================================
*   Step 1: Load balanced panel
* ==============================================================================

import delimited "$processed\D1_data_balanced.csv", clear

keep if year > 2006 & year < 2016

destring bwe log_bwe mean_sst mean_bathymetry occurence first_detect ///
    new_arrivals richness all_period policy keep_flag shannon ///
    n_arrivals survey, replace force
destring log_survey log_arrivals, replace force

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
*   Step 2: Helper program to store treatment coefficients
* ==============================================================================

cap program drop store_treat_bal
program define store_treat_bal
    args prefix bwevar
    scalar b_`prefix'  = _b[1.policy#c.`bwevar']
    scalar se_`prefix' = _se[1.policy#c.`bwevar']
    scalar n_`prefix'  = e(N)
    local t = scalar(b_`prefix') / scalar(se_`prefix')
    scalar p_`prefix'  = 2 * (1 - normal(abs(`t')))
    di as txt "  " "`prefix'" "  b=" %9.4f scalar(b_`prefix') ///
              "  se=" %9.4f scalar(se_`prefix') ///
              "  N=" %12.0fc scalar(n_`prefix')
end


* ==============================================================================
*   Step 3: Panel A regressions (trend-adjusted, 4 columns)
* ==============================================================================

di as txt ""
di as txt "Panel A: Occurrence (balanced panel with zeros)"

* --- US OLS ---
use "$processed\D1_bal_temp.dta", clear
keep if port_country == "US"
count if occurence == 0
di as txt "  US sample: " _N " obs, " r(N) " zeros"
gen trend_bwe = year * log_bwe
reghdfe occurence i.policy##c.log_bwe trend_bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_us_ols log_bwe
di as txt "  N_clust = " e(N_clust)

* --- US PPML ---
use "$processed\D1_bal_temp.dta", clear
keep if port_country == "US"
gen trend_bwe = year * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_us bwe
di as txt "  N_clust = " e(N_clust)

* --- Neighbors OLS ---
use "$processed\D1_bal_temp.dta", clear
keep if keep_flag == 1
count if occurence == 0
di as txt "  Neighbor sample: " _N " obs, " r(N) " zeros"
gen trend_bwe = year * log_bwe
reghdfe occurence i.policy##c.log_bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_nb_ols log_bwe
di as txt "  N_clust = " e(N_clust)

* --- Neighbors PPML ---
use "$processed\D1_bal_temp.dta", clear
keep if keep_flag == 1
gen trend_bwe = year * bwe
ppmlhdfe occurence i.policy##c.bwe trend_bwe mean_bathymetry mean_sst, ///
    ab(FE_i FE_s FE_t) vce(cluster FE_i)
store_treat_bal occ_nb bwe
di as txt "  N_clust = " e(N_clust)


* ==============================================================================
*   Step 4: Build the LaTeX table — Appendix/6_tab_zero.tex
* ==============================================================================

local outfile "$appendix\6_tab_zero.tex"

* --- Formatting helpers (same as 4_robustness_D1.do) ---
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

* --- Write the table ---
tempname fh
file open `fh' using "`outfile'", write replace

* Header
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

* Panel A: Occurrence (balanced with zeros)
file write `fh' "\multicolumn{5}{l}{\textit{Panel A: Occurrence (balanced panel)}}\\[0.5em]" _n
file write `fh' "D1 Policy $\times$ BWE"
foreach s in us_ols us nb_ols nb {
    fmt_cell_bal occ_`s'
    file write `fh' "&" (r(coef))
}
file write `fh' "\\" _n
file write `fh' "            "
foreach s in us_ols us nb_ols nb {
    fmt_cell_bal occ_`s'
    file write `fh' "&" (r(se))
}
file write `fh' "\\" _n
file write `fh' "[0.5em]" _n
file write `fh' "Observations"
foreach s in us_ols us nb_ols nb {
    fmt_n_bal occ_`s'
    local nval = r(nobs)
    file write `fh' "&" _skip(10) "`nval'"
}
file write `fh' "\\" _n

* FE block
file write `fh' "\hline" _n
file write `fh' "Port FE     "
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n
file write `fh' "Year FE     "
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n
file write `fh' "Species FE  "
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n
file write `fh' "Year $\times$ BWE trend"
file write `fh' "&    \cmark{}" "&    \cmark{}" "&    \cmark{}" "&    \cmark{}"
file write `fh' "\\" _n
file write `fh' "\hline\hline" _n
file write `fh' "\end{tabular}" _n

file close `fh'


* --- Clean up -----------------------------------------------------------------
cap erase "$processed\D1_bal_temp.dta"

di as txt ""
di as txt "=== Balanced panel robustness table complete ==="
di as txt "Table exported: `outfile'"
