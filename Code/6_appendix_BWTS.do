/*==============================================================================
  6_appendix_BWTS.do

  Appendix robustness: D2 US regressions with BWTS vessel count as treatment.

  Treatment variable: nb_bwts = count of BWTS-equipped overseas vessels at each
    US port-year (constructed from NBIC vessel arrivals + BWTS registry).
  Control:  n_arrivals (total overseas vessel arrivals), survey/log_survey
    (GBIF effort), mean_bathymetry, mean_sst.

  Produces a single self-contained table:
    Appendix/6_tab_BWTS.tex — 2 columns (OLS + PPML), 3 panels
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root       "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global processed  "$root\Data\Processed"
global output     "$root\Output"
global appendix   "$root\Output\Appendix"

cap mkdir "$appendix"


* ==============================================================================
*   Step 1: Load prepared data
* ==============================================================================

import delimited "$processed\D2_US_data.csv", clear
destring nb_bwts n_non_bwts share_treated bwe log_bwe n_arrivals mean_sst ///
    mean_bathymetry occurence first_detect new_arrivals richness shannon ///
    survey log_survey, replace force

* Create FE groupings
egen port_fe  = group(arrival_port_official)
egen time_fe  = group(year)
egen spec_fe  = group(species)

save "$processed\d2_us_temp_bwts.dta", replace
di as txt "US data loaded: " _N " obs"
su nb_bwts n_arrivals, d


* ==============================================================================
*   Panel A: Occurrence — port + year + species FE
* ==============================================================================

use "$processed\d2_us_temp_bwts.dta", clear

* OLS: log_survey (convention: OLS uses log controls)
eststo est_occ_ols: reghdfe occurence nb_bwts n_arrivals log_survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe spec_fe) vce(cluster port_fe)
di as txt "Panel A OLS clusters: " e(N_clust)

* PPML: survey in levels
eststo est_occ: ppmlhdfe occurence nb_bwts n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe spec_fe) vce(cluster port_fe)
di as txt "Panel A PPML clusters: " e(N_clust)


* ==============================================================================
*   Panel B: Shannon Diversity — port + year FE
* ==============================================================================

use "$processed\d2_us_temp_bwts.dta", clear
collapse (first) shannon nb_bwts n_arrivals survey log_survey ///
    (mean) mean_sst mean_bathymetry, by(arrival_port_official year)
egen port_fe = group(arrival_port_official)
egen time_fe = group(year)

eststo est_sha_ols: reghdfe shannon nb_bwts n_arrivals log_survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
di as txt "Panel B OLS clusters: " e(N_clust)

eststo est_sha: ppmlhdfe shannon nb_bwts n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
di as txt "Panel B PPML clusters: " e(N_clust)


* ==============================================================================
*   Panel C: New Arrivals — port + year FE
* ==============================================================================

use "$processed\d2_us_temp_bwts.dta", clear
collapse (first) new_arrivals nb_bwts n_arrivals survey log_survey ///
    (mean) mean_sst mean_bathymetry, by(arrival_port_official year)
egen port_fe = group(arrival_port_official)
egen time_fe = group(year)

eststo est_det_ols: reghdfe new_arrivals nb_bwts n_arrivals log_survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
di as txt "Panel C OLS clusters: " e(N_clust)

eststo est_det: ppmlhdfe new_arrivals nb_bwts n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
di as txt "Panel C PPML clusters: " e(N_clust)


* ==============================================================================
*   Assemble complete table: Appendix/6_tab_BWTS.tex
* ==============================================================================

local outfile "$appendix\6_tab_BWTS.tex"

tempname fh
file open `fh' using "`outfile'", write replace

* --- Table header ---
file write `fh' "\begin{tabular}{lcc}" _n
file write `fh' "\hline\hline" _n
file write `fh' "            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}\\" _n
file write `fh' "            &\multicolumn{1}{c}{OLS}&\multicolumn{1}{c}{PPML}\\" _n
file write `fh' "\hline" _n

* --- Write panels ---
local est_ols_names "est_occ_ols est_sha_ols est_det_ols"
local est_ppml_names "est_occ est_sha est_det"
local panel_count = 0

forvalues pc = 1/3 {
    local panel_count = `pc'

    * --- Get OLS estimates ---
    local ols_est : word `pc' of `est_ols_names'
    estimates restore `ols_est'
    local b_ols = _b[nb_bwts]
    local se_ols = _se[nb_bwts]
    local t_ols = `b_ols' / `se_ols'
    local p_ols = 2 * ttail(e(df_r), abs(`t_ols'))
    local nobs_ols = e(N)

    local stars_ols ""
    if `p_ols' < 0.01 local stars_ols "\sym{***}"
    else if `p_ols' < 0.05 local stars_ols "\sym{**}"
    else if `p_ols' < 0.10 local stars_ols "\sym{*}"

    local bfmt_ols : display %9.4f `b_ols'
    local sefmt_ols : display %9.4f `se_ols'
    local nfmt_ols : display %12.0fc `nobs_ols'

    * --- Get PPML estimates ---
    local ppml_est : word `pc' of `est_ppml_names'
    estimates restore `ppml_est'
    local b_ppml = _b[nb_bwts]
    local se_ppml = _se[nb_bwts]
    local t_ppml = `b_ppml' / `se_ppml'
    local p_ppml = 2 * normal(-abs(`t_ppml'))
    local nobs_ppml = e(N)

    local stars_ppml ""
    if `p_ppml' < 0.01 local stars_ppml "\sym{***}"
    else if `p_ppml' < 0.05 local stars_ppml "\sym{**}"
    else if `p_ppml' < 0.10 local stars_ppml "\sym{*}"

    local bfmt_ppml : display %9.4f `b_ppml'
    local sefmt_ppml : display %9.4f `se_ppml'
    local nfmt_ppml : display %12.0fc `nobs_ppml'

    * Panel header
    if `panel_count' == 1 {
        file write `fh' "\multicolumn{3}{l}{\textit{Panel A: Occurrence}}\\[0.5em]" _n
    }
    else if `panel_count' == 2 {
        file write `fh' "\multicolumn{3}{l}{\textit{Panel B: Shannon Diversity (H" _char(36) "'" _char(36) ")}}\\[0.5em]" _n
    }
    else {
        file write `fh' "\multicolumn{3}{l}{\textit{Panel C: New Arrivals}}\\[0.5em]" _n
    }

    * Coefficient and SE rows
    file write `fh' "BWTS Vessels&`bfmt_ols'`stars_ols'&`bfmt_ppml'`stars_ppml'\\" _n
    file write `fh' "            &    (`sefmt_ols')&    (`sefmt_ppml')\\" _n
    file write `fh' "\\[0.5em]" _n
    file write `fh' "Observations&`nfmt_ols'&`nfmt_ppml'\\" _n

    * Spacing between panels
    if `panel_count' < 3 {
        file write `fh' "\\[1em]" _n
    }
}

* --- FE block ---
file write `fh' "\hline" _n
file write `fh' "Port FE     &             \cmark{}&             \cmark{}\\" _n
file write `fh' "Year FE     &             \cmark{}&             \cmark{}\\" _n
file write `fh' "Species FE  &              Panel A&              Panel A\\" _n
file write `fh' "\hline\hline" _n
file write `fh' "\end{tabular}" _n

file close `fh'


* --- Clean up -----------------------------------------------------------------
cap erase "$processed\d2_us_temp_bwts.dta"

di as txt ""
di as txt "=== Appendix BWTS table complete ==="
di as txt "Table exported: `outfile'"
