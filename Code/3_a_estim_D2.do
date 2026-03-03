/*==============================================================================
  3_a_estim_D2.do

  D2 Policy Estimation — US regressions only, 2015–2019
  All panels: PPML (ppmlhdfe).

  Treatment variable: bwe = ballast water exchange (millions MT, levels).
    Same variable and same data source as D1 (obis_species_occurrences.csv).
  Control:  n_arrivals = overseas vessel arrival counts (from NBIC)
    Same traffic control as D1, separating BWE composition from traffic volume.

  Produces 3 table fragments (1 column each, US All):
    3_tab_D2.tex            — occurrence      (port + year + species FE)
    3_tab_D2_shannon.tex    — Shannon H'      (port + year FE)
    3_tab_D2_detect.tex     — new arrivals    (port + year FE)

  The companion script 3_b_estim_D2.py adds Partners/Neighbors columns.
==============================================================================*/

clear all
set more off

* --- Paths -------------------------------------------------------------------
global root       "C:\Users\fcanda01\Desktop\Recherche\Invasive"
global processed  "$root\Data\Processed"
global output     "$root\Output"
global tables     "$root\Output\Tables"

cap mkdir "$processed"
cap mkdir "$tables"


* ==============================================================================
*   Step 1: Load prepared data
* ==============================================================================

import delimited "$processed\D2_US_data.csv", clear
destring bwe log_bwe n_arrivals mean_sst mean_bathymetry ///
    occurence first_detect new_arrivals richness shannon ///
    survey, replace force

* Create FE groupings
egen port_fe  = group(arrival_port_official)
egen time_fe  = group(year)
egen spec_fe  = group(species)

save "$processed\d2_us_data.dta", replace
di as txt "US data loaded: " _N " obs"
su bwe n_arrivals, d


* ==============================================================================
*   TABLE 1: Occurrence (1 column, US All) — port + year + species FE
* ==============================================================================

eststo clear

* --- US All -------------------------------------------------------------------
use "$processed\d2_us_data.dta", clear
eststo us_all: ppmlhdfe occurence bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe spec_fe) vce(cluster port_fe)
estadd local year_fe  "\cmark{}"
estadd local spec_fe  "\cmark{}"
estadd local port_fe  "\cmark{}"
estadd scalar myR2 = e(r2_p)

* --- Export -------------------------------------------------------------------
#delimit ;
esttab us_all using "$tables\3_tab_D2.tex",
    replace fragment
    se star(* 0.10 ** 0.05 *** 0.01)
    b(%9.4f) se(%9.4f)
    keep(bwe)
    order(bwe)
    coeflabels(
        bwe   "BWE (M MT)"
    )
    nomtitles
    nonotes
    stats(year_fe spec_fe port_fe N myR2,
        labels("Year FE" "Species FE" "Port FE"
               "Observations" "Pseudo R2"))
    ;
#delimit cr

di as txt "Table exported: $tables\3_tab_D2.tex"


* ==============================================================================
*   TABLE 2: Shannon Diversity Index (port-year level, 1 column, US All)
* ==============================================================================

di as txt ""
di as txt "=== Table 2: Shannon ==="

eststo clear

* --- US All -------------------------------------------------------------------
use "$processed\d2_us_data.dta", clear
collapse (first) shannon bwe log_bwe n_arrivals survey ///
    (mean) mean_sst mean_bathymetry, by(arrival_port_official year)
egen port_fe = group(arrival_port_official)
egen time_fe = group(year)
eststo us_all: ppmlhdfe shannon bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
estadd local year_fe  "\cmark{}"
estadd local spec_fe  ""
estadd local port_fe  "\cmark{}"
estadd scalar myR2 = e(r2_p)

* --- Export -------------------------------------------------------------------
#delimit ;
esttab us_all using "$tables\3_tab_D2_shannon.tex",
    replace fragment
    se star(* 0.10 ** 0.05 *** 0.01)
    b(%9.4f) se(%9.4f)
    keep(bwe)
    order(bwe)
    coeflabels(
        bwe   "BWE (M MT)"
    )
    nomtitles
    nonotes
    stats(year_fe spec_fe port_fe N myR2,
        labels("Year FE" "Species FE" "Port FE"
               "Observations" "Pseudo R2"))
    ;
#delimit cr

di as txt "Table exported: $tables\3_tab_D2_shannon.tex"


* ==============================================================================
*   TABLE 3: New Arrivals (port-year level, 1 column, US All) — port + year FE
*   new_arrivals = count of species first detected at a port in a given year.
* ==============================================================================

eststo clear

* --- US All -------------------------------------------------------------------
use "$processed\d2_us_data.dta", clear
collapse (first) new_arrivals bwe log_bwe n_arrivals survey ///
    (mean) mean_sst mean_bathymetry, by(arrival_port_official year)
egen port_fe = group(arrival_port_official)
egen time_fe = group(year)
eststo us_all: ppmlhdfe new_arrivals bwe n_arrivals survey ///
    mean_bathymetry mean_sst, ///
    ab(port_fe time_fe) vce(cluster port_fe)
estadd local year_fe  "\cmark{}"
estadd local spec_fe  ""
estadd local port_fe  "\cmark{}"
estadd scalar myR2 = e(r2_p)

* --- Export -------------------------------------------------------------------
#delimit ;
esttab us_all using "$tables\3_tab_D2_detect.tex",
    replace fragment
    se star(* 0.10 ** 0.05 *** 0.01)
    b(%9.4f) se(%9.4f)
    keep(bwe)
    order(bwe)
    coeflabels(
        bwe   "BWE (M MT)"
    )
    nomtitles
    nonotes
    stats(year_fe spec_fe port_fe N myR2,
        labels("Year FE" "Species FE" "Port FE"
               "Observations" "Pseudo R2"))
    ;
#delimit cr

di as txt "Table exported: $tables\3_tab_D2_detect.tex"


* --- Clean up -----------------------------------------------------------------
cap erase "$processed\d2_us_data.dta"

di as txt ""
di as txt "=== D2 US estimation complete ==="
di as txt "Tables exported to:"
di as txt "  $tables\3_tab_D2.tex            (occurrence, 1 col)"
di as txt "  $tables\3_tab_D2_shannon.tex    (Shannon, 1 col)"
di as txt "  $tables\3_tab_D2_detect.tex     (new arrivals, 1 col)"
di as txt "Run Code/3_b_estim_D2.py next to add Partners/Neighbors columns."
