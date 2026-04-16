* ============================================================================
* 4_c_sanity_bootstrap.do
* Sanity-check the wild cluster bootstrap on the cleanest spec (Berger-Parker,
* pure OLS via reghdfe, no hack). Tests three things:
*   1) Rademacher weights (999 reps)
*   2) Webb weights (9999 reps)   — more precision in the tail
*   3) Webb weights (9999 reps) with confidence interval
* ============================================================================

clear all
set more off
global ROOT "c:/Users/fcanda01/Desktop/Recherche/Invasive"

import delimited "$ROOT/Data/Processed/D1_unified_segment_data.csv", clear varnames(1)
rename *, lower
destring year occurence bwe_drift mean_sst, replace force
drop if missing(year) | missing(occurence)

capture confirm string variable segment_id
if _rc tostring segment_id, replace force

egen sid = group(segment_id)
encode iso3, gen(country)

gen sqrt_bwe         = sqrt(max(bwe_drift, 0))
gen exchange_x_sqrt  = (year >= 2012 & year <= 2015) * sqrt_bwe
gen treatment_x_sqrt = (year >= 2016) * sqrt_bwe

bysort sid year: egen tot     = sum(occurence)
bysort sid year: egen max_occ = max(occurence)
gen berger_parker = cond(tot > 0, max_occ / tot, .)

collapse (first) berger_parker sqrt_bwe exchange_x_sqrt treatment_x_sqrt mean_sst country, by(sid year)

reghdfe berger_parker exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst i.year, absorb(sid) vce(cluster country)

display _newline as text "========== Test 1: Rademacher, 999 reps =========="
boottest exchange_x_sqrt,  reps(999)  weighttype(rademacher) nograph
boottest treatment_x_sqrt, reps(999)  weighttype(rademacher) nograph

display _newline as text "========== Test 2: Webb, 9999 reps =========="
boottest exchange_x_sqrt,  reps(9999) weighttype(webb) nograph
boottest treatment_x_sqrt, reps(9999) weighttype(webb) nograph

display _newline as text "========== Test 3: Webb 9999 with CI =========="
boottest treatment_x_sqrt, reps(9999) weighttype(webb)
