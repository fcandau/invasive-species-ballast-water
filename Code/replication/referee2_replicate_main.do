* ============================================================================
* referee2_replicate_main.do
* Independent Stata replication of the merged sqrt(BWE) specification
* from 4_estimate.py. Referee 2 cross-language replication.
*
* Reads: Data/Processed/D1_unified_segment_data.csv (author's processed panel)
* Writes: Code/replication/referee2_results_stata.csv
*
* Packages required: ppmlhdfe, reghdfe, ftools, estout
*
* NOTE: This script was created as a permanent replication artifact.
*       Stata was not available in the auditor's environment at the time of
*       the initial review, so only R and Python replications were executed.
*       The Python <-> R replication showed point estimates identical to 6+
*       decimal places. Running this script in Stata should yield the same
*       point estimates; SE differences may arise from cluster-robust DoF
*       adjustment conventions (Stata G/(G-1) adjustment vs. Python/R variants).
* ============================================================================

clear all
set more off
cap log close

* --- Paths (edit ROOT if script is moved) ----------------------------------
local ROOT "c:/Users/fcanda01/Desktop/Recherche/Invasive"
local DATA "`ROOT'/Data/Processed/D1_unified_segment_data.csv"
local OUT  "`ROOT'/Code/replication/referee2_results_stata.csv"

* --- Required packages -----------------------------------------------------
cap which ppmlhdfe
if _rc ssc install ppmlhdfe, replace
cap which reghdfe
if _rc ssc install reghdfe, replace
cap which ftools
if _rc ssc install ftools, replace
cap which estout
if _rc ssc install estout, replace

* --- Load panel ------------------------------------------------------------
import delimited "`DATA'", clear case(lower) stringcols(_all) numericcols(_all)

* Coerce numeric
foreach v in occurence bwe_drift mean_sst year {
    cap confirm numeric variable `v'
    if _rc destring `v', replace force
}

* Encode string IDs
egen sid = group(segment_id)
egen spp = group(species)
encode iso3, gen(country)

* Construct sqrt BWE + era interactions (mirrors 4_estimate.py)
gen sqrt_bwe = sqrt(bwe_drift)
gen exchange_era  = (year >= 2012 & year <= 2015)
gen treatment_era = (year >= 2016)
gen exchange_x_sqrt  = exchange_era  * sqrt_bwe
gen treatment_x_sqrt = treatment_era * sqrt_bwe

* Persistence filter for Shannon
bysort sid spp: gen n_yrs = _N
gen persistent_flag = (n_yrs >= 2)

* --- Segment-year indicators -----------------------------------------------

* Shannon H' at segment-year (persistence-filtered)
preserve
    keep if persistent_flag == 1
    bysort sid year: egen total_occ_sy = sum(occurence)
    gen p_i = cond(total_occ_sy > 0, occurence / total_occ_sy, .)
    gen plogp = cond(p_i > 0, p_i * log(p_i), 0)
    bysort sid year: egen shannon = sum(plogp)
    replace shannon = -shannon
    replace shannon = . if total_occ_sy == 0
    keep sid year shannon
    duplicates drop
    tempfile sha
    save `sha'
restore

* Richness, total abundance, N common, Berger-Parker at segment-year
preserve
    bysort sid year: egen tot = sum(occurence)
    bysort sid year: egen richness = nvals(species) // requires egenmore
    bysort sid year: egen total_abundance = sum(occurence)

    gen share = cond(tot > 0, occurence / tot, .)
    gen common_flag = (share >= 0.05)
    bysort sid year: egen n_common = sum(common_flag)

    bysort sid year: egen max_occ = max(occurence)
    gen berger_parker = cond(tot > 0, max_occ / tot, .)

    keep sid year richness total_abundance n_common berger_parker
    duplicates drop
    tempfile comp
    save `comp'
restore

* Build segment-year panel
preserve
    collapse (first) sqrt_bwe bwe_drift mean_sst country iso3 ///
             exchange_x_sqrt treatment_x_sqrt, by(sid year)
    merge 1:1 sid year using `sha',  nogen
    merge 1:1 sid year using `comp', nogen
    tempfile sy
    save `sy'
restore

* ===========================================================================
* Regressions — mirror 4_estimate.py exactly
* ===========================================================================

local xvars exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst

* --- Column 1: Occurrence (species-level, 3-way FE) ------------------------
ppmlhdfe occurence `xvars', absorb(sid year spp) cluster(country)
estimates store occ

* --- Switch to segment-year panel ------------------------------------------
use `sy', clear

* --- Column 2: Total abundance (PPML) --------------------------------------
ppmlhdfe total_abundance `xvars', absorb(sid year) cluster(country)
estimates store abund

* --- Column 3: Shannon (PPML) ----------------------------------------------
ppmlhdfe shannon `xvars' if !missing(shannon), absorb(sid year) cluster(country)
estimates store shannon

* --- Composition: Richness (PPML) ------------------------------------------
ppmlhdfe richness `xvars', absorb(sid year) cluster(country)
estimates store rich

* --- Composition: N Common (PPML) ------------------------------------------
ppmlhdfe n_common `xvars', absorb(sid year) cluster(country)
estimates store ncom

* --- Composition: Berger-Parker (OLS) --------------------------------------
reghdfe berger_parker `xvars', absorb(sid year) cluster(country)
estimates store bp

* --- Export comparison table -----------------------------------------------
esttab occ abund shannon rich ncom bp using "`OUT'", ///
    csv replace ///
    keep(exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst) ///
    cells("b(fmt(6)) se(fmt(6)) p(fmt(6))") ///
    stats(N, fmt(0)) ///
    mtitles("Occurrence" "Abundance" "Shannon" "Richness" "NCommon" "BergerParker")

display "Stata replication saved to: `OUT'"
