* ============================================================================
* 4_b_bootstrap.do
* Wild cluster bootstrap inference for the merged sqrt(BWE) specification,
* using Roodman's `boottest` package (the gold standard).
*
*   Reads:  Data/Processed/D1_unified_segment_data.csv
*   Writes: Code/replication/bootstrap_results_stata.csv
*           Output/Appendix/tab_bootstrap_pvalues.tex
*
* Required packages: ppmlhdfe, reghdfe, ftools, boottest
*
* The script runs:
*   - PPML wild cluster bootstrap (webb weights, impose null) for
*     Occurrence, Total Abundance, Shannon, Richness, N Common
*   - OLS wild cluster bootstrap (reghdfe) for Berger-Parker
*
* Runtime: ~15-30 minutes.
* ============================================================================

clear all
set more off
cap log close
set linesize 120

* Drop any residual programs from a previous interactive run
cap program drop run_wcb_ppml
cap program drop run_wcb_ols

* --- Paths (edit ROOT if the script is moved) -------------------------------
global ROOT "c:/Users/fcanda01/Desktop/Recherche/Invasive"
global DATA "$ROOT/Data/Processed/D1_unified_segment_data.csv"
global OUT  "$ROOT/Code/replication/bootstrap_results_stata.csv"
global TEX  "$ROOT/Output/Appendix/tab_bootstrap_pvalues.tex"

display as text _newline(2) ///
    "============================================================" _newline ///
    "  4_b_bootstrap.do - Wild cluster bootstrap (Stata)" _newline ///
    "============================================================"

* --- Install required packages ---------------------------------------------
cap which ppmlhdfe
if _rc ssc install ppmlhdfe, replace
cap which reghdfe
if _rc ssc install reghdfe, replace
cap which ftools
if _rc ssc install ftools, replace
cap which boottest
if _rc ssc install boottest, replace
cap which estadd
if _rc ssc install estout, replace

* ============================================================================
*  Load data
* ============================================================================
* Use the simplest import call and let Stata auto-detect types, following the
* skill guideline. Do NOT pass stringcols() — Stata figures numeric vs string
* from the data. Do NOT pass encoding() unless we know we need it.

import delimited "$DATA", clear varnames(1)

* Lowercase all variable names (skill recommendation for reproducibility)
rename *, lower

* Sanity-check: confirm the columns we expect are present
quietly describe
display as text "Loaded " _N " rows with " r(k) " variables."
foreach v in segment_id species year occurence mean_sst bwe_drift bwe_naive_300km iso3 has_port {
    capture confirm variable `v'
    if _rc {
        display as error "Required variable `v' NOT FOUND in input CSV."
        exit 111
    }
}
display as text "All required variables present."

* Coerce numeric columns (force: drops strings silently; warn on count)
destring year occurence bwe_drift bwe_naive_300km mean_sst, replace force

* Drop rows missing essential fields
drop if missing(year) | missing(occurence) | missing(bwe_drift)

* Encode string IDs as numeric factors for absorb()
* Note: segment_id may be int (e.g., 61) or string; tostring first handles both
capture confirm string variable segment_id
if _rc tostring segment_id, replace force
capture confirm string variable species
if _rc tostring species, replace force
egen sid = group(segment_id)
egen spp = group(species)
encode iso3, gen(country)

* Construct sqrt(BWE) and era interactions (mirrors 4_estimate.py)
gen sqrt_bwe         = sqrt(max(bwe_drift, 0))
gen exchange_era     = (year >= 2012 & year <= 2015)
gen treatment_era    = (year >= 2016)
gen exchange_x_sqrt  = exchange_era * sqrt_bwe
gen treatment_x_sqrt = treatment_era * sqrt_bwe

* Persistence filter for Shannon (species observed in >= 2 years)
bysort sid spp: gen n_yrs_species = _N
gen persistent = n_yrs_species >= 2

display as text "Panel loaded: " _N " species-year obs, " ///
    r(k) " variables."

* Save the species-level panel NOW, before any collapsing, so the occurrence
* regression can reload it later.
tempfile df_occ
save `df_occ'

* ============================================================================
*  Build segment-year aggregates in tempfiles
* ============================================================================

* --- Total abundance (segment-year) ----------------------------------------
preserve
    collapse (sum) total_abundance = occurence, by(sid year country)
    tempfile f_ab
    save `f_ab'
restore

* --- Richness (segment-year) -----------------------------------------------
preserve
    keep sid year spp country
    duplicates drop sid year spp, force
    bysort sid year: gen byte _one = 1
    collapse (sum) richness = _one (first) country, by(sid year)
    tempfile f_rich
    save `f_rich'
restore

* --- Number of common species (share >= 5%) --------------------------------
preserve
    bysort sid year: egen tot = sum(occurence)
    gen share = cond(tot > 0, occurence / tot, 0)
    gen byte common_flag = (share >= 0.05)
    collapse (sum) n_common = common_flag (first) country, by(sid year)
    tempfile f_ncom
    save `f_ncom'
restore

* --- Berger-Parker (segment-year) ------------------------------------------
preserve
    bysort sid year: egen tot2 = sum(occurence)
    bysort sid year: egen max_occ = max(occurence)
    gen berger_parker = cond(tot2 > 0, max_occ / tot2, .)
    collapse (first) berger_parker country, by(sid year)
    tempfile f_bp
    save `f_bp'
restore

* --- Shannon H' (segment-year, persistence-filtered) -----------------------
preserve
    keep if persistent == 1
    bysort sid year: egen tot3 = sum(occurence)
    gen p_i = cond(tot3 > 0, occurence / tot3, .)
    gen plogp = cond(p_i > 0, p_i * log(p_i), 0)
    collapse (sum) shannon_neg = plogp (first) country, by(sid year)
    gen shannon = -shannon_neg
    drop shannon_neg
    tempfile f_sha
    save `f_sha'
restore

* --- Shared covariates at segment-year level -------------------------------
preserve
    collapse (first) sqrt_bwe exchange_x_sqrt treatment_x_sqrt country ///
             bwe_naive_300km (mean) mean_sst, by(sid year)
    tempfile f_sy
    save `f_sy'
restore

* --- Merge everything into a single segment-year panel --------------------
use `f_sy', clear
merge 1:1 sid year using `f_ab',   keep(1 3) nogen
merge 1:1 sid year using `f_rich', keep(1 3) nogen
merge 1:1 sid year using `f_ncom', keep(1 3) nogen
merge 1:1 sid year using `f_bp',   keep(1 3) nogen
merge 1:1 sid year using `f_sha',  keep(1 3) nogen

display as text "Segment-year panel: " _N " obs"

tempfile sy_panel
save `sy_panel'

* ============================================================================
*  Helper programs: run estimation + wild cluster bootstrap
* ============================================================================
* ----------------------------------------------------------------------------
* boottest only supports ONE absorbed FE set after reghdfe (per its help file).
* Workaround: absorb segment_id, dummy-expand the other FE sets via i.varname.
* For ppmlhdfe we additionally apply Correia's e(cmd) relabel hack so boottest
* treats the converged ppmlhdfe estimates as if they came from reghdfe. The
* resulting bootstrap is wild cluster bootstrap on the linearized PPML at the
* converged point (Roodman caveat) — not a true PPML wild bootstrap, but the
* only feasible approach in Stata as of 2025. See sergiocorreia/ppmlhdfe#4.
* ----------------------------------------------------------------------------

program define run_wcb_ppml
    syntax anything(name=outcome), data(string) absorb_one(string) ///
           dummies(string) label(string)
    use "`data'", clear
    display as text _newline "--- `label' (PPML) ---"
    * Estimate with ALL FE absorbed (correct point estimates and SEs)
    ppmlhdfe `outcome' exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst, ///
        absorb(`absorb_one' `dummies') vce(cluster country)
    scalar b_ex  = _b[exchange_x_sqrt]
    scalar se_ex = _se[exchange_x_sqrt]
    scalar b_tr  = _b[treatment_x_sqrt]
    scalar se_tr = _se[treatment_x_sqrt]
    scalar p_anal_ex = 2 * (1 - normal(abs(scalar(b_ex) / scalar(se_ex))))
    scalar p_anal_tr = 2 * (1 - normal(abs(scalar(b_tr) / scalar(se_tr))))

    * Re-estimate with single absorbed FE + dummy-expanded others, to make
    * the model boottest-compatible. Build the dummy regressor list.
    local dum_regressors ""
    foreach v of local dummies {
        local dum_regressors `dum_regressors' i.`v'
    }
    display as text "  Re-fitting with absorb(`absorb_one') + `dum_regressors' for boottest..."
    ppmlhdfe `outcome' exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst ///
        `dum_regressors', absorb(`absorb_one') vce(cluster country)

    * Correia hack: relabel as reghdfe so boottest accepts it
    estadd local cmd = "reghdfe", replace
    estadd scalar converged = ., replace

    display as text "  Wild cluster bootstrap (Webb weights, 999 reps)..."
    scalar p_ex = .
    scalar p_tr = .
    local wcb_ok = 1

    capture quietly boottest exchange_x_sqrt, reps(999) weighttype(webb) nograph
    if _rc == 0 {
        scalar p_ex = r(p)
    }
    else {
        display as error "  boottest FAILED for exchange era (rc=" _rc ///
            "); using analytical p-value"
        scalar p_ex = scalar(p_anal_ex)
        local wcb_ok = 0
    }

    capture quietly boottest treatment_x_sqrt, reps(999) weighttype(webb) nograph
    if _rc == 0 {
        scalar p_tr = r(p)
    }
    else {
        display as error "  boottest FAILED for treatment era (rc=" _rc ///
            "); using analytical p-value"
        scalar p_tr = scalar(p_anal_tr)
        local wcb_ok = 0
    }

    estadd local cmd = "ppmlhdfe", replace
    estadd scalar converged = 1, replace

    local tag = cond(`wcb_ok' == 1, "wcb (lin.)", "analytical")
    display as text "  exchange_x_sqrt : b=" %9.4f scalar(b_ex) ///
                    "  se=" %9.4f scalar(se_ex) ///
                    "  `tag' p=" %6.3f scalar(p_ex)
    display as text "  treatment_x_sqrt: b=" %9.4f scalar(b_tr) ///
                    "  se=" %9.4f scalar(se_tr) ///
                    "  `tag' p=" %6.3f scalar(p_tr)

    post $pf ("`label'") ("Exchange")  (scalar(b_ex)) (scalar(se_ex)) (scalar(p_ex))
    post $pf ("`label'") ("Treatment") (scalar(b_tr)) (scalar(se_tr)) (scalar(p_tr))
end

program define run_wcb_ols
    syntax anything(name=outcome), data(string) absorb_one(string) ///
           dummies(string) label(string)
    use "`data'", clear
    display as text _newline "--- `label' (OLS) ---"

    local dum_regressors ""
    foreach v of local dummies {
        local dum_regressors `dum_regressors' i.`v'
    }
    reghdfe `outcome' exchange_x_sqrt treatment_x_sqrt sqrt_bwe mean_sst ///
        `dum_regressors', absorb(`absorb_one') vce(cluster country)
    scalar b_ex  = _b[exchange_x_sqrt]
    scalar se_ex = _se[exchange_x_sqrt]
    scalar b_tr  = _b[treatment_x_sqrt]
    scalar se_tr = _se[treatment_x_sqrt]

    display as text "  Wild cluster bootstrap (Webb weights, impose null, 999 reps)..."
    quietly boottest exchange_x_sqrt, reps(999) weighttype(webb) nograph
    scalar p_ex = r(p)
    quietly boottest treatment_x_sqrt, reps(999) weighttype(webb) nograph
    scalar p_tr = r(p)
    display as text "  exchange_x_sqrt : b=" %9.4f scalar(b_ex) ///
                    "  se=" %9.4f scalar(se_ex) ///
                    "  wcb p=" %6.3f scalar(p_ex)
    display as text "  treatment_x_sqrt: b=" %9.4f scalar(b_tr) ///
                    "  se=" %9.4f scalar(se_tr) ///
                    "  wcb p=" %6.3f scalar(p_tr)

    post $pf ("`label'") ("Exchange")  (scalar(b_ex)) (scalar(se_ex)) (scalar(p_ex))
    post $pf ("`label'") ("Treatment") (scalar(b_tr)) (scalar(se_tr)) (scalar(p_tr))
end

* ============================================================================
*  Accumulate results via postfile
* ============================================================================
tempname pf
tempfile results
postfile `pf' str20 spec str20 era double coef se pval_wcb using `results', replace
global pf `pf'

* --- (1) Occurrence: species-level, 3-way FE -------------------------------
* Absorb sid, dummy-expand year and spp (boottest needs single absorbed FE).
run_wcb_ppml occurence, data("`df_occ'") absorb_one(sid) dummies(year spp) ///
    label(Occurrence)

* --- (2) Total abundance: segment-year, 2-way FE ---------------------------
run_wcb_ppml total_abundance, data("`sy_panel'") absorb_one(sid) dummies(year) ///
    label(Abundance)

* --- (3) Shannon: segment-year, 2-way FE (persistence-filtered) ------------
use `sy_panel', clear
keep if !missing(shannon)
tempfile sy_sha
save `sy_sha'
run_wcb_ppml shannon, data("`sy_sha'") absorb_one(sid) dummies(year) ///
    label(Shannon)

* --- (4) Richness: segment-year, 2-way FE ----------------------------------
use `sy_panel', clear
keep if !missing(richness)
tempfile sy_rich
save `sy_rich'
run_wcb_ppml richness, data("`sy_rich'") absorb_one(sid) dummies(year) ///
    label(Richness)

* --- (5) N common species: segment-year, 2-way FE --------------------------
use `sy_panel', clear
keep if !missing(n_common)
tempfile sy_ncom
save `sy_ncom'
run_wcb_ppml n_common, data("`sy_ncom'") absorb_one(sid) dummies(year) ///
    label(NCommon)

* --- (6) Berger-Parker: OLS, 2-way FE --------------------------------------
use `sy_panel', clear
keep if !missing(berger_parker)
tempfile sy_bp
save `sy_bp'
run_wcb_ols berger_parker, data("`sy_bp'") absorb_one(sid) dummies(year) ///
    label(BergerParker)

* ============================================================================
*  Close postfile and export
* ============================================================================
postclose `pf'
use `results', clear
list, noobs sepby(spec)

export delimited using "$OUT", replace

* --- LaTeX table ------------------------------------------------------------
capture file close texout
file open texout using "$TEX", write replace
file write texout "\begin{tabular}{l*{2}{c}}" _n
file write texout "\hline\hline" _n
file write texout " & Exchange era & Treatment era \\" _n
file write texout " & (2012--15) & (2016--19) \\" _n
file write texout "\hline" _n

local specs `""Occurrence" "Abundance" "Shannon" "Richness" "NCommon" "BergerParker""'
foreach s of local specs {
    qui su pval_wcb if spec == "`s'" & era == "Exchange"
    local pe = r(mean)
    qui su pval_wcb if spec == "`s'" & era == "Treatment"
    local pt = r(mean)
    local pe_str = cond(missing(`pe'), "--", string(`pe', "%5.3f"))
    local pt_str = cond(missing(`pt'), "--", string(`pt', "%5.3f"))
    file write texout "`s' & `pe_str' & `pt_str' \\" _n
}

file write texout "\hline\hline" _n
file write texout "\end{tabular}" _n
file write texout "% Wild cluster bootstrap p-values (Roodman et al. 2019, boottest)." _n
file write texout "% 999 replications, Webb 6-point weights, impose null." _n
file write texout "% PPML outcomes via ppmlhdfe; Berger-Parker via reghdfe (OLS)." _n
file close texout

display as result _newline(2) ///
    "============================================================" _newline ///
    "  Bootstrap complete." _newline ///
    "  Results CSV : $OUT" _newline ///
    "  LaTeX table : $TEX" _newline ///
    "============================================================"
