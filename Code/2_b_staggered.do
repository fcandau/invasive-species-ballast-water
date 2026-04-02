*****************************************************************
*						Staggered DIFF in DIFF 					*
*****************************************************************

* === Paths (auto-detect user) ===
if "`c(username)'" == "fcanda01" {
    global root "C:\Users\fcanda01\Desktop\Recherche\Invasive"
}
else if "`c(username)'" == "charl" {
    global root "C:\Users\charl\Documents\Research\Working_paper\invasive_species\invasive-species-ballast-water"
}
else {
    di as error "Unknown user `c(username)'. Add your path to 2_b_staggered.do."
    error 198
}
global raw "$root\Data\Raw"
global processed "$root\Data\Processed"
global output "$root\Output"
global intermediate "$processed"
global fig "$output\Figures"
global appendix "$output\Appendix"

cap mkdir "$fig"
cap mkdir "$appendix"

* --- Period settings ---
global adopt_start 2012

* --- Graph scheme (harmonized with D1 event studies in 4_robustness_D1.do) ---
set scheme s2color
graph set window fontface "Arial"


/* =======================================================================
   ROUTES-LEVEL SUBSAMPLES — not used in current paper, kept for reference
   =======================================================================

import delimited "$intermediate\final_data_official_port_cylindre_tech_2.csv",clear bindquote(strict)

replace date_switch_year = 0 if date_switch_year == .
drop if year > 2020
drop if date_switch_year > 2019
drop if year < 2015

	*** DEVELOPPED COUNTRIES (high-income)
	preserve
gen to_keep = .
	replace to_keep = 1 if eco_j > 55
	replace to_keep = 1 if iso3_j == "USA"
drop if to_keep == .
collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale (first) type_vessel group, by(year imo)
gen ln_connection = ln(connection)
gen variable = connection/connection_totale
gen ln_variable = ln(variable)
gen variable_dwt = deadweight/deadweight_totale
gen ln_variable_dwt = ln(variable_dwt)
egen FE_imo = group(imo)
save "$intermediate\sdid_data_port_high_tech_2.dta", replace
	restore

	*** DEVELOPPED COUNTRIES (G7 / nonG7)
	preserve
gen to_keep_j = 0
	replace to_keep_j = 1 if economy_j == "1. Developed region: G7" & to_keep_j == 0
	replace to_keep_j = 1 if economy_j == "2. Developed region: nonG7" & to_keep_j == 0

gen to_keep_i = 0
	replace to_keep_i = 1 if economy_i == "1. Developed region: G7" & to_keep_i == 0
	replace to_keep_i = 1 if economy_i == "2. Developed region: nonG7" & to_keep_i == 0

keep if to_keep_i == 1 & to_keep_j == 1

quietly levelsof year, local(all_years)
local nb_years : word count `all_years'
bysort imo (year): gen byte _flag_year = year != year[_n-1]
bysort imo: gen nb_years_imo = sum(_flag_year)
bysort imo (year): replace nb_years_imo = nb_years_imo[_N]
keep if nb_years_imo == `nb_years'

collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale (first) type_vessel group, by(year imo)
gen ln_connection = ln(connection)
gen variable = connection/connection_totale
gen ln_variable = ln(variable)
egen FE_imo = group(imo)
gen variable_dwt = deadweight/deadweight_totale
gen ln_variable_dwt = ln(variable_dwt)
save "$intermediate\sdid_data_port_dev_country_tech_2.dta", replace
	restore

	**** STRONG CONNECTION
	preserve
gen to_keep_j = 0
	replace to_keep_j = 1 if iso3_j == "USA"
gen to_keep_i = 0
	replace to_keep_i = 1 if iso3_i == "USA"
	replace to_keep_i = 1 if top_15 == 1
keep if to_keep_i == 1 & to_keep_j == 1

quietly levelsof year, local(all_years)
local nb_years : word count `all_years'
bysort imo (year): gen byte _flag_year = year != year[_n-1]
bysort imo: gen nb_years_imo = sum(_flag_year)
bysort imo (year): replace nb_years_imo = nb_years_imo[_N]
keep if nb_years_imo == `nb_years'

collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale (first) type_vessel group flag owner date_switch_year, by(year imo)
gen ln_connection = ln(connection)
gen variable = connection/connection_totale
gen variable_dwt = deadweight/deadweight_totale
gen ln_variable = ln(variable)
gen ln_variable_dwt = ln(variable_dwt)
egen FE_imo = group(imo)
egen FE_owner = group(owner)
egen FE_flag = group(flag)
save "$intermediate\sdid_data_port_partner_tech_2.dta", replace
	restore

	**** IMO : YES
	preserve
gen year_notif_i = substr(notification_date_i, 1, 4)
gen year_notif_j = substr(notification_date_j, 1, 4)
destring year_notif_i year_notif_j, replace force

gen to_keep_j = 0
	replace to_keep_j = 1 if iso3_j == "USA"
gen to_keep_i = 0
	replace to_keep_i = 1 if imo_convention_i == 1 & year_notif_i < 2017
	replace to_keep_i = 1 if iso3_i == "USA"
keep if to_keep_i == 1 & to_keep_j == 1

quietly levelsof year, local(all_years)
local nb_years : word count `all_years'
bysort imo (year): gen byte _flag_year = year != year[_n-1]
bysort imo: gen nb_years_imo = sum(_flag_year)
bysort imo (year): replace nb_years_imo = nb_years_imo[_N]
keep if nb_years_imo == `nb_years'

collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale (first) type_vessel group owner flag, by(year imo)
gen ln_connection = ln(connection)
gen variable = connection/connection_totale
gen variable_dwt = deadweight/deadweight_totale
gen ln_variable = ln(variable)
gen ln_variable_dwt = ln(variable_dwt)
egen FE_imo = group(imo)
egen FE_owner = group(owner)
egen FE_flag = group(flag)
save "$intermediate\sdid_data_port_IMO_tech_2.dta", replace
	restore

   END OF COMMENTED-OUT ROUTES-LEVEL BLOCK
   ======================================================================= */


*****************************************************************
*						AT THE COUNTRY LEVEL					*
*  (needed for STATISTICS section below)
*****************************************************************
{
	**** STRONG CONNECTION

import delimited "$intermediate\final_data_official_port_cylindre_tech_2.csv",clear bindquote(strict)

replace date_switch_year = 0 if date_switch_year == .
drop if year > 2019
drop if date_switch_year > 2019
drop if year < 2015

	preserve
gen year_notif_i = substr(notification_date_i, 1, 4)
gen year_notif_j = substr(notification_date_j, 1, 4)

gen year_imple_i = substr(implemntation_date_i, 1, 4)
gen year_imple_j = substr(implemntation_date_j, 1, 4)

destring year_notif_i year_notif_j year_imple_i year_imple_j, replace force

mvencode year_notif_i year_notif_j year_imple_i year_imple_j, mv(0)

collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale top_15 year_imple_j year_imple_i year_notif_i year_notif_j (first) type_vessel group flag owner imo_convention_i imo_convention_j date_switch_year, by(year imo iso3_i iso3_j)


gen to_keep_j = 0
	replace to_keep_j = 1 if iso3_j == "USA"

gen dummy_iso3_i = ///
    inlist(iso3_i, "CAN", "MEX", "PAN", "JPN", "KOR", "COL", "CHN", "BRA", "BHS") | ///
    inlist(iso3_i, "ESP", "VEN", "GTM", "DOM", "NLD", "RUS", "CRI", "JAM", "HTI") | ///
    inlist(iso3_i, "TTO", "HND", "GBR", "BEL", "DEU", "ZAF", "TUR", "CHL", "ITA") | ///
    inlist(iso3_i, "FRA", "MAR", "SGP", "USA")

keep if dummy_iso3_i == 1 & to_keep_j == 1


* 1. Sauvegarde le nombre total d'années dans le panel
quietly levelsof year, local(all_years)
local nb_years : word count `all_years'

* 2. Compte le nombre d'années par imo
bysort imo (year): gen byte _flag_year = year != year[_n-1]
bysort imo: gen nb_years_imo = sum(_flag_year)
bysort imo (year): replace nb_years_imo = nb_years_imo[_N]

* 3. Garde uniquement les imo avec enregistrement pour chaque année
keep if nb_years_imo == `nb_years'

collapse (sum) connection deadweight (max) switchers connection_totale deadweight_totale (first) type_vessel group flag owner imo_convention_i date_switch_year, by(year imo)

gen strong_connection = 1 if connection > 3
mvencode strong_connection, mv(0)
gen ln_connection = ln(connection)
gen variable = connection/connection_totale
gen variable_dwt = deadweight/deadweight_totale
gen ln_variable = ln(variable)
gen ln_variable_dwt = ln(variable_dwt)
egen FE_imo = group(imo)
egen FE_owner = group(owner)
egen FE_flag = group(flag)

* Étape 1 : Créer une variable qui identifie les paires uniques FE_owner–IMO
gen tag = 1
bysort FE_owner imo (imo): replace tag = 0 if _n != 1

* Étape 2 : Compter le nombre d'IMO distincts par FE_owner
egen nb_imo_per_owner = total(tag), by(FE_owner)

* Étape 3 : Créer la dummy
gen has_multiple_imo = nb_imo_per_owner > 1

save "$intermediate\sdid_data_port_partner_tech_2_country_.dta", replace
	restore
}


*****************************************************************
*  ADOPTION — PARTNERS
*  Exactly the 62 partner countries in the D2 ecological sample
*  (D2_noUS_data.csv, excluding the 14 maritime neighbors)
*  Keep vessels active on partner routes in >= 3 years
*****************************************************************
{
import delimited "$intermediate\final_data_official_port_tech_2.csv", clear bindquote(strict)

replace date_switch_year = 0 if date_switch_year == .
drop if year > 2019
drop if date_switch_year > 2019
drop if year < $adopt_start

* Collapse to country-level routes
collapse (sum) connection deadweight ///
         (max) switchers connection_totale deadweight_totale ///
         (first) type_vessel group flag owner date_switch_year, ///
         by(year imo iso3_i iso3_j)

* D2 partner countries (62): all non-US, non-neighbor countries in D2_noUS_data.csv
gen byte is_d2_partner_j = ///
    inlist(iso3_j, "ARE", "ARG", "ASM", "AUS", "BEL", "BHR", "BMU", "BRA", "CAN") | ///
    inlist(iso3_j, "CHL", "CHN", "CMR", "DEU", "DNK", "DZA", "ESP", "EST", "FIN") | ///
    inlist(iso3_j, "FJI", "FRA", "FRO", "FSM", "GBR", "GRC", "HRV", "IDN", "IND") | ///
    inlist(iso3_j, "IRL", "IRN", "IRQ", "ISL", "ISR", "ITA", "JOR", "JPN", "KOR") | ///
    inlist(iso3_j, "KWT", "LTU", "LVA", "MAR", "MLT", "MYS", "NCL", "NLD", "NOR") | ///
    inlist(iso3_j, "NZL", "PER", "PHL", "PNG", "POL", "PRT", "QAT", "RUS", "SAU") | ///
    inlist(iso3_j, "SLB", "SPM", "SVN", "SWE", "THA", "TUN", "TUR", "ZAF")

gen partner_conn = connection * is_d2_partner_j

collapse (sum) partner_conn ///
         (max) switchers connection_totale ///
         (first) group flag owner date_switch_year, by(year imo)

gen byte has_conn = (partner_conn > 0)
bysort imo: egen n_active_years = total(has_conn)
keep if n_active_years >= 3
drop has_conn n_active_years

gen variable = partner_conn / connection_totale
egen FE_imo = group(imo)
egen FE_flag = group(flag)

save "$intermediate\sdid_adopt_partners.dta", replace
}


*****************************************************************
*  ADOPTION — NEIGHBORS
*  Exactly the 14 maritime neighbors in the D2 ecological sample
*  (D2_noUS_data.csv countries that are also in the neighbor_iso3 set)
*  Keep vessels active on neighbor routes in >= 3 years
*****************************************************************
{
import delimited "$intermediate\final_data_official_port_tech_2.csv", clear bindquote(strict)

replace date_switch_year = 0 if date_switch_year == .
drop if year > 2019
drop if date_switch_year > 2019
drop if year < $adopt_start

* Collapse to country-level routes
collapse (sum) connection deadweight ///
         (max) switchers connection_totale deadweight_totale ///
         (first) type_vessel group flag owner date_switch_year, ///
         by(year imo iso3_i iso3_j)

* D2 neighbor countries (14): ABW BHS COL GLP GUF HND JAM MEX MTQ PAN PRI SXM VEN VIR
gen byte is_d2_neighbor_j = ///
    inlist(iso3_j, "ABW", "BHS", "COL", "GLP", "GUF", "HND", "JAM", "MEX", "MTQ") | ///
    inlist(iso3_j, "PAN", "PRI", "SXM", "VEN", "VIR")

gen neighbor_conn = connection * is_d2_neighbor_j

collapse (sum) neighbor_conn ///
         (max) switchers connection_totale ///
         (first) group flag owner date_switch_year, by(year imo)

gen byte has_conn = (neighbor_conn > 0)
bysort imo: egen n_active_years = total(has_conn)
keep if n_active_years >= 3
drop has_conn n_active_years

gen variable = neighbor_conn / connection_totale
egen FE_imo = group(imo)
egen FE_flag = group(flag)

save "$intermediate\sdid_adopt_neighbors.dta", replace
}

*****************************************************************************************
*	Helper: extract did_multiplegt_dyn results from e(b)/e(V) into a .dta
*
*  Column names in e(b) are "Placebo_#" and "Effect_#" (or lowercase).
*  Effect_1 = instantaneous (event time 0), Effect_2 = +1, etc.
*  Placebo_1 = event time -1, Placebo_2 = -2, etc.
*****************************************************************************************
cap program drop extract_dyn
program define extract_dyn
    args filename

    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local nc = colsof(`b')
    local cnames : colnames `b'

    preserve
    clear
    set obs `nc'
    gen period = .
    gen beta = .
    gen se = .

    forvalues j = 1/`nc' {
        local cn : word `j' of `cnames'
        local cn_low = lower("`cn'")

        qui replace beta = `b'[1, `j'] in `j'
        qui replace se   = sqrt(`V'[`j', `j']) in `j'

        if substr("`cn_low'", 1, 8) == "placebo_" {
            local num = real(substr("`cn_low'", 9, .))
            qui replace period = -`num' in `j'
        }
        else if substr("`cn_low'", 1, 7) == "effect_" {
            local num = real(substr("`cn_low'", 8, .))
            qui replace period = `num' - 1 in `j'
        }
    }

    drop if period == .
    sort period
    gen lo = beta - 1.96 * se
    gen hi = beta + 1.96 * se

    save "`filename'", replace
    restore
end


*****************************************************************************************
*	ADOPTION — STAGGERED DiD: PARTNERS AND NEIGHBORS (TWO-PANEL)
*****************************************************************************************

* === A. Partners =====================================================
{
use "$intermediate\sdid_adopt_partners.dta", clear

qui levelsof FE_flag
di as txt "  Flag-state clusters (adoption, partners): " r(r)
local n_clusters_adopt_p = r(r)

did_multiplegt_dyn variable imo year switchers, effects(5) placebo(3) cluster(FE_flag) graph_off
extract_dyn "$intermediate\dyn_adopt_partners.dta"
}

* === B. Neighbors ====================================================
{
use "$intermediate\sdid_adopt_neighbors.dta", clear

qui levelsof FE_flag
di as txt "  Flag-state clusters (adoption, neighbors): " r(r)
local n_clusters_adopt_n = r(r)

did_multiplegt_dyn variable imo year switchers, effects(5) placebo(3) cluster(FE_flag) graph_off
extract_dyn "$intermediate\dyn_adopt_neighbors.dta"
}

* === C. Two-panel figure =============================================
{
* --- Panel A: Partners (navy circles) ---
use "$intermediate\dyn_adopt_partners.dta", clear

qui su period
local xmin = r(min)
local xmax = r(max)

twoway (rcap lo hi period if se > 0, lcolor(navy) lwidth(medium)) ///
       (scatter beta period, mcolor(navy) msymbol(O) msize(medium)), ///
    yline(0, lcolor(black) lwidth(thin)) ///
    xline(0, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
    xtitle("Event time") ///
    ytitle("Effect on connection share") ///
    title("Trade Partners", size(medium)) ///
    graphregion(color(white)) bgcolor(white) ///
    legend(off) ///
    note("") ///
    xlabel(`xmin'(1)`xmax', labsize(small) grid) ///
    name(adopt_partners, replace)

* --- Panel B: Neighbors (cranberry triangles) ---
use "$intermediate\dyn_adopt_neighbors.dta", clear

qui su period
local xmin = r(min)
local xmax = r(max)

twoway (rcap lo hi period if se > 0, lcolor(cranberry) lwidth(medium)) ///
       (scatter beta period, mcolor(cranberry) msymbol(T) msize(medium)), ///
    yline(0, lcolor(black) lwidth(thin)) ///
    xline(0, lcolor(gs8) lpattern(dash) lwidth(medium)) ///
    xtitle("Event time") ///
    ytitle("Effect on connection share") ///
    title("Maritime Neighbors", size(medium)) ///
    graphregion(color(white)) bgcolor(white) ///
    legend(off) ///
    note("") ///
    xlabel(`xmin'(1)`xmax', labsize(small) grid) ///
    name(adopt_neighbors, replace)

* --- Combine ---
graph combine adopt_partners adopt_neighbors, rows(1) ///
    graphregion(color(white)) note("")

graph export "$fig\2_SDID_adoption.png", replace width(3000)

graph drop adopt_partners adopt_neighbors

cap erase "$intermediate\dyn_adopt_partners.dta"
cap erase "$intermediate\dyn_adopt_neighbors.dta"
}


********************************************************************
*								STATISTICS
********************************************************************
{
use "$intermediate\sdid_data_port_partner_tech_2_country_.dta", clear
drop if year < 2015
drop if year > 2019

* Count distinct IMOs per (switchers, group, year) cell
bysort switchers group year imo: gen _tag = (_n == 1)
bysort switchers group year: egen n_imo = total(_tag)
drop _tag

collapse(sum) connection connection_totale (mean) deadweight (first) n_imo, by(switchers group year)

* Keep control + post-switch treated only
keep if (group == "control") | (group == "switchers" & switchers == 1)
sort group year

* Export as LaTeX table matching format expected by main.tex
tempname fh
local fname "$appendix\2_groupe_SDID.tex"
file open `fh' using "`fname'", write replace
file write `fh' "\begin{tabular}{cccccc}" _n
file write `fh' "\hline" _n
file write `fh' "\textbf{Year} & \textbf{Group} & Individual & \textbf{Connection} & \textbf{Total connection} & \textbf{Deadweight} \\" _n
file write `fh' "\hline" _n
forval i = 1/`=_N' {
	local yr    = year[`i']
	local grp   = group[`i']
	local nimo  = n_imo[`i']
	local conn  : display %9.0f connection[`i']
	local conn  = strtrim("`conn'")
	local totc  : display %9.0f connection_totale[`i']
	local totc  = strtrim("`totc'")
	local dwt   : display %10.2f deadweight[`i']
	local dwt   = strtrim("`dwt'")
	if "`grp'" == "control" {
		file write `fh' "cohort `yr' & control & & `conn' & `totc' & `dwt' \\" _n
	}
	else {
		local nimo_int : display %9.0f `nimo'
		local nimo_int = strtrim("`nimo_int'")
		file write `fh' "cohort `yr' & treated & `nimo_int' & `conn' & `totc' & `dwt' \\" _n
	}
}
file write `fh' "\hline" _n
file write `fh' "\end{tabular}" _n
file close `fh'

}


* Save flag-state cluster counts for figure notes
tempname cfh
file open `cfh' using "$appendix\2_cluster_counts_SDID.txt", write replace
file write `cfh' "Flag-state clusters (adoption, partners): `n_clusters_adopt_p'" _n
file write `cfh' "Flag-state clusters (adoption, neighbors): `n_clusters_adopt_n'" _n
file close `cfh'
di as txt "  Cluster counts saved to $appendix\2_cluster_counts_SDID.txt"

* NOTE: Callaway & Sant'Anna and Sun & Abraham estimations are now in 2_c_staggered_sun.R
