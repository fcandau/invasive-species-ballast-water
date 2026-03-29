/*==============================================================================
  install_packages.do

  Install all Stata packages required by the Invasive Species project.
  Run this once before executing any estimation script.

  Packages installed:
    ftools    -- fast Stata tools (dependency of reghdfe and ppmlhdfe)
    reghdfe   -- OLS with high-dimensional FE
    ppmlhdfe  -- PPML with high-dimensional FE
    coefplot  -- coefficient plots (event studies)
    honestdid -- Rambachan & Roth (2023) sensitivity analysis

  Each package is installed first from SSC (stable release), then the
  GitHub version is installed on top to get the latest updates.
  Use `replace` to overwrite any existing installation.
==============================================================================*/

* --- 0. require (meta-dependency used by reghdfe/ppmlhdfe at runtime) -------
ssc install require, replace

* --- 1. ftools (required by both reghdfe and ppmlhdfe) ----------------------
ssc install ftools, replace
net install ftools, ///
    from("https://raw.githubusercontent.com/sergiocorreia/ftools/master/src/") ///
    replace

* --- 2. reghdfe -------------------------------------------------------------
ssc install reghdfe, replace
net install reghdfe, ///
    from("https://raw.githubusercontent.com/sergiocorreia/reghdfe/master/src/") ///
    replace

* --- 3. ppmlhdfe ------------------------------------------------------------
ssc install ppmlhdfe, replace
net install ppmlhdfe, ///
    from("https://raw.githubusercontent.com/sergiocorreia/ppmlhdfe/master/src/") ///
    replace

* --- 4. coefplot (event-study figures) -------------------------------------
ssc install coefplot, replace

* --- 5. honestdid -----------------------------------------------------------
net install honestdid, ///
    from("https://raw.githubusercontent.com/mcaceresb/stata-honestdid/main/") ///
    replace

* --- Verify installations ---------------------------------------------------
which require
which ftools
which reghdfe
which ppmlhdfe
which coefplot
which honestdid

di as txt ""
di as txt "All packages installed successfully."
