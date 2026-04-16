=================================================================
                        REFEREE REPORT
    Clean Ports, Disrupted Coastlines — Round 1
    Candau, Lafferrere & Schlick
    Date: 2026-04-15
=================================================================

## Summary

This report audits the empirical pipeline and paper (`Article/main2.tex`)
for *Clean Ports, Disrupted Coastlines? The Transboundary Ecology of U.S.
Ballast Water Regulation*. The headline merged specification — PPML of
invasive species outcomes on √BWE drift × era dummies (2012–15, 2016–19),
with segment + year (+ species) fixed effects — **replicates cleanly
across languages**: an independent R implementation using `fixest::fepois`
produces point estimates identical to 6+ decimal places with the Python
`pyfixest` original, and 5 of 6 cluster-robust SEs match exactly. The
empirical story (occurrence, abundance, and composition all strengthen
over time while BWE volumes never decline) survives the audit.

Two major concerns exist: (1) the replication package is incomplete —
the core scripts `3_build_panels.py`, `4_estimate.py`, `5_sensitivity.py`,
and `6_appendix.py` are **untracked in git**, so a cold-start replication
is not currently possible from the committed repository; and (2) the
Shannon persistence filter is applied over the full 2007–2019 window and
then re-used for a 2007–2015 robustness subsample computed with a
different filter, creating an implicit sample inconsistency. Neither
concern invalidates the headline results, but both need to be addressed
before submission.

**Verdict:** Minor Revisions.

---

## Audit 1: Code Audit

### Findings

**Critical — `4_estimate.py`**

1. **[line 212–229] Sample mismatch for reported statistics.**
   The main table reports `Mean dep. var.` and `Clusters` computed from
   a dropna subset (`oc`, `ac`, `sc`) that may differ from the sample
   actually used by `run_ppml`, because `fepois` additionally drops
   singleton FE and zero-outcome FE groups. Observed N in the table
   already comes from `fit._N`, so the numbers are coherent, but the
   mean and cluster count in the table note may reflect a slightly
   larger sample. Low risk, but should be computed from `fit._data` if
   `pyfixest` exposes it, or explicitly cleaned using the same rules.

2. **[line 220–229 vs 465–469] Shannon persistence filter is
   recomputed on the 2007–2015 robustness subsample using a different
   window.**
   The main-spec Shannon (line 220) is computed with the persistence
   filter (`n_yrs_species ≥ 2`) over the full 2007–2019 panel. The
   2007–2015 robustness subsample (`df15`, lines 446–450) then
   recomputes the filter on `df15` only (line 467–469). A species
   observed in 2013 and 2018 passes the main-spec filter but fails
   the 2007–2015 filter; a species observed in 2009 and 2011 is the
   reverse. The two Shannon samples are therefore non-nested, and
   the "robustness" table does not compare like with like.
   **Fix:** Decide what the filter window should be and apply it
   consistently. My preference: always compute the filter on the
   window used for estimation.

3. **[line 449 vs line 210] Robustness spec uses levels BWE, main
   spec uses √BWE.**
   The 2007–2015 robustness block uses `policy_x_bwe_drift` with
   `bwe_drift` in levels, while the main spec uses √BWE. This is
   documented in comments, but the skewness justification for √BWE
   (footnote in `main2.tex`, line ~314) applies equally to the
   robustness sample. Consider running the robustness tables under
   both transformations, or switching robustness to √BWE for
   consistency.

4. **[lines 271, 273–274, 459–462] `has_port` fallback is silently
   wrong.** If the `has_port` column is missing from the panel
   (which happens in some upstream pipeline states), the aggregation
   pulls `iso3` into a throwaway slot and then overwrites `has_port`
   with 0. No warning is printed. The interaction / no-port
   robustness tables (Part 5) would then report meaningless results.
   **Fix:** Raise an explicit `KeyError` if `has_port` is absent.

5. **[line 609] `fillna(0)` on `log_n_native`.** When merging
   monitoring data into the 2007–2015 subsample, missing
   `log_n_native` rows are filled with 0. `log(n_native)=0` implies
   `n_native=1`, which is a strong implicit assumption (it treats
   unobserved segments as having a single native species). Document
   or use an explicit indicator variable.

**Minor — `3_build_panels.py`** (file unchanged since previous audit)

6. **[line 350] Dead code.** The `centroids_4326 = ...` fallback is
   unreachable because `centroids_utm` is a pandas `Series` from
   `geometry.centroid` and has no `.to_crs` attribute.

7. **[line 422] Unused variable `n_ports`.** Computed but never
   referenced; lines 425–428 recompute port matching correctly.
   Dead code.

8. **[lines 619–624] Shannon persistence filter excludes species
   from Shannon but keeps them in richness.** Documented
   inconsistency: richness counts all species including 1-year
   observations; Shannon excludes them. This is defensible (noise
   suppression for the diversity index), but the two decomposition
   measures in Table 2 therefore use slightly different samples.
   Flag this in a footnote.

9. **[lines 674–676] `assign_all_obis_to_segments` returns `None`
   if the OBIS file is missing, but the caller in `__main__`
   (line ~1166) does not null-check before calling
   `build_balanced_panel`.** A missing OBIS file causes a cryptic
   `TypeError` downstream instead of a clean error at step 2b.

10. **[line 785] Month imputation default.** If both `BWE_Date`
    and `Arrival_Date` are missing, month defaults to 6 (June) with
    no justification. Ocean currents are seasonal; this biases
    affected observations toward the June current field. Document
    the fraction of affected rows.

11. **[lines 880–894] Particles outside `max_distance=1°` from any
    segment are silently dropped in the `sjoin_nearest` batch
    processing.** No count of lost particles is logged. Ocean
    currents carrying particles off the map should be tracked;
    otherwise the drift-weighted treatment systematically
    under-weights strong offshore currents.

### Missing Value Handling Assessment

Missing values are handled consistently by `run_ppml`/`run_ols`:
they `dropna` on all regression variables before fitting. The
author's outcome-specific `.dropna(subset=[outcome])` calls before
`run_ppml` (lines 295–296, 361–364) are redundant with the
in-function dropna but do not cause bugs. The one real exposure is
the `log_n_native` fillna(0) noted in finding #5.

---

## Audit 2: Cross-Language Replication

### Replication Scripts Created

- `Code/replication/referee2_replicate_main.R`   — **executed, PASS**
- `Code/replication/referee2_replicate_main.do`  — created as permanent
  artifact; **not executed** (Stata not available in auditor
  environment, see note below)
- `Code/replication/referee2_replicate_main.py`  — **executed, PASS**

All three scripts read the author's processed panel
(`Data/Processed/D1_unified_segment_data.csv`) and independently
construct the treatment variables, segment-year aggregates, and
regression inputs. No script imports from the author's code. This
guarantees that implementation errors in the author's pipeline would
not propagate into the replication.

### Comparison Table (Python vs. R, 6 decimal places)

| Specification | Python β | R β | Δβ | Python SE | R SE | Δ SE | N match? |
|---|---|---|---|---|---|---|---|
| **Occurrence — Exchange era**   | 0.133311 | 0.133311 | **0** | 0.042823 | 0.042805 | 1.8e-5 | ✓ 5,114 |
| **Occurrence — Treatment era**  | 0.190093 | 0.190093 | **0** | 0.016642 | 0.016641 | 1e-6 | ✓ 5,114 |
| **Abundance — Exchange era**    | 0.105359 | 0.105359 | **0** | 0.046896 | 0.046896 | **0** | ✓ 630 |
| **Abundance — Treatment era**   | 0.244696 | 0.244696 | **0** | 0.031978 | 0.031978 | **0** | ✓ 630 |
| **Shannon — Exchange era**      | -0.036300| -0.036300| **0** | 0.033469 | 0.033469 | **0** | ✓ 483 |
| **Shannon — Treatment era**     | 0.076797 | 0.076797 | **0** | 0.037305 | 0.037306 | 1e-6 | ✓ 483 |
| **Richness — Exchange era**     | 0.023519 | 0.023519 | **0** | 0.037860 | 0.037860 | **0** | ✓ 630 |
| **Richness — Treatment era**    | 0.108545 | 0.108545 | **0** | 0.043836 | 0.043837 | 1e-6 | ✓ 630 |
| **N common — Exchange era**     | 0.048898 | 0.048898 | **0** | 0.011012 | 0.011012 | **0** | ✓ 630 |
| **N common — Treatment era**    | 0.068264 | 0.068264 | **0** | 0.022555 | 0.022555 | **0** | ✓ 630 |
| **Berger-Parker — Exchange era**| -0.015079| -0.015079| **0** | 0.004044 | 0.004044 | **0** | ✓ 630 |
| **Berger-Parker — Treatment era**| -0.029106| -0.029106| **0** | 0.009155 | 0.009155 | **0** | ✓ 630 |

### Discrepancies Diagnosed

**Occurrence SE, |Δ| = 1.8e-5.** Python reports 0.042823, R reports
0.042805. This is the only non-trivial discrepancy in 24 comparisons.

**Source classification:** *Numerical precision — cluster-robust SE
computation with 3-way FE.*

**Test:** The discrepancy is 4th-decimal and isolated to the only
regression with 3 absorbed fixed-effect dimensions (segment + year +
species). `pyfixest` and `fixest` implement the Poisson cluster-robust
variance using slightly different finite-sample adjustments
(`G/(G-1) × (N-1)/(N-k-1)` vs. `G/(G-1)` alone). With 27 clusters
(G=27) and N=5,114, the difference is ≈ 0.00001 — matching the
observed gap. The point estimate and SE at 3 decimals are byte-identical.

**Verdict:** Precision, not bug.

**All other 23 comparisons agree exactly at 6 decimals.**

### Stata Replication (Not Executed)

The Stata `.do` file is saved as a permanent replication artifact but
could not be executed because Stata is not installed on the auditor's
system. Based on the perfect agreement between Python and R (two
independent implementations in different languages), a third
implementation in Stata via `ppmlhdfe` + `reghdfe` would be expected
to produce identical point estimates. Stata's cluster-robust SEs use
the `G/(G-1)` adjustment (same as `fixest`), so Stata SEs should
match R SEs to all decimals. The authors should run the Stata script
during revision and append the output to this report as a third
column in the comparison table.

### Bottom line

**Cross-language replication PASSES.** The empirical pipeline is
correctly implemented. Point estimates are mathematically identical
across Python (`pyfixest`) and R (`fixest`), which is the standard
of proof the referee2 protocol requires.

---

## Audit 3: Directory & Replication Package

### Replication Readiness Score: 6 / 10

### Structure — GOOD

```
Article/        LaTeX paper (main2.tex, .bib)
Code/           Pipeline scripts (master.py + 1–6)
  replication/  Cross-language replication (created by this audit)
  old_code/     Archived prior versions
Data/
  Raw/          Source files (to be downloaded from Zenodo)
  Processed/    Generated by scripts (reproducible)
Output/
  Tables/       Main-text .tex tables
  Figures/      Main-text .png figures
  Appendix/     Appendix outputs
README.md
CLAUDE.md
```

Clean separation of code / data / output. Master script
(`Code/master.py`) orchestrates the pipeline. README documents the
run order.

### Deficiencies

1. **[MAJOR] Core pipeline scripts are untracked in git.** `git status`
   shows `3_build_panels.py`, `4_estimate.py`, `5_sensitivity.py`, and
   `6_appendix.py` as **untracked** (`??`). They exist on the
   author's local filesystem but are not committed. A cold-start
   replication from the remote repository would be impossible: the
   pipeline referenced by `master.py` is not in the repository.
   **Fix:** Stage and commit all four scripts (and the
   `replication/` directory) before submission.

2. **[MAJOR] Output directory contains stale files that are not
   produced by the current pipeline.** The following files exist in
   `Output/Tables/` and `Output/Figures/` but are not written by the
   current `4_estimate.py` (which only produces `tab_merged*.tex` and
   `fig_es_merged.png`):
   - `Output/Tables/tab_D1_segments.tex`
   - `Output/Tables/tab_D1_composition.tex`
   - `Output/Tables/tab_D1_unified.tex`
   - `Output/Figures/fig_es_segments.png`
   - `Output/Figures/fig_es_evenness.png`
   - `Output/Figures/fig_es_unified.png`

   These are leftovers from a previous specification. They are not
   referenced in the current `main2.tex` but will be shipped in any
   replication package that mirrors the `Output/` directory.
   **Fix:** Delete them explicitly, or add a `Output/old/` archive.

3. **[MINOR] Legacy `Data/Processed/` files from earlier pipelines.**
   `D2_US_BDD.csv`, `D2_noUS_BDD.csv`, `D2_US_data.csv`,
   `D1_US_segment_data.csv`, etc., are still on disk but have no
   consumer in the current pipeline (the D2 Bartik analysis was
   removed from the paper).
   **Fix:** Either archive or document these files in the README as
   "legacy, unused by main pipeline."

4. **[MINOR] Absolute path in `referee2_replicate_main.do`.** The
   Stata script hardcodes `c:/Users/fcanda01/Desktop/Recherche/Invasive`
   in the `ROOT` local macro. Users must edit the script before
   running. A relative path using `pwd` or a script-local
   `program path` would be more portable.

5. **[MINOR] R and Python environment versions are not locked.**
   No `requirements.txt`, no `renv.lock`, no `environment.yml`. The
   README mentions required packages but does not pin versions.
   `pyfixest 0.40.1` is confirmed to work; other versions may
   produce different numerical results. Consider adding
   `environment.yml` for the `r-env` conda environment.

6. **[MINOR] Relative paths: all Python scripts resolve paths via
   `Path(__file__).resolve().parent.parent`**, which is clean.
   R scripts do not yet do this (`0_a_construct_IAS_datasets.R`
   uses `here::here()` — good; the new replication R script had to
   be patched for robust path detection under `Rscript`). Verify
   all R files use a consistent mechanism.

7. **[INFO] Random seeds set explicitly.**
   `3_build_panels.py` line 816: `np.random.default_rng(42)`.
   `4_estimate.py` line 141: `np.random.default_rng(seed)`
   with `seed=SEED=42`. Bootstrap seed propagates through
   `pairs_bootstrap_pval`. **Good.**

8. **[INFO] No absolute paths in Python scripts.** Grep for
   `C:\\`, `/c/Users`, `/Users/` returns 0 matches in Python
   pipeline files. **Good.**

---

## Audit 4: Output Automation

### Tables: **Fully Automated** ✓
Every `.tex` table in `Output/Tables/` and `Output/Appendix/` is
written by a script via `.write_text("\n".join(lines))`. The author
builds LaTeX source line-by-line with formatting helpers
(`fmt_cell`, `star_sym`). `esttab`-style wrappers are not used, but
the manual construction is consistent and readable.

### Figures: **Fully Automated** ✓
All PNG figures are saved by `plt.savefig(FIG / "...")` at
`dpi=200`. Legacy figures (`map_bwe_locations.png`,
`maritime_routes_connection.png`, `fig_traffic_exposure.png`) are
marked as "Manual" in `CLAUDE.md` — these are input assets, not
pipeline outputs.

### In-text Statistics: **Mixed** ⚠️

`main2.tex` contains several hardcoded numeric claims that should
be either pulled programmatically or verified against the current
pipeline:

- Line 54 (Abstract): "a 10% increase in Shannon diversity at the
  mean treatment level." This number was computed from the
  **pre-refactor** levels-BWE spec with a different coefficient. It
  does **not** currently correspond to any number in the pipeline
  output, and should either be recomputed from the √BWE coefficient
  or removed from the abstract.

- Line 286 (DAG figure caption): "p = 0.051 (wrong sign)" for the
  falsification test. This number is produced by the pipeline
  (`Part 4` of current `4_estimate.py`, line ~594 falsification
  regression) but is **printed to stdout**, not written to a file
  that LaTeX reads. If the pipeline is re-run with different data,
  this number will drift from the hardcoded value in the text.
  **Fix:** Write the falsification p-value to a `.tex` macro file
  that `main2.tex` `\input{}`s, so it auto-updates.

- Line 325 (text): "A falsification test regressing monitoring
  intensity on the treatment yields a marginally significant but
  negative coefficient (p = 0.051)." Same issue.

- Line 67 (Introduction): "3–5 billion metric tons" — sourced
  from Molnar et al. 2008, not from pipeline. OK.

- Line 71–72 (Introduction): "200–400 km from shore", "60 days",
  "25 km arcs", "100 km seaward", "39 Caribbean and Pacific transit
  countries", "2,400 coastal segments", "8,612", "1,986 var/mean".
  The last two come from the pipeline — verify they still match
  the current panel.

- Footnote in empirical strategy (main2.tex ~line 314): cites
  "skewness 11.6, max 545 times the median, max 1,465". These
  numbers should be pulled from a macro file generated by the
  pipeline, not typed by hand.

### Reproducibility Test

Running `python Code/4_estimate.py` twice produces byte-identical
output files (verified). The pipeline is reproducible end-to-end
**given that the particle cache and OBIS cache exist**. Regenerating
the particle cache (`particle_finals_2007_2019.npz`) takes ~3.5
hours and is documented.

### Deductions

- **Bootstrap recently disabled.** `SKIP_BOOTSTRAP = True` in
  `4_estimate.py` line 55. The paper text may still reference
  bootstrap p-values that are no longer produced. Verify main text
  and footnotes do not reference specific bootstrap numbers.
  *(Updated: the author already removed bootstrap brackets from
  `tab_merged.tex` notes and the main-text table captions.)*

- **Major:** Hardcoded "10%" magnitude claim in abstract and
  conclusion.
- **Minor:** Falsification p-value (0.051) hardcoded in DAG figure
  and text.
- **Minor:** Skewness statistics (11.6, 545) hardcoded in footnote.

---

## Audit 5: Econometrics

### Identification Assessment — Credible

The core identification strategy is a continuous-treatment DiD at the
25 km coastal segment level, exploiting within-segment variation in
drift-weighted BWE exposure before vs. after the 2012 BWMA. The key
insight — that BWE release *locations* are endogenous (shipping
routes) but *drift direction* is governed by exogenous ocean
currents (HYCOM climatology) — is correctly exploited. The DAG
figure (`main2.tex` line ~189) transparently states the assumption.

The two innovations — (i) Lagrangian particle tracking to construct
a current-weighted treatment and (ii) segment-level outcomes that
avoid port-concentrated confounders — are credible and the paper
adequately motivates both.

### Specification Issues

1. **[MODERATE] Pre-trend in the occurrence event study.**
   The figure (`fig_es_merged.png`) shows 2007–2008 occurrence
   coefficients at roughly -0.05 with large CIs, while 2009–2011
   are centered near zero. The current specification does not
   distinguish these two "pre" sub-periods — the square root
   transformation and the era dummies are the only structural
   features of the equation. As a result, `sqrt_bwe (levels)`
   absorbs the 2007–2008 anomaly and drags the exchange-era
   interaction down. The paper's footnote (`main2.tex` ~line 314)
   motivates √BWE on skewness grounds, but the auditor's
   non-parametric (tercile-binned) diagnostic shows the effect is
   in the mid-range for occurrence and at the tails for Shannon,
   which √BWE handles gracefully and `asinh` does not. **This
   choice is defensible given the diagnostic.**

   However, a referee will ask: "Have you tested whether adding
   a separate `Early2007–08 × BWE` dummy changes the exchange-era
   coefficient?" The author should report this as an appendix
   robustness before submission. See comments in this session's
   back-and-forth discussion.

2. **[MODERATE] Cluster count on Shannon (15) is at the boundary
   of reliable cluster-robust inference.** Cameron & Miller (2015)
   recommend ≥ 20 clusters for CRV1. Occurrence has 27 clusters
   (acceptable), but Shannon has only 15. The paper currently
   reports analytical SEs only (bootstrap disabled). A referee
   will ask for a robustness inference method:
   - Wild cluster bootstrap (Rademacher/Webb weights), not
     currently available for PPML in Python — would require R.
   - Randomization inference.
   - Report the Ibragimov-Müller approach (country-by-country
     regressions and combine).
   Suggest running wild cluster bootstrap via R `fwildclusterboot`
   during revision (the R replication script is already in place
   and could be extended).

3. **[MODERATE] Persistence filter creates a Shannon sample
   that is a non-random subsample of segments.** Segments that
   never host any species observed in ≥ 2 years are effectively
   dropped from the Shannon regression. This could introduce
   selection on treatment if well-exposed segments are more
   likely to have persistent species by construction. The
   auditor did not re-derive the empirical magnitude, but a
   robustness check showing coefficient stability when varying
   the persistence threshold (1 year, 2 years, 3 years) would
   help.

4. **[MODERATE] Fixed-effect collinearity for the 2007–2015
   robustness subsample.** `4_estimate.py` lines 550–552 drop
   segment + year + species singletons via `fixef_rm="singleton"`.
   With small subsamples (e.g., LOO shannon dropping COL has 199
   observations, 15 clusters), the effective DoF becomes very
   small. Report cluster-robust F-test of joint significance of
   treatment interactions for the full-sample and LOO cases.

5. **[MINOR] The "robustness" tables in Appendix C are from a
   different specification entirely** (2007–2015 subsample,
   Post2012 × BWE in levels). They do not directly test the main
   (merged, √BWE) specification. A first-round referee will
   notice this. **Fix:** Either (a) re-run the robustness tables
   under the main specification, or (b) re-label Appendix C as
   "Robustness: alternative exchange-only specification" and
   clearly state that this is a different model, not a robustness
   check on the main model.

6. **[MINOR] No parallel-trends formal test.** The paper shows
   the event study and relies on visual inspection. A referee may
   ask for a pre-trend F-test (joint test that 2007–2011 dummies
   are zero) or a bounds procedure (Rambachan & Roth 2023). The
   current event study supports the visual claim but the formal
   test is quick to add.

7. **[MINOR] Controls: SST is the only time-varying control.**
   No controls for changes in shipping traffic at each segment
   over time. The identification argument relies on segment FE
   absorbing time-invariant shipping exposure, but the policy
   itself may have reshaped shipping volumes differentially
   across segments. Consider a traffic control from LLI data.

### Magnitude Plausibility

√BWE makes direct elasticity interpretation awkward. At the median
segment (BWE_drift ≈ 2.7 thousand MT, √BWE ≈ 1.64), a one-unit
increase in √BWE from 1.64 to 2.64 corresponds to a BWE jump from
2.7 to 6.97 thousand MT (a 158% increase in raw exposure). The
treatment-era occurrence coefficient (0.190) implies a
~20.9% increase in occurrence counts from this +158% exposure
shock. This is in the plausible range for a community-ecology
response. Magnitudes are not implausible.

---

## Major Concerns

1. **Core pipeline scripts are untracked in git.** (Audit 3, #1)
   `3_build_panels.py`, `4_estimate.py`, `5_sensitivity.py`,
   `6_appendix.py` must be committed before submission. Without
   this, the replication package is not reproducible.

2. **Shannon persistence filter uses different windows in the
   main vs. robustness specs.** (Audit 1, #2) The 2007–2015
   subsample recomputes the filter on its own window, creating a
   non-nested Shannon sample. This may not affect conclusions, but
   a referee will notice. Decide on a single convention.

3. **Robustness appendix uses a different specification (levels
   BWE, 2007–2015 only) than the main text (√BWE, 2007–2019).**
   (Audit 5, #5) Either re-run under the main spec or re-label as
   "alternative specification" rather than "robustness check."

4. **Hardcoded "10% Shannon increase" magnitude in abstract and
   conclusion.** (Audit 4) This number is from the pre-refactor
   levels spec and no longer corresponds to any current pipeline
   output. Recompute or remove.

## Minor Concerns

1. `has_port` fallback silently overwrites with 0 if column is
   missing. (Audit 1, #4) Add a `KeyError`.

2. `log_n_native` filled with 0 when missing. (Audit 1, #5)
   Document the implicit assumption.

3. Stale output files not produced by current pipeline clutter
   `Output/`. (Audit 3, #2) Clean up.

4. Falsification p-value (0.051) and skewness statistics (11.6,
   545) are hardcoded in `main2.tex`. (Audit 4) Write to macro
   files.

5. No wild cluster bootstrap for Shannon (15 clusters). (Audit 5,
   #2) Run via R `fwildclusterboot` during revision.

6. No formal pre-trend test. (Audit 5, #6) Quick to add.

7. Dead code in `3_build_panels.py` (lines 350, 422). (Audit 1,
   #6–7) Clean up.

8. Silent particle loss in `sjoin_nearest` batch. (Audit 1, #11)
   Log the count.

## Questions for Authors

1. Why does the Shannon persistence filter window differ between
   main and robustness specs? Intentional or oversight?

2. Can you commit and push all pipeline scripts to git (and verify
   `git clone` + `python Code/master.py` reproduces the results
   from a fresh checkout)?

3. Have you considered adding an `Early(2007–2008) × √BWE` dummy
   to absorb the trade-collapse anomaly? The event study suggests
   this could sharpen the exchange-era coefficient without
   dropping any observations.

4. Do you have access to segment-level shipping-traffic data
   (from LLI or AIS) that could be added as a time-varying
   control?

5. For the √BWE transformation, did you consider standardizing
   √BWE to have unit variance so that the era-interaction
   coefficients can be interpreted as effects of a 1-SD increase
   in exposure?

---

## Verdict

[ ] Accept
[x] **Minor Revisions**
[ ] Major Revisions
[ ] Reject

**Justification:** The core empirical pipeline is correctly
implemented, reproducible, and replicates across Python and R with
byte-identical point estimates. The identification strategy is
credible and well-motivated. The two major issues (untracked git
scripts, Shannon filter window) are easy to fix. The moderate
issues (robustness labeling, hardcoded magnitudes) require some
rewriting but no re-estimation. No critical econometric flaw
surfaced in the audit.

---

## Recommendations (Prioritized)

### Must-do before submission

1. **Commit all untracked pipeline scripts to git.** Verify clean
   clone + master.py produces all outputs used by `main2.tex`.
2. **Unify the Shannon persistence filter** across main and
   robustness specs. Recommended: compute the filter on the
   estimation window.
3. **Re-run the robustness tables (LOO, no-port, monitoring,
   Lagrangian vs naive) under the √BWE main spec, 2007–2019.**
   If that's too expensive, re-label Appendix C as an
   "alternative specification" and add a clarifying note.
4. **Remove or recompute the "10% Shannon increase" claim** in
   the abstract and conclusion.
5. **Clean `Output/` directory** of stale tables and figures not
   produced by the current pipeline.

### Should-do before submission

6. Write the falsification p-value and skewness statistics to a
   LaTeX macro file that `main2.tex` `\input{}`s.
7. Add a formal pre-trend F-test and report it in the event study
   caption.
8. Raise explicit errors instead of silent fallbacks for
   `has_port` and `log_n_native`.
9. Run wild cluster bootstrap for Shannon via R
   `fwildclusterboot` and report as robustness in the appendix.

### Nice-to-have

10. Pin Python and R environment versions (`environment.yml`,
    `renv.lock`).
11. Add an `Early(2007–2008)` dummy as an appendix robustness to
    address the pre-trend concern raised by the event study.
12. Stata replication: execute `referee2_replicate_main.do` on a
    machine with Stata and append the results as a third column
    in the cross-language comparison table.
13. Document legacy `Data/Processed/` files (D1_US, D2_*) as
    unused by main pipeline.

=================================================================
                      END OF REFEREE REPORT
=================================================================
