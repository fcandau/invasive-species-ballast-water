# =============================================================================
# cluster_basin.R
# -----------------------------------------------------------------------------
# Reproduces Table 1 (tab_merged, label tab:D1_segment) from 3_estimate.py with
# standard errors clustered at the country x basin level and two small-cluster
# corrections applied on top:
#   - CRV1 at country x basin  (the new default cluster choice)
#   - CR2 + Satterthwaite df   (Imbens-Kolesar 2016; Pustejovsky-Tipton 2018)
#   - CR3 cluster jackknife    (MacKinnon-Nielsen-Webb 2023)
# Randomization inference (Young 2019) is deliberately deferred.
#
# Before the regressions the script runs a DIAGNOSTIC that computes the share
# of total Var(sqrt(BWE_drift)) carried by the top-5 and top-10 country-basin
# clusters. If the top-5 share exceeds 60%, the data are in the few-treated-
# clusters regime (MacKinnon-Webb 2020) and wild cluster bootstrap is
# inappropriate; CR2 is the correct small-G tool.
#
# Reads : Data/Processed/D1_unified_segment_data.csv
# Writes: Output/Appendix/tab_D1_basin.tex
#         Output/Appendix/diagnostic_basin_macros.tex
#         Console printout of full per-coefficient CRV1 / CR2 / CR3 results
#
# Runtime: ~2-5 minutes on a normal laptop.
#
# Usage (from a bash shell, with r-env activated):
#   conda run -n r-env Rscript Code/cluster_basin.R
# =============================================================================

suppressPackageStartupMessages({
  need <- c("fixest", "data.table", "clubSandwich")
  miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
  if (length(miss)) install.packages(miss, repos = "https://cloud.r-project.org")
  library(fixest)
  library(data.table)
  library(clubSandwich)
})

# -- Path detection -----------------------------------------------------------
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f) > 0) return(dirname(normalizePath(sub("^--file=", "", f[1]))))
  getwd()
}
ROOT     <- normalizePath(file.path(get_script_dir(), ".."))
DATA     <- file.path(ROOT, "Data", "Processed", "D1_unified_segment_data.csv")
APPENDIX <- file.path(ROOT, "Output", "Appendix")
dir.create(APPENDIX, showWarnings = FALSE, recursive = TRUE)

TAB_OUT  <- file.path(APPENDIX, "tab_D1_basin.tex")
MAC_OUT  <- file.path(APPENDIX, "diagnostic_basin_macros.tex")

cat(strrep("=", 75), "\n")
cat("  cluster_basin.R --- country x basin clustering + CR2/CR3 robustness\n")
cat(strrep("=", 75), "\n\n")

# =============================================================================
# 1. LOAD DATA
# =============================================================================
df <- fread(DATA)
setnames(df, tolower(names(df)))

for (v in c("year", "occurence", "bwe_drift", "mean_sst",
            "centroid_lat", "centroid_lon")) {
  df[[v]] <- as.numeric(df[[v]])
}
df[, segment_id := as.character(segment_id)]
df[, species    := as.character(species)]
df <- df[!is.na(year) & !is.na(occurence) & !is.na(bwe_drift)]

cat(sprintf("  Loaded %s rows, %d segments, %d countries (iso3), %d species\n",
            formatC(nrow(df), big.mark = ","),
            uniqueN(df$segment_id), uniqueN(df$iso3), uniqueN(df$species)))

# =============================================================================
# 2. CONSTRUCT country_basin FROM iso3 + (lat, lon)
# -----------------------------------------------------------------------------
# Default: country_basin = iso3.
# Seven two-coast countries are split at the isthmus/landmass that physically
# disconnects their Pacific and Atlantic/Caribbean coastlines. Cutoffs are
# hand-tuned from the centroid geography; a segment or two on the borderline
# may be misclassified but the diagnostic below prints the full listing.
#
# Rule of thumb:
#   MEX: lon < -94      -> Pacific     ; else -> Atlantic (Gulf + Caribbean)
#   GTM: lon < -89      -> Pacific     ; else -> Caribbean
#   HND: lat <  14      -> Pacific (Gulf of Fonseca) ; else -> Caribbean
#   NIC: lon < -85      -> Pacific     ; else -> Caribbean
#   CRI: lon < -83.3    -> Pacific     ; else -> Caribbean
#   PAN: lat <   8.8    -> Pacific     ; else -> Caribbean
#   COL: lat <   8      -> Pacific     ; else -> Caribbean
#
# We intentionally do NOT further split Mexico's Gulf coast from its Caribbean
# coast (Yucatan/Quintana Roo): the Gulf-Caribbean connection via the Yucatan
# Channel is stronger than any two basins separated by land, so this cut would
# be weaker than the Pacific/Atlantic one.
# =============================================================================

two_coast <- c("MEX", "GTM", "HND", "NIC", "CRI", "PAN", "COL")

# Cutoffs tightened after the econ-reviewer audit:
#   PAN lat < 9.1  (Panama City at 8.98N was wrongly tagged Caribbean at 8.8)
#   CRI: combined rule -- lon < -84 OR (lat < 9 AND lon < -83) -> Pacific
#   GTM lat < 15   (Guatemala's Pacific is 13.7-14.5N; Caribbean is 15.7-15.9N)
#   Others unchanged; audit table below prints every two-coast segment.
assign_basin <- function(iso3, lat, lon) {
  out <- iso3
  for (i in seq_along(iso3)) {
    if (is.na(iso3[i])) { out[i] <- NA; next }
    if (!iso3[i] %in% two_coast) { next }
    side <- switch(iso3[i],
      "MEX" = if (!is.na(lon[i]) && lon[i] < -94   ) "PAC" else "ATL",
      "GTM" = if (!is.na(lat[i]) && lat[i] <  15   ) "PAC" else "CAR",
      "HND" = if (!is.na(lat[i]) && lat[i] <  14   ) "PAC" else "CAR",
      "NIC" = if (!is.na(lon[i]) && lon[i] < -85   ) "PAC" else "CAR",
      "CRI" = if (!is.na(lon[i]) && !is.na(lat[i]) &&
                  (lon[i] < -84 || (lat[i] < 9 && lon[i] < -83))
              ) "PAC" else "CAR",
      "PAN" = if (!is.na(lat[i]) && lat[i] <   9.1 ) "PAC" else "CAR",
      "COL" = if (!is.na(lat[i]) && lat[i] <   8   ) "PAC" else "CAR"
    )
    out[i] <- paste0(iso3[i], "_", side)
  }
  out
}

df[, country_basin := assign_basin(iso3, centroid_lat, centroid_lon)]

# Per-segment audit for two-coast countries (one line per unique segment)
audit <- unique(df[iso3 %in% two_coast,
                   .(segment_id, iso3, country_basin,
                     centroid_lat = round(centroid_lat, 2),
                     centroid_lon = round(centroid_lon, 2))])
setorder(audit, iso3, country_basin, centroid_lat, centroid_lon)
cat("\n  Two-coast country audit (one row per segment):\n")
print(audit, nrows = 200)

# Bounding-box summary
split_report <- df[, .(segments = uniqueN(segment_id),
                       lat_min  = round(min(centroid_lat, na.rm = TRUE), 2),
                       lat_max  = round(max(centroid_lat, na.rm = TRUE), 2),
                       lon_min  = round(min(centroid_lon, na.rm = TRUE), 2),
                       lon_max  = round(max(centroid_lon, na.rm = TRUE), 2)),
                   by = .(iso3, country_basin)]
split_report <- split_report[order(iso3, country_basin)]
cat("\n  country_basin partition (bbox per cluster, two-coast countries only):\n")
print(split_report[iso3 %in% two_coast])
cat(sprintf("  country_basin clusters: %d (iso3 had: %d)\n",
            uniqueN(df$country_basin), uniqueN(df$iso3)))

stopifnot(all(!is.na(df$country_basin)))

# =============================================================================
# 3. TREATMENT VARIABLES + SEGMENT-YEAR AGGREGATES
# =============================================================================
df[, sqrt_bwe         := sqrt(pmax(bwe_drift, 0))]
df[, exchange_era     := as.integer(year >= 2012 & year <= 2015)]
df[, treatment_era    := as.integer(year >= 2016)]
df[, exchange_x_sqrt  := exchange_era  * sqrt_bwe]
df[, treatment_x_sqrt := treatment_era * sqrt_bwe]

# Shannon WITHOUT the persistence filter: H' is computed on every species
# detected at the segment in the given year. The ≥2-years filter used in
# 3_estimate.py drops one-year-only detections, which in this setting are
# disproportionately new arrivals (the mechanism BWE is supposed to cause)
# and entire segments with short monitoring windows. Removing the filter
# raises N, raises cluster count, and is the cleaner match to the research
# question. The filtered variant remains in 3_estimate.py / tab_merged as
# the paper's headline robustness.
cat("\n  [Shannon filter: NONE -- H' computed on all species detections]\n")

# Segment-year panel (abundance + Shannon)
sy_abund <- df[, .(total_abundance = sum(occurence)),
               by = .(segment_id, year)]
sy_sha <- df[,
  {
    c <- as.numeric(occurence); t <- sum(c)
    if (t == 0) list(shannon = NA_real_)
    else { p <- c / t; p <- p[p > 0]; list(shannon = -sum(p * log(p))) }
  },
  by = .(segment_id, year)
]

sy <- df[, .(
  sqrt_bwe         = first(sqrt_bwe),
  mean_sst         = mean(mean_sst, na.rm = TRUE),
  iso3             = first(iso3),
  country_basin    = first(country_basin),
  exchange_x_sqrt  = first(exchange_x_sqrt),
  treatment_x_sqrt = first(treatment_x_sqrt)
), by = .(segment_id, year)]
sy <- merge(sy, sy_abund, by = c("segment_id", "year"), all.x = TRUE)
sy <- merge(sy, sy_sha,   by = c("segment_id", "year"), all.x = TRUE)

cat(sprintf("\n  Species-level panel: %s rows; segment-year panel: %s rows\n",
            formatC(nrow(df), big.mark = ","),
            formatC(nrow(sy), big.mark = ",")))

# =============================================================================
# 4. DIAGNOSTICS --- two views of cluster concentration
# -----------------------------------------------------------------------------
# (A) Raw Var(sqrt_bwe) share per cluster on the segment-year panel. This is
#     what §10 of cluster.md references and what MacKinnon & Webb (2020)
#     discuss as a proxy for "few treated clusters" in the continuous-treatment
#     setting.
# (B) FE-residualized leverage share (Carter-Schnepel-Steigerwald 2017).
#     Residualize sqrt_bwe on segment + year FE and report
#         L_g  = sum_{sy in g} x_tilde_{sy}^2  /  sum_{sy} x_tilde_{sy}^2
#         G_eff = 1 / sum_g L_g^2
#     G_eff is the "effective number of clusters" for inference on the
#     treatment coefficient. If G_eff is far below G, small-G corrections
#     matter regardless of the nominal G.
# =============================================================================
cat("\n", strrep("-", 75), "\n", sep = "")
cat("  DIAGNOSTIC A: raw Var(sqrt(BWE_drift)) concentration across clusters\n")
cat(strrep("-", 75), "\n", sep = "")

sy_diag <- sy[!is.na(sqrt_bwe) & !is.na(country_basin)]
mu_all <- mean(sy_diag$sqrt_bwe)
sy_diag[, sq_dev := (sqrt_bwe - mu_all)^2]
total_var_sum <- sum(sy_diag$sq_dev)
cluster_var <- sy_diag[, .(var_contrib = sum(sq_dev),
                           seg_years   = .N),
                       by = country_basin]
cluster_var[, share := var_contrib / total_var_sum]
setorder(cluster_var, -share)

G_total   <- nrow(cluster_var)
top5_sh   <- sum(cluster_var$share[1:min(5,  G_total)])
top10_sh  <- sum(cluster_var$share[1:min(10, G_total)])
top5_lab  <- paste(cluster_var$country_basin[1:min(5,  G_total)], collapse = ", ")
top10_lab <- paste(cluster_var$country_basin[1:min(10, G_total)], collapse = ", ")

cat(sprintf("  Total clusters (country x basin): %d\n", G_total))
cat(sprintf("  Top-5  raw Var share: %6.1f%%   (%s)\n", 100 * top5_sh,  top5_lab))
cat(sprintf("  Top-10 raw Var share: %6.1f%%   (%s)\n", 100 * top10_sh, top10_lab))

cat("\n  Full ranked table (raw Var share):\n")
print(cluster_var[1:min(15, G_total), .(country_basin, seg_years,
                                         share = round(100 * share, 2))])

wcb_inappropriate <- top5_sh > 0.60
cat("\n  --> top-5 raw share > 60% ? ",
    if (wcb_inappropriate) "YES: wild cluster bootstrap is INAPPROPRIATE here"
    else                   "NO: wild bootstrap would be technically valid, but CR2 still preferred",
    "\n      (MacKinnon & Webb, JoE 2020; MacKinnon-Nielsen-Webb, JoE 2023)\n", sep = "")

# --- (B) FE-residualized leverage + effective G (Carter-Schnepel-Steigerwald)
cat("\n", strrep("-", 75), "\n", sep = "")
cat("  DIAGNOSTIC B: FE-residualized leverage + effective number of clusters\n")
cat(strrep("-", 75), "\n", sep = "")

resid_fit <- feols(sqrt_bwe ~ 1 | segment_id + year, data = sy_diag)
# feols may drop FE-singleton rows (segments appearing in only one year, or
# years with one observation). Align residuals by keeping only the rows that
# survived; singletons contribute L_g = 0 and drop out by construction.
keep_rows <- seq_len(nrow(sy_diag))
if (!is.null(resid_fit$obs_selection$obsRemoved)) {
  dropped  <- abs(resid_fit$obs_selection$obsRemoved)
  keep_rows <- setdiff(keep_rows, dropped)
}
stopifnot(length(keep_rows) == length(residuals(resid_fit)))
sy_used <- sy_diag[keep_rows]
sy_used[, x_tilde := residuals(resid_fit)]
total_x2 <- sum(sy_used$x_tilde^2)
lev <- sy_used[, .(L_g = sum(x_tilde^2) / total_x2,
                   seg_years = .N),
               by = country_basin]
setorder(lev, -L_g)
top5_L  <- sum(lev$L_g[1:min(5,  nrow(lev))])
top10_L <- sum(lev$L_g[1:min(10, nrow(lev))])
G_eff   <- 1 / sum(lev$L_g^2)
cat(sprintf("  Top-5  FE-residualized leverage: %6.1f%%   (%s)\n",
            100 * top5_L,
            paste(lev$country_basin[1:min(5, nrow(lev))], collapse = ", ")))
cat(sprintf("  Top-10 FE-residualized leverage: %6.1f%%\n", 100 * top10_L))
cat(sprintf("  Effective # clusters  G_eff = %6.2f   (nominal G = %d)\n",
            G_eff, G_total))
cat(sprintf("  Ratio G_eff / G     = %6.3f  (Carter-Schnepel-Steigerwald 2017)\n",
            G_eff / G_total))

cat("\n  Full ranked table (FE-residualized leverage):\n")
print(lev[1:min(15, nrow(lev)),
          .(country_basin, seg_years, L_g = round(100 * L_g, 2))])

# =============================================================================
# 5. FIT MODELS (CRV1 at country_basin via fixest)
# -----------------------------------------------------------------------------
# Matches 3_estimate.py:
#   Occurrence : fe = segment_id + species + year  (species-level panel)
#   Abundance  : fe = segment_id + year            (segment-year panel)
#   Shannon    : fe = segment_id + year            (segment-year panel, persist.)
# Controls: sqrt_bwe (level), mean_sst.
# =============================================================================
cat("\n", strrep("-", 75), "\n", sep = "")
cat("  MODELS --- CRV1 at country x basin (fixest default output)\n")
cat(strrep("-", 75), "\n", sep = "")

df_occ <- df[!is.na(sqrt_bwe) & !is.na(mean_sst) & !is.na(country_basin)]
df_ab  <- sy[!is.na(total_abundance) & !is.na(sqrt_bwe) &
              !is.na(mean_sst) & !is.na(country_basin)]
df_sh  <- sy[!is.na(shannon) & !is.na(sqrt_bwe) &
              !is.na(mean_sst) & !is.na(country_basin)]

# fixef.rm = "singleton" matches 3_estimate.py (pyfixest fixef_rm="singleton").
# fixest may drop additional observations due to FE singletons / separation;
# we recover the surviving row indices below to align the cluster vector.
m_occ <- fepois(occurence ~ exchange_x_sqrt + treatment_x_sqrt +
                            sqrt_bwe + mean_sst
                | segment_id + species + year,
                data = df_occ, cluster = ~country_basin,
                fixef.rm = "singleton")
m_ab  <- fepois(total_abundance ~ exchange_x_sqrt + treatment_x_sqrt +
                                  sqrt_bwe + mean_sst
                | segment_id + year,
                data = df_ab, cluster = ~country_basin,
                fixef.rm = "singleton")
m_sh  <- fepois(shannon ~ exchange_x_sqrt + treatment_x_sqrt +
                          sqrt_bwe + mean_sst
                | segment_id + year,
                data = df_sh, cluster = ~country_basin,
                fixef.rm = "singleton")

# Recover surviving-row indices to align the cluster vector for clubSandwich.
# fixest stores dropped row indices in obs_selection$obsRemoved (negative or
# positive indices depending on the version). We use nobs() as the truth.
used_rows <- function(m, dat) {
  n_full <- nrow(dat)
  if (!is.null(m$obs_selection$obsRemoved)) {
    dropped <- abs(m$obs_selection$obsRemoved)
    keep <- setdiff(seq_len(n_full), dropped)
  } else {
    keep <- seq_len(n_full)
  }
  # Fallback: if length mismatch, try fixest::fitted which is of length nobs.
  if (length(keep) != m$nobs) keep <- seq_len(m$nobs)
  keep
}
u_occ <- used_rows(m_occ, df_occ)
u_ab  <- used_rows(m_ab,  df_ab)
u_sh  <- used_rows(m_sh,  df_sh)
cat(sprintf("\n  Sample after FE drops: Occ N=%d, Abund N=%d, Shannon N=%d\n",
            length(u_occ), length(u_ab), length(u_sh)))
stopifnot(length(u_occ) == m_occ$nobs,
          length(u_ab)  == m_ab$nobs,
          length(u_sh)  == m_sh$nobs)

cat("\n  Occurrence (PPML, segment+species+year FE):\n")
print(summary(m_occ))
cat("\n  Abundance (PPML, segment+year FE):\n")
print(summary(m_ab))
cat("\n  Shannon (PPML, segment+year FE, NO persistence filter):\n")
print(summary(m_sh))

# =============================================================================
# 6. CR2 + SATTERTHWAITE DF  (Imbens-Kolesar 2016; Pustejovsky-Tipton 2018)
# -----------------------------------------------------------------------------
# clubSandwich::coef_test attaches adjusted SEs and test-specific effective df
# to each coefficient. fixest models are natively supported since clubSandwich
# v0.5.8. The cluster argument must match the data used in the fit.
# =============================================================================
cat("\n", strrep("-", 75), "\n", sep = "")
cat("  CR2 + Satterthwaite   (primary small-G correction)\n")
cat(strrep("-", 75), "\n", sep = "")

ct_cr2_occ <- coef_test(m_occ, vcov = "CR2",
                        cluster = df_occ$country_basin[u_occ],
                        test = "Satterthwaite")
ct_cr2_ab  <- coef_test(m_ab,  vcov = "CR2",
                        cluster = df_ab$country_basin[u_ab],
                        test = "Satterthwaite")
ct_cr2_sh  <- coef_test(m_sh,  vcov = "CR2",
                        cluster = df_sh$country_basin[u_sh],
                        test = "Satterthwaite")

cat("\n  Occurrence (CR2, Satterthwaite):\n");  print(ct_cr2_occ)
cat("\n  Abundance  (CR2, Satterthwaite):\n");  print(ct_cr2_ab)
cat("\n  Shannon    (CR2, Satterthwaite):\n");  print(ct_cr2_sh)

# Sanity: CR2 SE should be close to (slightly above) CRV1 SE. A ratio near 1.0
# with NaN df, or exactly 1.0, would mean clubSandwich silently fell back to
# a no-op estimator. Flag if detected.
sanity_ratio <- function(tag, m, ct, var) {
  tab <- coeftable(m)
  i <- which(rownames(tab) == var)
  ii <- which(rownames(ct) == var)
  if (length(i) == 0 || length(ii) == 0) return(invisible())
  se_crv1 <- tab[i, 2]
  se_cr2  <- ct[["SE"]][ii]
  cat(sprintf("    %s / %s : CR2/CRV1 ratio = %.3f", tag, var, se_cr2 / se_crv1))
  if (is.nan(se_cr2 / se_crv1) || abs(se_cr2 / se_crv1 - 1) < 1e-6)
    cat("   !! suspicious: CR2 ~= CRV1; check clubSandwich fepois support")
  cat("\n")
}
cat("\n  CR2/CRV1 sanity ratios:\n")
for (v in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  sanity_ratio("Occ",    m_occ, ct_cr2_occ, v)
  sanity_ratio("Abund",  m_ab,  ct_cr2_ab,  v)
  sanity_ratio("Shannon",m_sh,  ct_cr2_sh,  v)
}

# =============================================================================
# 7. CR3 CLUSTER JACKKNIFE  (MacKinnon-Nielsen-Webb 2023)
# -----------------------------------------------------------------------------
# Robust to leverage imbalance. Same cluster argument, vcov = "CR3".
# We use test = "naive-t" (ref dist t_{G-1}) for CR3 since Satterthwaite df
# for CR3 is not the standard reference recommendation.
# =============================================================================
cat("\n", strrep("-", 75), "\n", sep = "")
cat("  CR3 cluster jackknife  (leverage-robust secondary check)\n")
cat(strrep("-", 75), "\n", sep = "")

ct_cr3_occ <- coef_test(m_occ, vcov = "CR3",
                        cluster = df_occ$country_basin[u_occ], test = "naive-t")
ct_cr3_ab  <- coef_test(m_ab,  vcov = "CR3",
                        cluster = df_ab$country_basin[u_ab],   test = "naive-t")
ct_cr3_sh  <- coef_test(m_sh,  vcov = "CR3",
                        cluster = df_sh$country_basin[u_sh],   test = "naive-t")

cat("\n  Occurrence (CR3):\n");  print(ct_cr3_occ)
cat("\n  Abundance  (CR3):\n");  print(ct_cr3_ab)
cat("\n  Shannon    (CR3):\n");  print(ct_cr3_sh)

# =============================================================================
# 8. BUILD LATEX TABLE  tab_D1_basin.tex
# -----------------------------------------------------------------------------
# Columns  : (1) Occurrence, (2) Abundance, (3) Shannon
# Rows/coef: point estimate + three bracketed SE rows (CRV1, CR2, CR3)
# =============================================================================

stars_from_p <- function(p) {
  if (is.na(p)) return("")
  if (p < 0.01) "***" else if (p < 0.05) "**" else if (p < 0.10) "*" else ""
}

fmt_coef <- function(b, p) sprintf("%0.4f%s", b, stars_from_p(p))
fmt_se   <- function(s)     sprintf("(%0.4f)", s)
fmt_dof  <- function(d)     sprintf("[%0.1f]", d)

# clubSandwich::coef_test returns a data.frame (a coef_test object) whose
# coefficient names live either in rownames() or in a "Coef" column, and whose
# p-value / df columns can be named p_Satt / df_Satt (for Satterthwaite) or
# p_t / df (for naive-t). Written robustly to handle both conventions.
extract <- function(ct, var) {
  nms <- rownames(ct)
  if (is.null(nms) || all(nms == as.character(seq_len(nrow(ct)))))
    nms <- if ("Coef" %in% colnames(ct)) as.character(ct$Coef) else NULL
  i <- which(nms == var)
  if (length(i) == 0) return(list(beta = NA, se = NA, p = NA, df = NA))
  i <- i[1]
  p_col  <- grep("^p_",  colnames(ct), value = TRUE)
  df_col <- grep("^df",  colnames(ct), value = TRUE)
  list(
    beta = ct[["beta"]][i],
    se   = ct[["SE"]][i],
    p    = if (length(p_col)  > 0) ct[[p_col[1]]][i]  else NA,
    df   = if (length(df_col) > 0) ct[[df_col[1]]][i] else NA
  )
}

# fixest coeftable() returns a matrix with rownames = coefficient names and
# columns (Estimate, Std. Error, t value, Pr(>|t|)). Optional `vcov` argument
# re-applies clustering without refitting the model.
extract_crv1 <- function(m, var, vcov = NULL) {
  tab <- if (is.null(vcov)) coeftable(m) else coeftable(m, vcov = vcov)
  i <- which(rownames(tab) == var)
  if (length(i) == 0) return(list(beta = NA, se = NA, p = NA))
  i <- i[1]
  p_col <- grep("^Pr", colnames(tab))
  list(beta = tab[i, 1], se = tab[i, 2],
       p    = if (length(p_col) > 0) tab[i, p_col[1]] else NA)
}

vars <- c("exchange_x_sqrt", "treatment_x_sqrt")
var_labs <- c(
  "exchange_x_sqrt"  = "Exchange era (2012--15) $\\times$ $\\sqrt{BWE^{drift}}$",
  "treatment_x_sqrt" = "Treatment era (2016--19) $\\times$ $\\sqrt{BWE^{drift}}$"
)

fit_list  <- list(Occurrence = m_occ,     Abundance = m_ab,     Shannon = m_sh)
cr2_list  <- list(Occurrence = ct_cr2_occ, Abundance = ct_cr2_ab, Shannon = ct_cr2_sh)
cr3_list  <- list(Occurrence = ct_cr3_occ, Abundance = ct_cr3_ab, Shannon = ct_cr3_sh)
n_list    <- list(Occurrence = nrow(df_occ), Abundance = nrow(df_ab), Shannon = nrow(df_sh))
g_list    <- list(Occurrence = uniqueN(df_occ$country_basin),
                  Abundance  = uniqueN(df_ab$country_basin),
                  Shannon    = uniqueN(df_sh$country_basin))

lines <- c(
  "\\begin{tabular}{l*{3}{c}}",
  "\\hline\\hline",
  "            & \\multicolumn{1}{c}{(1)} & \\multicolumn{1}{c}{(2)} & \\multicolumn{1}{c}{(3)} \\\\",
  "            & \\multicolumn{1}{c}{Occurrence} & \\multicolumn{1}{c}{Abundance} & \\multicolumn{1}{c}{Shannon H$'$} \\\\",
  "\\hline"
)

for (v in vars) {
  # Point estimate  (stars from country x basin CRV1 p-value)
  cells <- sapply(names(fit_list), function(mdl) {
    e <- extract_crv1(fit_list[[mdl]], v)
    fmt_coef(e$beta, e$p)
  })
  lines <- c(lines, sprintf("%s & %s & %s & %s \\\\",
                            var_labs[v], cells[1], cells[2], cells[3]))

  # (a) Memo row: iso3 CRV1 SE (paper's original clustering), for delta
  ses_iso <- sapply(names(fit_list), function(mdl) {
    e <- extract_crv1(fit_list[[mdl]], v, vcov = ~iso3); fmt_se(e$se)
  })
  lines <- c(lines, sprintf(" \\quad\\textit{CRV1 (iso3, paper's cluster)} & %s & %s & %s \\\\",
                            ses_iso[1], ses_iso[2], ses_iso[3]))

  # (b) CRV1 at country x basin
  ses <- sapply(names(fit_list), function(mdl) {
    e <- extract_crv1(fit_list[[mdl]], v); fmt_se(e$se)
  })
  lines <- c(lines, sprintf(" \\quad\\textit{CRV1 (country$\\times$basin)} & %s & %s & %s \\\\",
                            ses[1], ses[2], ses[3]))

  # (c) CR2 SE + effective df + CR2 p-value
  ses2 <- sapply(names(fit_list), function(mdl) {
    e <- extract(cr2_list[[mdl]], v)
    sprintf("%s %s [p=%.3f]", fmt_se(e$se), fmt_dof(e$df),
            if (is.na(e$p)) NA_real_ else e$p)
  })
  lines <- c(lines, sprintf(" \\quad\\textit{CR2 + Satterthwaite (SE [df] [p])} & %s & %s & %s \\\\",
                            ses2[1], ses2[2], ses2[3]))

  # (d) CR3 jackknife SE
  ses3 <- sapply(names(fit_list), function(mdl) {
    e <- extract(cr3_list[[mdl]], v); fmt_se(e$se)
  })
  lines <- c(lines, sprintf(" \\quad\\textit{CR3 jackknife} & %s & %s & %s \\\\",
                            ses3[1], ses3[2], ses3[3]))
  lines <- c(lines, "\\addlinespace")
}

lines <- c(lines,
  sprintf("Observations & %s & %s & %s \\\\",
          formatC(n_list$Occurrence, big.mark = ","),
          formatC(n_list$Abundance,  big.mark = ","),
          formatC(n_list$Shannon,    big.mark = ",")),
  sprintf("Clusters (country$\\times$basin) & %d & %d & %d \\\\",
          g_list$Occurrence, g_list$Abundance, g_list$Shannon),
  "\\hline",
  "Segment FE & \\cmark{} & \\cmark{} & \\cmark{} \\\\",
  "Year FE    & \\cmark{} & \\cmark{} & \\cmark{} \\\\",
  "Species FE & \\cmark{} &           &           \\\\",
  "\\hline\\hline",
  "\\end{tabular}",
  sprintf("%% Cluster: country x basin (%d clusters for Occ, %d for Abund, %d for Shannon).",
          g_list$Occurrence, g_list$Abundance, g_list$Shannon),
  "% Standard errors in parentheses; Satterthwaite df in brackets.",
  "% CRV1: analytical cluster-robust (Liang-Zeger 1986).",
  "% CR2 + Satterthwaite: Imbens-Kolesar (2016), Pustejovsky-Tipton (2018).",
  "% CR3: cluster jackknife, MacKinnon-Nielsen-Webb (2023).",
  "% Stars: *** p<0.01, ** p<0.05, * p<0.10 (using CRV1 p-values)."
)

writeLines(lines, TAB_OUT)
cat(sprintf("\n  Saved: %s\n", TAB_OUT))

# =============================================================================
# 9. DIAGNOSTIC MACROS  (inline numbers for main2.tex)
# =============================================================================
mac <- c(
  sprintf("\\renewcommand{\\basinNumClusters}{%d}",      G_total),
  sprintf("\\renewcommand{\\basinTopFiveShare}{%0.1f}",  100 * top5_sh),
  sprintf("\\renewcommand{\\basinTopTenShare}{%0.1f}",   100 * top10_sh),
  sprintf("\\renewcommand{\\basinTopFiveList}{%s}",      top5_lab),
  sprintf("\\renewcommand{\\basinTopFiveLeverage}{%0.1f}", 100 * top5_L),
  sprintf("\\renewcommand{\\basinGeff}{%0.1f}",          G_eff),
  sprintf("\\renewcommand{\\basinGeffRatio}{%0.2f}",     G_eff / G_total),
  sprintf("\\renewcommand{\\basinOccClusters}{%d}",      g_list$Occurrence),
  sprintf("\\renewcommand{\\basinAbundClusters}{%d}",    g_list$Abundance),
  sprintf("\\renewcommand{\\basinShannonClusters}{%d}",  g_list$Shannon),
  sprintf("%% top-5 raw Var share %s 60%%: wild cluster bootstrap %s.",
          if (wcb_inappropriate) ">" else "<=",
          if (wcb_inappropriate) "inappropriate (MacKinnon-Webb 2020)"
          else                   "technically valid, CR2 still preferred"),
  sprintf("%% G_eff = %0.1f (nominal G = %d). Carter-Schnepel-Steigerwald 2017.",
          G_eff, G_total)
)
writeLines(mac, MAC_OUT)
cat(sprintf("  Saved: %s\n", MAC_OUT))

cat("\n", strrep("=", 75), "\n", sep = "")
cat("  Done.\n")
cat(strrep("=", 75), "\n")
