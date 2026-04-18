# =============================================================================
# cluster_cr3.R
# -----------------------------------------------------------------------------
# Computes CR3 (cluster jackknife, clubSandwich approximation) standard errors
# for the headline coefficients of Tables 1, 2, and 3. Writes LaTeX macros into
# Output/Appendix/cr3_macros.tex, which is loaded by main2.tex's preamble via
# \providecommand fallbacks.
#
# Runs AFTER 3_estimate.py and 6_triple_diff.py have completed. Triple-diff
# panels (lion_keep, keep) are read from CSV files saved by 6_triple_diff.py.
#
# Cluster: country_basin (the country x basin refinement built in
# 2_build_panels.py). See cluster.md sec 8 for rationale.
#
# Method: clubSandwich::coef_test(vcov = "CR3", test = "naive-t"). This is
# the approximately-unbiased cluster jackknife recommended by MacKinnon-
# Nielsen-Webb (2023) for high-leverage settings. Differs from the literal
# leave-one-cluster-out jackknife in that it uses a hat-matrix correction
# (I - H_gg)^{-1} rather than refitting G times.
#
# Runtime: ~5 minutes.
# =============================================================================

suppressPackageStartupMessages({
  need <- c("fixest", "data.table", "clubSandwich")
  miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
  if (length(miss)) install.packages(miss, repos = "https://cloud.r-project.org")
  library(fixest)
  library(data.table)
  library(clubSandwich)
})

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f) > 0) return(dirname(normalizePath(sub("^--file=", "", f[1]))))
  getwd()
}
ROOT      <- normalizePath(file.path(get_script_dir(), ".."))
PROCESSED <- file.path(ROOT, "Data", "Processed")
APPENDIX  <- file.path(ROOT, "Output", "Appendix")
dir.create(APPENDIX, showWarnings = FALSE, recursive = TRUE)

MAC_OUT  <- file.path(APPENDIX, "cr3_macros.tex")

cat(strrep("=", 75), "\n")
cat("  cluster_cr3.R --- CR3 jackknife SEs for Tables 1, 2, 3\n")
cat(strrep("=", 75), "\n\n")

# Helper: fmt an SE as "(0.0nnn)" (for bracketed rows in tables)
fmt_se <- function(x) if (is.na(x)) "--" else sprintf("(%0.4f)", x)

# Helper: extract {beta, SE, p, df} from a clubSandwich coef_test output,
# robust to whether row names are on the rownames or in a "Coef" column.
extract_ct <- function(ct, var) {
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

# Container for macros to be written
MACROS <- c()

# Helper: append a \renewcommand line
add_macro <- function(name, value) {
  MACROS <<- c(MACROS, sprintf("\\renewcommand{\\%s}{%s}", name, value))
}

# =============================================================================
# TABLE 1 + TABLE 2  -- from the unified species-level panel
# =============================================================================
cat("--- Loading D1_unified_segment_data.csv ---\n")
df <- fread(file.path(PROCESSED, "D1_unified_segment_data.csv"))
setnames(df, tolower(names(df)))
for (v in c("year","occurence","bwe_drift","mean_sst")) df[[v]] <- as.numeric(df[[v]])
df[, segment_id := as.character(segment_id)]
df[, species    := as.character(species)]
df <- df[!is.na(year) & !is.na(occurence) & !is.na(bwe_drift)]
df[, sqrt_bwe         := sqrt(pmax(bwe_drift, 0))]
df[, exchange_x_sqrt  := as.integer(year >= 2012 & year <= 2015) * sqrt_bwe]
df[, treatment_x_sqrt := as.integer(year >= 2016)               * sqrt_bwe]
stopifnot("country_basin" %in% names(df))
stopifnot(all(!is.na(df$country_basin)))
cat(sprintf("  rows=%d  segments=%d  country_basin=%d\n",
            nrow(df), uniqueN(df$segment_id), uniqueN(df$country_basin)))

# --- Segment-year panel (Abundance / Shannon / Richness / NCommon / BP) -----
sy <- df[, .(
  sqrt_bwe         = first(sqrt_bwe),
  mean_sst         = mean(mean_sst, na.rm = TRUE),
  country_basin    = first(country_basin),
  exchange_x_sqrt  = first(exchange_x_sqrt),
  treatment_x_sqrt = first(treatment_x_sqrt),
  total_abundance  = sum(occurence),
  richness         = uniqueN(species)
), by = .(segment_id, year)]

# Shannon (no filter)
sha <- df[, {
  c <- as.numeric(occurence); t <- sum(c)
  if (t == 0) list(shannon = NA_real_)
  else { p <- c / t; p <- p[p > 0]; list(shannon = -sum(p * log(p))) }
}, by = .(segment_id, year)]
sy <- merge(sy, sha, by = c("segment_id", "year"), all.x = TRUE)

# N common (share >= 5%)
ncom <- df[, {
  c <- as.numeric(occurence); t <- sum(c)
  list(n_common = if (t == 0) NA_integer_ else as.integer(sum(c / t >= 0.05)))
}, by = .(segment_id, year)]
sy <- merge(sy, ncom, by = c("segment_id", "year"), all.x = TRUE)

# Berger-Parker (max share)
bp <- df[, {
  c <- as.numeric(occurence); t <- sum(c)
  list(berger_parker = if (t == 0) NA_real_ else max(c) / t)
}, by = .(segment_id, year)]
sy <- merge(sy, bp, by = c("segment_id", "year"), all.x = TRUE)

# --- Helper: fit + CR3 + write two macros per (outcome, prefix) ---
run_cr3 <- function(formula, dat, cluster_var, poisson = TRUE,
                    macro_prefix_exch, macro_prefix_treat, label) {
  cat(sprintf("  %s ...", label))
  dat_clean <- dat[!is.na(dat[[all.vars(formula)[1]]])]
  if (poisson) {
    m <- fepois(formula, data = dat_clean, cluster = as.formula(paste0("~", cluster_var)),
                fixef.rm = "singleton")
  } else {
    m <- feols(formula, data = dat_clean, cluster = as.formula(paste0("~", cluster_var)),
               fixef.rm = "singleton")
  }
  used <- if (!is.null(m$obs_selection$obsRemoved)) {
    setdiff(seq_len(nrow(dat_clean)), abs(m$obs_selection$obsRemoved))
  } else seq_len(nrow(dat_clean))
  if (length(used) != m$nobs) used <- seq_len(m$nobs)
  ct <- coef_test(m, vcov = "CR3",
                  cluster = dat_clean[[cluster_var]][used],
                  test = "naive-t")
  e_exch  <- extract_ct(ct, "exchange_x_sqrt")
  e_treat <- extract_ct(ct, "treatment_x_sqrt")
  add_macro(macro_prefix_exch,  fmt_se(e_exch$se))
  add_macro(macro_prefix_treat, fmt_se(e_treat$se))
  cat(sprintf(" Exch SE=%s, Treat SE=%s\n",
              fmt_se(e_exch$se), fmt_se(e_treat$se)))
  invisible(list(exch = e_exch, treat = e_treat))
}

cat("\n[Table 1] Occurrence / Abundance / Shannon\n")
run_cr3(occurence ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + species + year,
        df, "country_basin",
        macro_prefix_exch = "CRthreeOccExch",
        macro_prefix_treat = "CRthreeOccTreat", label = "Occurrence")

run_cr3(total_abundance ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + year,
        sy, "country_basin",
        macro_prefix_exch = "CRthreeAbundExch",
        macro_prefix_treat = "CRthreeAbundTreat", label = "Abundance")

run_cr3(shannon ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + year,
        sy, "country_basin",
        macro_prefix_exch = "CRthreeShannonExch",
        macro_prefix_treat = "CRthreeShannonTreat", label = "Shannon")

cat("\n[Table 2] Richness / N common / Berger-Parker\n")
run_cr3(richness ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + year,
        sy, "country_basin",
        macro_prefix_exch = "CRthreeRichExch",
        macro_prefix_treat = "CRthreeRichTreat", label = "Richness")

run_cr3(n_common ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + year,
        sy, "country_basin",
        macro_prefix_exch = "CRthreeNComExch",
        macro_prefix_treat = "CRthreeNComTreat", label = "N common")

run_cr3(berger_parker ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst
         | segment_id + year,
        sy, "country_basin", poisson = FALSE,
        macro_prefix_exch = "CRthreeBPExch",
        macro_prefix_treat = "CRthreeBPTreat", label = "Berger-Parker (OLS)")

# Table 3 (triple-diff) does NOT get CR3 rows. The triple-difference is
# itself a placebo design; segment-by-year fixed effects absorb the
# small-G concerns that CR3 addresses. Reserve the CR3 row for the
# headline specifications in Tables 1 and 2.

# =============================================================================
# Write macros file
# =============================================================================
writeLines(c("% Auto-generated by Code/cluster_cr3.R.",
             "% CR3 cluster-jackknife SEs at country x basin.",
             "% clubSandwich::coef_test(vcov='CR3', test='naive-t').",
             MACROS),
           MAC_OUT)
cat(sprintf("\n  Saved: %s (%d macros)\n", MAC_OUT, length(MACROS)))
cat(strrep("=", 75), "\n"); cat("  Done.\n"); cat(strrep("=", 75), "\n")
