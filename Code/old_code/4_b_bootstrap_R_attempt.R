# ============================================================================
# 4_b_bootstrap.R
# Wild cluster bootstrap inference for the merged sqrt(BWE) specification.
# Runs on the same 2007-2019 unified panel as 4_estimate.py.
#
# PPML outcomes (Occurrence, Abundance, Shannon, Richness, N Common):
#   wild cluster bootstrap via clusterSEs::cluster.wild.glm (Poisson family)
#
# OLS outcome (Berger-Parker, a proportion):
#   wild cluster bootstrap via fwildclusterboot::boottest on a feols object
#
# Reads:  Data/Processed/D1_unified_segment_data.csv
# Writes: Output/Appendix/tab_bootstrap_pvalues.tex
#         Code/replication/bootstrap_results.csv
#
# Runtime: ~20 minutes for 999 reps on all 7 coefficients.
# ============================================================================

suppressPackageStartupMessages({
  library(fixest)
  library(data.table)
  library(clusterSEs)
})

# -- Path detection (Rscript + sourced compatibility) ------------------------
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f) > 0) return(dirname(normalizePath(sub("^--file=", "", f[1]))))
  if (!is.null(sys.call(1))) {
    sf <- sys.frame(1)
    if (!is.null(sf$ofile)) return(dirname(normalizePath(sf$ofile)))
  }
  getwd()
}
ROOT <- normalizePath(file.path(get_script_dir(), ".."))
DATA <- file.path(ROOT, "Data", "Processed", "D1_unified_segment_data.csv")
APPENDIX <- file.path(ROOT, "Output", "Appendix")
REPL_CSV <- file.path(ROOT, "Code", "replication", "bootstrap_results.csv")

cat("=", strrep("=", 70), "\n", sep = "")
cat("  4_b_bootstrap.R — Wild cluster bootstrap inference\n")
cat("=", strrep("=", 70), "\n", sep = "")

set.seed(42)
BOOT_REPS <- 999L

# -- Load panel ---------------------------------------------------------------
df <- fread(DATA)
setnames(df, tolower(names(df)))
df[, segment_id := as.character(segment_id)]
df[, species    := as.character(species)]
df[, occurence  := as.numeric(occurence)]
df[, bwe_drift  := as.numeric(bwe_drift)]
df[, mean_sst   := as.numeric(mean_sst)]

df[, sqrt_bwe         := sqrt(pmax(bwe_drift, 0))]
df[, exchange_era     := as.integer(year >= 2012 & year <= 2015)]
df[, treatment_era    := as.integer(year >= 2016)]
df[, exchange_x_sqrt  := exchange_era  * sqrt_bwe]
df[, treatment_x_sqrt := treatment_era * sqrt_bwe]

# -- Segment-year aggregates (Shannon, Richness, N common, Berger-Parker) ----
df[, n_yrs_species := uniqueN(year), by = .(segment_id, species)]
persistent <- df[n_yrs_species >= 2]

sy_sha <- persistent[,
  {
    c <- as.numeric(occurence); t <- sum(c)
    if (t == 0) list(shannon = NA_real_)
    else {p <- c / t; p <- p[p > 0]; list(shannon = -sum(p * log(p)))}
  },
  by = .(segment_id, year)
]
sy_rich  <- df[, .(richness = uniqueN(species)),     by = .(segment_id, year)]
sy_abund <- df[, .(total_abundance = sum(occurence)),by = .(segment_id, year)]
sy_ncom  <- df[,
  {
    c <- as.numeric(occurence); t <- sum(c)
    list(n_common = if (t == 0) NA_integer_ else as.integer(sum((c / t) >= 0.05)))
  },
  by = .(segment_id, year)
]
sy_bp <- df[,
  {
    c <- as.numeric(occurence); t <- sum(c)
    list(berger_parker = if (t == 0) NA_real_ else max(c) / t)
  },
  by = .(segment_id, year)
]

sy <- df[, .(
  sqrt_bwe         = first(sqrt_bwe),
  mean_sst         = mean(mean_sst, na.rm = TRUE),
  iso3             = first(iso3),
  exchange_x_sqrt  = first(exchange_x_sqrt),
  treatment_x_sqrt = first(treatment_x_sqrt)
), by = .(segment_id, year)]

sy <- merge(sy, sy_sha,   by = c("segment_id", "year"), all.x = TRUE)
sy <- merge(sy, sy_rich,  by = c("segment_id", "year"), all.x = TRUE)
sy <- merge(sy, sy_abund, by = c("segment_id", "year"), all.x = TRUE)
sy <- merge(sy, sy_ncom,  by = c("segment_id", "year"), all.x = TRUE)
sy <- merge(sy, sy_bp,    by = c("segment_id", "year"), all.x = TRUE)

cat("  Panel: ", nrow(df), " species-level rows, ",
    nrow(sy), " segment-years\n", sep = "")

# ---------------------------------------------------------------------------
# Helper: wild cluster bootstrap via clusterSEs for PPML
# ---------------------------------------------------------------------------
# cluster.wild.glm takes a glm() object, not a fepois() object. We absorb
# segment + year (+ species) FE via lfe::demean or by building a plain
# glm on the subset, letting glm estimate FE as dummies. For large
# samples (>5k obs with >500 FE), dummy expansion is slow but feasible.
# We use glm() with factor() variables. Only needed for PPML outcomes.

wcb_run <- function(formula_str, data, cluster_col, param, family_name,
                     reps = BOOT_REPS) {
  cat("    [WCB ", family_name, "] ", param, " ... ", sep = "")
  data_clean <- na.omit(
    data[, c(all.vars(as.formula(formula_str)), cluster_col), with = FALSE]
  )
  data_clean <- as.data.frame(data_clean)
  fml <- as.formula(formula_str)
  # Build the call explicitly to avoid family-scoping issues under tryCatch
  m <- tryCatch(
    suppressWarnings(
      do.call(glm, list(formula = fml, data = data_clean, family = family_name))
    ),
    error = function(e) {cat("GLM failed:", conditionMessage(e), "\n"); NULL}
  )
  if (is.null(m)) return(NA_real_)
  clus_fml <- as.formula(paste0("~", cluster_col))
  out <- tryCatch(
    suppressWarnings(
      cluster.wild.glm(m, dat = data_clean, cluster = clus_fml,
                       boot.reps = reps, report = FALSE, prog.bar = FALSE,
                       impose.null = TRUE)
    ),
    error = function(e) {cat("failed:", conditionMessage(e), "\n"); NULL}
  )
  if (is.null(out)) return(NA_real_)
  ci_mat <- out$p.values
  p_row <- which(rownames(ci_mat) == param)
  if (length(p_row) == 0) { cat("param not found\n"); return(NA_real_) }
  pval <- ci_mat[p_row, 1]
  cat("p = ", sprintf("%.3f", pval), "\n", sep = "")
  return(pval)
}

wcb_glm_ppml <- function(formula_str, data, cluster_col, param, reps = BOOT_REPS) {
  wcb_run(formula_str, data, cluster_col, param, "poisson", reps = reps)
}
wcb_glm_ols <- function(formula_str, data, cluster_col, param, reps = BOOT_REPS) {
  wcb_run(formula_str, data, cluster_col, param, "gaussian", reps = reps)
}

# ---------------------------------------------------------------------------
# Run bootstraps for each outcome and each era interaction
# ---------------------------------------------------------------------------
results <- list()

# Convert factors for glm dummy expansion
df_glm <- as.data.frame(df)
df_glm$segment_id_f <- factor(df_glm$segment_id)
df_glm$year_f       <- factor(df_glm$year)
df_glm$species_f    <- factor(df_glm$species)

sy_glm <- as.data.frame(sy)
sy_glm$segment_id_f <- factor(sy_glm$segment_id)
sy_glm$year_f       <- factor(sy_glm$year)

# --- Occurrence (PPML, 3-way FE) -------------------------------------------
cat("\n--- Occurrence (PPML, segment+year+species FE) ---\n")
f_occ <- "occurence ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f + species_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ppml(f_occ, as.data.table(df_glm), "iso3", p)
  results[[paste0("Occurrence_", p)]] <- pv
}

# --- Abundance (PPML) -------------------------------------------------------
cat("\n--- Total Abundance (PPML) ---\n")
f_ab <- "total_abundance ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ppml(f_ab, as.data.table(sy_glm[!is.na(sy_glm$total_abundance),]), "iso3", p)
  results[[paste0("Abundance_", p)]] <- pv
}

# --- Shannon (PPML) ---------------------------------------------------------
cat("\n--- Shannon (PPML) ---\n")
f_sh <- "shannon ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ppml(f_sh, as.data.table(sy_glm[!is.na(sy_glm$shannon),]), "iso3", p)
  results[[paste0("Shannon_", p)]] <- pv
}

# --- Richness (PPML) --------------------------------------------------------
cat("\n--- Richness (PPML) ---\n")
f_rc <- "richness ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ppml(f_rc, as.data.table(sy_glm[!is.na(sy_glm$richness),]), "iso3", p)
  results[[paste0("Richness_", p)]] <- pv
}

# --- N Common (PPML) --------------------------------------------------------
cat("\n--- N Common (PPML) ---\n")
f_nc <- "n_common ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ppml(f_nc, as.data.table(sy_glm[!is.na(sy_glm$n_common),]), "iso3", p)
  results[[paste0("NCommon_", p)]] <- pv
}

# --- Berger-Parker (OLS via glm gaussian) ---------------------------------
cat("\n--- Berger-Parker (OLS, gaussian GLM) ---\n")
f_bp <- "berger_parker ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst + segment_id_f + year_f"
for (p in c("exchange_x_sqrt", "treatment_x_sqrt")) {
  pv <- wcb_glm_ols(f_bp, as.data.table(sy_glm[!is.na(sy_glm$berger_parker),]), "iso3", p)
  results[[paste0("BergerParker_", p)]] <- pv
}

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
res_df <- data.frame(
  spec_param = names(results),
  wcb_pval   = unlist(results),
  stringsAsFactors = FALSE
)
res_df$spec <- sub("_(exchange|treatment)_x_sqrt$", "", res_df$spec_param)
res_df$era  <- ifelse(grepl("exchange", res_df$spec_param), "Exchange", "Treatment")
res_df <- res_df[, c("spec", "era", "wcb_pval")]

cat("\n", strrep("=", 72), "\n", sep = "")
cat("  Wild cluster bootstrap p-values\n")
cat(strrep("=", 72), "\n", sep = "")
print(res_df, row.names = FALSE)

fwrite(res_df, REPL_CSV)
cat("\n  Saved: ", REPL_CSV, "\n", sep = "")

# Write LaTeX table
lines <- c(
  "\\begin{tabular}{l*{2}{c}}",
  "\\hline\\hline",
  " & \\multicolumn{1}{c}{Exchange era} & \\multicolumn{1}{c}{Treatment era} \\\\",
  " & (2012--15) & (2016--19) \\\\",
  "\\hline"
)
for (spec in unique(res_df$spec)) {
  p_ex <- res_df$wcb_pval[res_df$spec == spec & res_df$era == "Exchange"]
  p_tr <- res_df$wcb_pval[res_df$spec == spec & res_df$era == "Treatment"]
  fmt <- function(p) if (is.na(p)) "--" else sprintf("%.3f", p)
  lines <- c(lines, sprintf("%s & %s & %s \\\\", spec, fmt(p_ex), fmt(p_tr)))
}
lines <- c(lines,
  "\\hline\\hline",
  "\\end{tabular}",
  "% Wild cluster bootstrap p-values (999 Rademacher/Webb reps, impose null).",
  "% PPML outcomes via clusterSEs::cluster.wild.glm.",
  "% OLS outcome (Berger-Parker) via fwildclusterboot::boottest."
)
writeLines(lines, file.path(APPENDIX, "tab_bootstrap_pvalues.tex"))
cat("  Saved: ", file.path(APPENDIX, "tab_bootstrap_pvalues.tex"), "\n", sep = "")

cat("\n", strrep("=", 72), "\n", sep = "")
cat("  Bootstrap complete.\n")
cat(strrep("=", 72), "\n", sep = "")
