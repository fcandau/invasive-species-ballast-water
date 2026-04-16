# ============================================================================
# referee2_replicate_main.R
# Independent R replication of the merged √BWE specification from 4_estimate.py
# Referee 2 cross-language replication — DO NOT edit author code.
#
# Reads: Data/Processed/D1_unified_segment_data.csv (author's processed panel)
# Compares to tab_merged.tex and tab_merged_composition.tex from 4_estimate.py
# ============================================================================

suppressPackageStartupMessages({
  library(fixest)
  library(data.table)
})

# Robust ROOT detection: try sys.frame (sourced), commandArgs (Rscript), fallback to cwd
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
ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
DATA <- file.path(ROOT, "Data", "Processed", "D1_unified_segment_data.csv")

cat("=", strrep("=", 70), "\n", sep = "")
cat("  Referee 2 — R replication (fixest)\n")
cat("=", strrep("=", 70), "\n", sep = "")
cat("  Input: ", DATA, "\n", sep = "")

# ---------------------------------------------------------------------------
# Load panel
# ---------------------------------------------------------------------------
df <- fread(DATA)
setnames(df, tolower(names(df)))
df[, segment_id := as.character(segment_id)]
df[, species := as.character(species)]
df[, occurence := as.numeric(occurence)]
df[, bwe_drift := as.numeric(bwe_drift)]
df[, mean_sst := as.numeric(mean_sst)]

# Construct sqrt BWE + era interactions (same recipe as 4_estimate.py)
df[, sqrt_bwe        := sqrt(bwe_drift)]
df[, exchange_era    := as.integer(year >= 2012 & year <= 2015)]
df[, treatment_era   := as.integer(year >= 2016)]
df[, exchange_x_sqrt := exchange_era * sqrt_bwe]
df[, treatment_x_sqrt := treatment_era * sqrt_bwe]

cat("  Rows: ", nrow(df), "\n", sep = "")
cat("  Segments: ", uniqueN(df$segment_id), "\n", sep = "")
cat("  Countries: ", uniqueN(df$iso3), "\n", sep = "")
cat("  Species: ", uniqueN(df$species), "\n", sep = "")

# ---------------------------------------------------------------------------
# Segment-year aggregation for segment-year outcomes
# ---------------------------------------------------------------------------

# Shannon with persistence filter (species observed in >= 2 years)
df[, n_yrs_species := uniqueN(year), by = .(segment_id, species)]
persistent <- df[n_yrs_species >= 2]

sy_sha <- persistent[,
  {
    c <- as.numeric(occurence)
    t <- sum(c)
    if (t == 0) {
      sh <- NA_real_
    } else {
      p <- c / t
      p <- p[p > 0]
      sh <- -sum(p * log(p))
    }
    list(shannon = sh)
  },
  by = .(segment_id, year)
]

# Richness
sy_rich <- df[, .(richness = uniqueN(species)), by = .(segment_id, year)]

# Total abundance
sy_abund <- df[, .(total_abundance = sum(occurence)), by = .(segment_id, year)]

# Number of common species (share >= 5%)
sy_ncom <- df[,
  {
    c <- as.numeric(occurence)
    t <- sum(c)
    nc <- if (t == 0) NA_integer_ else as.integer(sum((c / t) >= 0.05))
    list(n_common = nc)
  },
  by = .(segment_id, year)
]

# Berger-Parker = max(p_i)
sy_bp <- df[,
  {
    c <- as.numeric(occurence)
    t <- sum(c)
    bp <- if (t == 0) NA_real_ else max(c) / t
    list(berger_parker = bp)
  },
  by = .(segment_id, year)
]

# Segment-year base panel
sy <- df[, .(
  sqrt_bwe         = first(sqrt_bwe),
  bwe_drift        = first(bwe_drift),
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

cat("  Segment-years: ", nrow(sy), "\n", sep = "")

# ---------------------------------------------------------------------------
# Regressions — mirror 4_estimate.py exactly
# ---------------------------------------------------------------------------

xvars_str <- "exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst"

cat("\n", strrep("=", 72), "\n", sep = "")
cat("  PART 1: Main table\n")
cat(strrep("=", 72), "\n", sep = "")

# Column 1: Occurrence (species-level) with 3-way FE
fit_occ <- fepois(
  as.formula(paste("occurence ~", xvars_str, "| segment_id + year + species")),
  data    = df,
  cluster = "iso3"
)

# Column 2: Total abundance (segment-year)
fit_abund <- fepois(
  as.formula(paste("total_abundance ~", xvars_str, "| segment_id + year")),
  data    = sy[!is.na(total_abundance)],
  cluster = "iso3"
)

# Column 3: Shannon (segment-year, persistence-filtered)
fit_sha <- fepois(
  as.formula(paste("shannon ~", xvars_str, "| segment_id + year")),
  data    = sy[!is.na(shannon)],
  cluster = "iso3"
)

cat("\n--- Main table (PPML) ---\n")
etable(list(fit_occ, fit_abund, fit_sha),
       headers = c("Occurrence", "Abundance", "Shannon"),
       keep = c("exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe", "mean_sst"),
       digits = 4)

# ---------------------------------------------------------------------------
cat("\n", strrep("=", 72), "\n", sep = "")
cat("  PART 2: Composition table\n")
cat(strrep("=", 72), "\n", sep = "")

fit_rich <- fepois(
  as.formula(paste("richness ~", xvars_str, "| segment_id + year")),
  data    = sy[!is.na(richness)],
  cluster = "iso3"
)

fit_ncom <- fepois(
  as.formula(paste("n_common ~", xvars_str, "| segment_id + year")),
  data    = sy[!is.na(n_common)],
  cluster = "iso3"
)

fit_bp <- feols(
  as.formula(paste("berger_parker ~", xvars_str, "| segment_id + year")),
  data    = sy[!is.na(berger_parker)],
  cluster = "iso3"
)

cat("\n--- Composition (PPML for Rich/NCommon, OLS for Berger-Parker) ---\n")
etable(list(fit_rich, fit_ncom, fit_bp),
       headers = c("Richness", "N common", "Berger-Parker"),
       keep = c("exchange_x_sqrt", "treatment_x_sqrt", "sqrt_bwe", "mean_sst"),
       digits = 4)

# ---------------------------------------------------------------------------
# Save comparison CSV for automated cross-language diff
# ---------------------------------------------------------------------------

extract_row <- function(fit, name) {
  cf <- coef(fit)
  se <- se(fit)
  pv <- pvalue(fit)
  data.frame(
    spec     = name,
    exch_b   = unname(cf["exchange_x_sqrt"]),
    exch_se  = unname(se["exchange_x_sqrt"]),
    exch_p   = unname(pv["exchange_x_sqrt"]),
    treat_b  = unname(cf["treatment_x_sqrt"]),
    treat_se = unname(se["treatment_x_sqrt"]),
    treat_p  = unname(pv["treatment_x_sqrt"]),
    nobs     = fit$nobs,
    stringsAsFactors = FALSE
  )
}

results_R <- rbind(
  extract_row(fit_occ,   "Occurrence"),
  extract_row(fit_abund, "Abundance"),
  extract_row(fit_sha,   "Shannon"),
  extract_row(fit_rich,  "Richness"),
  extract_row(fit_ncom,  "NCommon"),
  extract_row(fit_bp,    "BergerParker")
)

out_csv <- file.path(ROOT, "Code", "replication", "referee2_results_R.csv")
fwrite(results_R, out_csv)
cat("\n  Saved: ", out_csv, "\n", sep = "")

cat("\n", strrep("=", 72), "\n", sep = "")
cat("  R replication complete.\n")
cat(strrep("=", 72), "\n", sep = "")
