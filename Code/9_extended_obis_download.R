# ============================================================
#  Download ALL OBIS marine + brackish records for 2007-2019
#  (extends 0_b_obis_all.R from 2007-2015 to 2007-2019)
# ============================================================
#
#  Purpose: Extend the monitoring-effort denominator for the
#  unified Lagrangian analysis covering both D1 (2007-2015)
#  and D2 (2015-2019) periods at transit-country segments.
#
#  NOTE: This is a NEW analysis started 2026-04-11.
#  The original 0_b_obis_all.R (2007-2015) is unchanged.
#  This script produces a SEPARATE output file.
#
#  Output:
#    Data/Processed/obis_all_caribbean_2019.csv
#
#  Usage:
#    conda run -n r-env Rscript Code/9_extended_obis_download.R
#
# ============================================================

rm(list = ls())
gc()

library(dplyr)
library(arrow)
library(readr)

# Caribbean + Pacific Central America bounding box (same as 0_b)
LAT_MIN <- 0
LAT_MAX <- 35
LON_MIN <- -120
LON_MAX <- -55
YEAR_MIN <- 2007
YEAR_MAX <- 2019  # Extended from 2015 to 2019

CHECKPOINT_MARINE <- "Data/Processed/obis_all_caribbean_checkpoint.rds"
CHECKPOINT_BRACKISH <- "Data/Processed/obis_all_caribbean_brackish_checkpoint.rds"
CHECKPOINT_MARINE_EXT <- "Data/Processed/obis_all_caribbean_2016_2019_marine_checkpoint.rds"
CHECKPOINT_BRACKISH_EXT <- "Data/Processed/obis_all_caribbean_2016_2019_brackish_checkpoint.rds"
OUTPUT <- "Data/Processed/obis_all_caribbean_2019.csv"

cat("========================================\n")
cat("  Downloading ALL OBIS marine + brackish records\n")
cat("  Caribbean bbox:", LAT_MIN, "-", LAT_MAX, "N,", LON_MIN, "-", LON_MAX, "W\n")
cat("  Years:", YEAR_MIN, "-", YEAR_MAX, "\n")
cat("  (extends 0_b_obis_all.R to 2019)\n")
cat("========================================\n\n")

# --- Load existing 2007-2015 marine records ---
if (file.exists(CHECKPOINT_MARINE)) {
  cat("Loading existing marine checkpoint (2007-2015)...\n")
  obis_marine_old <- readRDS(CHECKPOINT_MARINE)
  cat("  Marine 2007-2015:", nrow(obis_marine_old), "rows\n")
} else {
  stop("Marine checkpoint not found. Run 0_b_obis_all.R first.")
}

# --- Load existing 2007-2015 brackish records ---
if (file.exists(CHECKPOINT_BRACKISH)) {
  cat("Loading existing brackish checkpoint (2007-2015)...\n")
  obis_brackish_old <- readRDS(CHECKPOINT_BRACKISH)
  cat("  Brackish 2007-2015:", nrow(obis_brackish_old), "rows\n")
} else {
  cat("  No brackish checkpoint found — will download all brackish 2016-2019\n")
  obis_brackish_old <- NULL
}

# --- Download 2016-2019 marine records ---
if (file.exists(CHECKPOINT_MARINE_EXT)) {
  cat("Loading 2016-2019 marine checkpoint...\n")
  obis_marine_new <- readRDS(CHECKPOINT_MARINE_EXT)
  cat("  Marine 2016-2019:", nrow(obis_marine_new), "rows\n")
} else {
  cat("Opening OBIS S3 GeoParquet dataset...\n")
  obis_ds <- arrow::open_dataset(
    arrow::s3_bucket("obis-open-data/occurrence",
                     region = "us-east-1",
                     anonymous = TRUE)
  )

  cat("Downloading marine records for 2016-2019...\n")
  obis_marine_new <- obis_ds %>%
    dplyr::select(dataset_id, interpreted) %>%
    dplyr::filter(
      interpreted$marine == TRUE,
      !is.na(interpreted$species),
      !is.na(interpreted$decimalLatitude),
      !is.na(interpreted$decimalLongitude),
      interpreted$decimalLatitude >= LAT_MIN,
      interpreted$decimalLatitude <= LAT_MAX,
      interpreted$decimalLongitude >= LON_MIN,
      interpreted$decimalLongitude <= LON_MAX,
      interpreted$date_year >= 2016,
      interpreted$date_year <= 2019
    ) %>%
    dplyr::transmute(
      species          = interpreted$species,
      decimalLatitude  = interpreted$decimalLatitude,
      decimalLongitude = interpreted$decimalLongitude,
      date_year        = interpreted$date_year,
      wrims            = interpreted$wrims,
      bathymetry       = interpreted$bathymetry,
      dataset_id       = dataset_id
    ) %>%
    dplyr::collect()

  cat("  Marine 2016-2019:", nrow(obis_marine_new), "records\n")
  saveRDS(obis_marine_new, CHECKPOINT_MARINE_EXT)
  cat("  Saved checkpoint:", CHECKPOINT_MARINE_EXT, "\n")
}

# --- Download 2016-2019 brackish records ---
if (file.exists(CHECKPOINT_BRACKISH_EXT)) {
  cat("Loading 2016-2019 brackish checkpoint...\n")
  obis_brackish_new <- readRDS(CHECKPOINT_BRACKISH_EXT)
  cat("  Brackish 2016-2019:", nrow(obis_brackish_new), "rows\n")
} else {
  if (!exists("obis_ds")) {
    obis_ds <- arrow::open_dataset(
      arrow::s3_bucket("obis-open-data/occurrence",
                       region = "us-east-1",
                       anonymous = TRUE)
    )
  }

  cat("Downloading brackish records for 2016-2019...\n")
  obis_brackish_new <- obis_ds %>%
    dplyr::select(dataset_id, interpreted) %>%
    dplyr::filter(
      interpreted$brackish == TRUE,
      !is.na(interpreted$species),
      !is.na(interpreted$decimalLatitude),
      !is.na(interpreted$decimalLongitude),
      interpreted$decimalLatitude >= LAT_MIN,
      interpreted$decimalLatitude <= LAT_MAX,
      interpreted$decimalLongitude >= LON_MIN,
      interpreted$decimalLongitude <= LON_MAX,
      interpreted$date_year >= 2016,
      interpreted$date_year <= 2019
    ) %>%
    dplyr::transmute(
      species          = interpreted$species,
      decimalLatitude  = interpreted$decimalLatitude,
      decimalLongitude = interpreted$decimalLongitude,
      date_year        = interpreted$date_year,
      wrims            = interpreted$wrims,
      bathymetry       = interpreted$bathymetry,
      dataset_id       = dataset_id
    ) %>%
    dplyr::collect()

  cat("  Brackish 2016-2019:", nrow(obis_brackish_new), "records\n")
  saveRDS(obis_brackish_new, CHECKPOINT_BRACKISH_EXT)
  cat("  Saved checkpoint:", CHECKPOINT_BRACKISH_EXT, "\n")
}

# --- Combine all periods ---
cat("\nCombining all periods (2007-2019)...\n")
obis_all <- dplyr::bind_rows(
  obis_marine_old,
  if (!is.null(obis_brackish_old)) obis_brackish_old else data.frame(),
  obis_marine_new,
  obis_brackish_new
) %>% dplyr::distinct()

cat("Combined (2007-2019, deduplicated):", nrow(obis_all), "rows,",
    n_distinct(obis_all$species), "species\n")

rm(obis_marine_old, obis_brackish_old, obis_marine_new, obis_brackish_new)
gc()

# --- Summary ---
cat("\n--- Summary ---\n")
cat("Total records:", nrow(obis_all), "\n")
cat("Total species:", n_distinct(obis_all$species), "\n")
obis_all$wrims[is.na(obis_all$wrims)] <- FALSE
n_wrims <- sum(obis_all$wrims == TRUE)
n_native <- sum(obis_all$wrims == FALSE)
cat("WRiMS (introduced):", n_wrims, "(", round(100 * n_wrims / nrow(obis_all), 1), "%)\n")
cat("Non-WRiMS (native):", n_native, "(", round(100 * n_native / nrow(obis_all), 1), "%)\n")
cat("\nRecords by year:\n")
print(table(obis_all$date_year))

# --- Aggregate and save ---
obis_agg <- obis_all %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude, species) %>%
  dplyr::summarise(
    n_records = n(),
    wrims = max(wrims, na.rm = TRUE),
    mean_bathymetry = mean(bathymetry, na.rm = TRUE),
    n_datasets = n_distinct(dataset_id),
    .groups = "drop"
  )

cat("\nAggregated to location-species-year:", nrow(obis_agg), "rows\n")
write_csv(obis_agg, OUTPUT)
cat("Saved to:", OUTPUT, "\n")

cat("\n========================================\n")
cat("  Extended download complete (2007-2019)\n")
cat("========================================\n")
