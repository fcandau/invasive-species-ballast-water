# ============================================================
#  Download ALL OBIS marine + brackish records for the Caribbean
#  (not just WRiMS invasives — all species)
# ============================================================
#
#  Purpose: Build the monitoring-effort denominator for the
#  Lagrangian segment analysis. We need to know WHERE scientists
#  surveyed (any species detected) to distinguish "unmonitored"
#  from "monitored but no IAS found." Includes brackish records
#  for consistency with the WRiMS IAS outcome (marine + brackish).
#
#  Uses the same OBIS GeoParquet/S3 approach as
#  0_a_construct_IAS_datasets.R (fast, no API rate limits).
#
#  Output:
#    Data/Processed/obis_all_caribbean.csv
#      Columns: date_year, decimalLongitude, decimalLatitude,
#               species, wrims, bathymetry, n_records, n_datasets
#
#  Usage:
#    conda run -n r-env Rscript Code/0_b_obis_all.R
#
# ============================================================

rm(list = ls())
gc()

library(dplyr)
library(arrow)
library(readr)

# Caribbean + Pacific Central America bounding box
LAT_MIN <- 0
LAT_MAX <- 35
LON_MIN <- -120
LON_MAX <- -55
YEAR_MIN <- 2007
YEAR_MAX <- 2019

CHECKPOINT_MARINE   <- "Data/Processed/obis_all_caribbean_checkpoint.rds"
CHECKPOINT_BRACKISH <- "Data/Processed/obis_all_caribbean_brackish_checkpoint.rds"
OUTPUT              <- "Data/Processed/obis_all_caribbean.csv"

cat("========================================\n")
cat("  Downloading ALL OBIS marine + brackish records\n")
cat("  Caribbean bbox:", LAT_MIN, "-", LAT_MAX, "N,", LON_MIN, "-", LON_MAX, "W\n")
cat("  Years:", YEAR_MIN, "-", YEAR_MAX, "\n")
cat("========================================\n\n")

# --- Helper: download OBIS records for a given environment and year range ---
download_obis <- function(env_filter, year_min, year_max, label) {
  cat(paste0("Downloading ", label, " records (", year_min, "-", year_max, ")...\n"))
  cat("This may take 20-60 minutes...\n")

  obis_ds <- arrow::open_dataset(
    arrow::s3_bucket("obis-open-data/occurrence",
                     region = "us-east-1",
                     anonymous = TRUE)
  )

  # Build filter expression based on environment
  if (env_filter == "marine") {
    result <- obis_ds %>%
      dplyr::select(dataset_id, interpreted) %>%
      dplyr::filter(
        interpreted$marine == TRUE,
        !is.na(interpreted$species),
        !is.na(interpreted$decimalLatitude),
        !is.na(interpreted$decimalLongitude),
        interpreted$decimalLatitude  >= LAT_MIN,
        interpreted$decimalLatitude  <= LAT_MAX,
        interpreted$decimalLongitude >= LON_MIN,
        interpreted$decimalLongitude <= LON_MAX,
        interpreted$date_year >= year_min,
        interpreted$date_year <= year_max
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
  } else {
    result <- obis_ds %>%
      dplyr::select(dataset_id, interpreted) %>%
      dplyr::filter(
        interpreted$brackish == TRUE,
        !is.na(interpreted$species),
        !is.na(interpreted$decimalLatitude),
        !is.na(interpreted$decimalLongitude),
        interpreted$decimalLatitude  >= LAT_MIN,
        interpreted$decimalLatitude  <= LAT_MAX,
        interpreted$decimalLongitude >= LON_MIN,
        interpreted$decimalLongitude <= LON_MAX,
        interpreted$date_year >= year_min,
        interpreted$date_year <= year_max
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
  }

  cat(paste0("  Downloaded: ", nrow(result), " ", label, " records\n"))
  cat(paste0("  Species: ", n_distinct(result$species), "\n"))
  return(result)
}

# --- Marine records (cached checkpoint, or download) ---
if (file.exists(CHECKPOINT_MARINE)) {
  cat("Marine checkpoint found. Loading from:", CHECKPOINT_MARINE, "\n")
  obis_marine <- readRDS(CHECKPOINT_MARINE)
  cat("Marine records:", nrow(obis_marine), "rows,",
      n_distinct(obis_marine$species), "species\n")

  # Check if checkpoint covers full year range
  max_year <- max(obis_marine$date_year, na.rm = TRUE)
  if (max_year < YEAR_MAX) {
    cat("  Checkpoint covers up to", max_year, "— downloading", max_year + 1, "-", YEAR_MAX, "...\n")
    obis_marine_ext <- download_obis("marine", max_year + 1, YEAR_MAX, "marine")
    obis_marine <- dplyr::bind_rows(obis_marine, obis_marine_ext)
    # Update checkpoint with full range
    saveRDS(obis_marine, CHECKPOINT_MARINE)
    cat("  Updated marine checkpoint to", YEAR_MAX, "\n")
  }
} else {
  obis_marine <- download_obis("marine", YEAR_MIN, YEAR_MAX, "marine")
  saveRDS(obis_marine, CHECKPOINT_MARINE)
  cat("Marine checkpoint saved to:", CHECKPOINT_MARINE, "\n")
}

# --- Brackish records (cached checkpoint, or download) ---
if (file.exists(CHECKPOINT_BRACKISH)) {
  cat("Brackish checkpoint found. Loading from:", CHECKPOINT_BRACKISH, "\n")
  obis_brackish <- readRDS(CHECKPOINT_BRACKISH)
  cat("Brackish records:", nrow(obis_brackish), "rows,",
      n_distinct(obis_brackish$species), "species\n")

  # Check if checkpoint covers full year range
  max_year <- max(obis_brackish$date_year, na.rm = TRUE)
  if (max_year < YEAR_MAX) {
    cat("  Checkpoint covers up to", max_year, "— downloading", max_year + 1, "-", YEAR_MAX, "...\n")
    obis_brackish_ext <- download_obis("brackish", max_year + 1, YEAR_MAX, "brackish")
    obis_brackish <- dplyr::bind_rows(obis_brackish, obis_brackish_ext)
    saveRDS(obis_brackish, CHECKPOINT_BRACKISH)
    cat("  Updated brackish checkpoint to", YEAR_MAX, "\n")
  }
} else {
  obis_brackish <- download_obis("brackish", YEAR_MIN, YEAR_MAX, "brackish")
  saveRDS(obis_brackish, CHECKPOINT_BRACKISH)
  cat("Brackish checkpoint saved to:", CHECKPOINT_BRACKISH, "\n")
}

# --- Combine marine + brackish and deduplicate ---
obis_carib <- dplyr::bind_rows(obis_marine, obis_brackish) %>%
  dplyr::distinct()
cat("\nCombined (marine + brackish, deduplicated):", nrow(obis_carib), "rows,",
    n_distinct(obis_carib$species), "species\n")
rm(obis_marine, obis_brackish)
gc()

# ============================================================
# Summary statistics
# ============================================================

cat("\n--- Summary ---\n")
cat("Total records:", nrow(obis_carib), "\n")
cat("Total species:", n_distinct(obis_carib$species), "\n")

# WRiMS vs non-WRiMS
obis_carib$wrims[is.na(obis_carib$wrims)] <- FALSE
n_wrims <- sum(obis_carib$wrims == TRUE)
n_native <- sum(obis_carib$wrims == FALSE)
cat("WRiMS (introduced):", n_wrims, "(", round(100 * n_wrims / nrow(obis_carib), 1), "%)\n")
cat("Non-WRiMS (native):", n_native, "(", round(100 * n_native / nrow(obis_carib), 1), "%)\n")

# Year distribution
cat("\nRecords by year:\n")
print(table(obis_carib$date_year))

# ============================================================
# Save CSV
# ============================================================

# Aggregate to location-species-year level to reduce file size
obis_agg <- obis_carib %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude, species) %>%
  dplyr::summarise(
    n_records = n(),
    wrims = max(wrims, na.rm = TRUE),
    mean_bathymetry = mean(bathymetry, na.rm = TRUE),
    n_datasets = n_distinct(dataset_id),
    .groups = "drop"
  )

cat("\nAggregated to location-species-year:", nrow(obis_agg), "rows\n")
cat("Species:", n_distinct(obis_agg$species), "\n")

write_csv(obis_agg, OUTPUT)
cat("Saved to:", OUTPUT, "\n")

cat("\n========================================\n")
cat("  Download complete (", YEAR_MIN, "-", YEAR_MAX, ")\n")
cat("========================================\n")
