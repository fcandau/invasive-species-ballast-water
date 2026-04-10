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
#  Uses the same OBIS GeoParquet/S3 approach as Julie's
#  0_construct_IAS_datasets.R (fast, no API rate limits).
#
#  Output:
#    Data/Processed/obis_all_caribbean.csv
#      Columns: date_year, decimalLongitude, decimalLatitude,
#               species, wrims, bathymetry, dataset_id
#
#  Usage:
#    conda run -n r-env Rscript Code/6c_download_obis_all.R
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
YEAR_MAX <- 2015

CHECKPOINT <- "Data/Processed/obis_all_caribbean_checkpoint.rds"
OUTPUT <- "Data/Processed/obis_all_caribbean.csv"

# ============================================================
# Connect to OBIS GeoParquet on S3
# ============================================================

cat("========================================\n")
cat("  Downloading ALL OBIS marine + brackish records\n")
cat("  Caribbean bbox:", LAT_MIN, "-", LAT_MAX, "N,", LON_MIN, "-", LON_MAX, "W\n")
cat("  Years:", YEAR_MIN, "-", YEAR_MAX, "\n")
cat("========================================\n\n")

CHECKPOINT_BRACKISH <- "Data/Processed/obis_all_caribbean_brackish_checkpoint.rds"

# --- Load marine records (cached checkpoint, or download from OBIS S3) ---
if (file.exists(CHECKPOINT)) {
  cat("Marine checkpoint found. Loading from:", CHECKPOINT, "\n")
  obis_marine <- readRDS(CHECKPOINT)
  cat("Marine records:", nrow(obis_marine), "rows,",
      n_distinct(obis_marine$species), "species\n")
} else {
  cat("Marine checkpoint not found. Downloading from OBIS S3 GeoParquet...\n")
  cat("Filtering: marine=TRUE, Caribbean bbox, 2007-2015\n")
  cat("This may take 20-60 minutes...\n")

  obis_ds <- arrow::open_dataset(
    arrow::s3_bucket("obis-open-data/occurrence",
                     region = "us-east-1",
                     anonymous = TRUE)
  )

  obis_marine <- obis_ds %>%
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
      interpreted$date_year >= YEAR_MIN,
      interpreted$date_year <= YEAR_MAX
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

  cat("Downloaded:", nrow(obis_marine), "marine records\n")
  cat("Species:", n_distinct(obis_marine$species), "\n")

  saveRDS(obis_marine, CHECKPOINT)
  cat("Marine checkpoint saved to:", CHECKPOINT, "\n")
}

# --- Download brackish records (separate checkpoint) ---
if (file.exists(CHECKPOINT_BRACKISH)) {
  cat("Brackish checkpoint found. Loading from:", CHECKPOINT_BRACKISH, "\n")
  obis_brackish <- readRDS(CHECKPOINT_BRACKISH)
  cat("Brackish records:", nrow(obis_brackish), "rows,",
      n_distinct(obis_brackish$species), "species\n")
} else {
  cat("Opening OBIS S3 GeoParquet dataset for brackish records...\n")

  obis_ds <- arrow::open_dataset(
    arrow::s3_bucket("obis-open-data/occurrence",
                     region = "us-east-1",
                     anonymous = TRUE)
  )

  cat("Filtering: brackish=TRUE, Caribbean bbox, 2007-2015\n")
  cat("This may take 10-30 minutes...\n")

  obis_brackish <- obis_ds %>%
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
      interpreted$date_year >= YEAR_MIN,
      interpreted$date_year <= YEAR_MAX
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

  cat("Downloaded:", nrow(obis_brackish), "records\n")
  cat("Species:", n_distinct(obis_brackish$species), "\n")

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
cat("WRiMS (invasive):", n_wrims, "(", round(100 * n_wrims / nrow(obis_carib), 1), "%)\n")
cat("Non-WRiMS (native):", n_native, "(", round(100 * n_native / nrow(obis_carib), 1), "%)\n")

# Bathymetry filter
shallow <- abs(obis_carib$bathymetry) <= 200 | is.na(obis_carib$bathymetry)
cat("Shallow (|bathy| <= 200m):", sum(shallow), "(", round(100 * sum(shallow) / nrow(obis_carib), 1), "%)\n")

# Unique datasets (monitoring effort proxy)
n_datasets <- n_distinct(obis_carib$dataset_id)
cat("Unique dataset IDs:", n_datasets, "\n")

# Year distribution
cat("\nRecords by year:\n")
print(table(obis_carib$date_year))

# ============================================================
# Save CSV
# ============================================================

# Aggregate to location-species-year level to reduce file size
# (same collapsing logic as Julie's IS_region_total)
obis_agg <- obis_carib %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude, species) %>%
  dplyr::summarise(
    n_records = n(),
    wrims = max(wrims, na.rm = TRUE),  # TRUE if any record is WRiMS
    mean_bathymetry = mean(bathymetry, na.rm = TRUE),
    n_datasets = n_distinct(dataset_id),
    .groups = "drop"
  )

cat("\nAggregated to location-species-year:", nrow(obis_agg), "rows\n")
cat("Species:", n_distinct(obis_agg$species), "\n")

write_csv(obis_agg, OUTPUT)
cat("Saved to:", OUTPUT, "\n")

cat("\n========================================\n")
cat("  Download complete\n")
cat("========================================\n")
