# ============================================================
#  OBIS download for the segment-level Lagrangian analysis
# ============================================================
#
#  Two clearly-separated sections:
#
#    SECTION 1 -- WRiMS (introduced) species occurrences
#       Output: Data/Processed/IS_region_total.csv
#       Purpose: invasive-species occurrences for the
#                segment-species-year panel (2_build_panels.py).
#
#    SECTION 2 -- ALL marine + brackish species occurrences
#       Output: Data/Processed/obis_all_caribbean.csv
#       Purpose: monitoring-effort denominator (n_native) so
#                segments with zero WRiMS records can be
#                distinguished from "monitored but no IAS".
#
#  Both sections pull from OBIS via GeoParquet on AWS S3
#  (anonymous, no API rate limits).
#
#  Caches (rebuild only if missing):
#    Data/Processed/obis_raw_checkpoint.rds                    (Section 1)
#    Data/Processed/obis_all_caribbean_checkpoint.rds          (Section 2 marine)
#    Data/Processed/obis_all_caribbean_brackish_checkpoint.rds (Section 2 brackish)
#
#  Usage:
#    conda run -n r-env Rscript Code/0_obis_download.R
#
# ============================================================

rm(list = ls())
gc()


# ============================================================
# PACKAGES
# ============================================================

library(dplyr)
library(arrow)
library(readr)


# ============================================================
# COMMON PARAMETERS
# ============================================================

# Caribbean + Pacific Central America bounding box (used in Section 2 only;
# Section 1 takes the WRiMS species worldwide and lets the segment-assignment
# step in 2_build_panels.py do the spatial subsetting).
LAT_MIN <- 0
LAT_MAX <- 35
LON_MIN <- -120
LON_MAX <- -55

YEAR_MIN <- 2007
YEAR_MAX <- 2019


# ############################################################
#  SECTION 1 -- WRiMS species (marine + brackish), worldwide
# ############################################################

cat("\n========================================\n")
cat("  SECTION 1: WRiMS species via OBIS GeoParquet\n")
cat("========================================\n")

obis_ds <- arrow::open_dataset(
  arrow::s3_bucket("obis-open-data/occurrence",
                   region = "us-east-1",
                   anonymous = TRUE)
)

CHECKPOINT_WRIMS <- "Data/Processed/obis_raw_checkpoint.rds"

if (file.exists(CHECKPOINT_WRIMS)) {
  cat("Checkpoint found. Loading from:", CHECKPOINT_WRIMS, "\n")
  obis_raw <- readRDS(CHECKPOINT_WRIMS)
  cat("Loaded:", nrow(obis_raw), "rows,", n_distinct(obis_raw$species), "species\n")
} else {
  cat("Filtering: wrims=TRUE, marine=TRUE OR brackish=TRUE\n")
  cat("This may take several minutes...\n")

  # Marine WRiMS species
  obis_marine <- obis_ds %>%
    dplyr::select(interpreted) %>%
    dplyr::filter(
      interpreted$wrims == TRUE,
      interpreted$marine == TRUE,
      !is.na(interpreted$species),
      !is.na(interpreted$decimalLatitude),
      !is.na(interpreted$decimalLongitude)
    ) %>%
    dplyr::transmute(
      occurrenceID     = interpreted$occurrenceID,
      species          = interpreted$species,
      decimalLatitude  = interpreted$decimalLatitude,
      decimalLongitude = interpreted$decimalLongitude,
      date_year        = interpreted$date_year,
      eventDate        = interpreted$eventDate,
      bathymetry       = interpreted$bathymetry,
      sst              = interpreted$sst,
      sss              = interpreted$sss,
      shoredistance    = interpreted$shoredistance
    ) %>%
    dplyr::collect()

  cat("Marine WRiMS records:", nrow(obis_marine), "\n")

  # Brackish WRiMS species
  obis_brackish <- obis_ds %>%
    dplyr::select(interpreted) %>%
    dplyr::filter(
      interpreted$wrims == TRUE,
      interpreted$brackish == TRUE,
      !is.na(interpreted$species),
      !is.na(interpreted$decimalLatitude),
      !is.na(interpreted$decimalLongitude)
    ) %>%
    dplyr::transmute(
      occurrenceID     = interpreted$occurrenceID,
      species          = interpreted$species,
      decimalLatitude  = interpreted$decimalLatitude,
      decimalLongitude = interpreted$decimalLongitude,
      date_year        = interpreted$date_year,
      eventDate        = interpreted$eventDate,
      bathymetry       = interpreted$bathymetry,
      sst              = interpreted$sst,
      sss              = interpreted$sss,
      shoredistance    = interpreted$shoredistance
    ) %>%
    dplyr::collect()

  cat("Brackish WRiMS records:", nrow(obis_brackish), "\n")

  # Combine and deduplicate by occurrenceID
  obis_raw <- dplyr::bind_rows(obis_marine, obis_brackish) %>%
    dplyr::distinct(occurrenceID, .keep_all = TRUE)

  cat("Combined (marine + brackish, deduplicated):", nrow(obis_raw), "\n")
  cat("Species:", n_distinct(obis_raw$species), "\n")

  rm(obis_marine, obis_brackish)
  gc()

  saveRDS(obis_raw, CHECKPOINT_WRIMS)
  cat("Checkpoint saved to:", CHECKPOINT_WRIMS, "\n")
}


# --- Duplicate check ---

cat("\n--- DUPLICATE CHECK ---\n")

n_total <- nrow(obis_raw)
n_unique_id <- n_distinct(obis_raw$occurrenceID)
n_true_dupl <- n_total - n_unique_id

cat("Total rows:", n_total, "\n")
cat("Unique occurrenceIDs:", n_unique_id, "\n")
cat("True duplicates (same occurrenceID):", n_true_dupl, "(",
    round(n_true_dupl / n_total * 100, 2), "%)\n")

n_unique_values <- obis_raw %>%
  dplyr::distinct(species, decimalLatitude, decimalLongitude, date_year,
                  bathymetry, sst, sss, shoredistance) %>%
  nrow()
n_same_values <- n_unique_id - n_unique_values

cat("Distinct observations with identical values:", n_same_values, "\n")
cat("Unique value combinations:", n_unique_values, "\n")

if (n_true_dupl > 0) {
  cat("\n--- TRUE DUPLICATE STATISTICS (same occurrenceID) ---\n")

  dupl_ids <- obis_raw %>%
    dplyr::count(occurrenceID, sort = TRUE) %>%
    dplyr::filter(n > 1)

  cat("OccurrenceIDs appearing more than once:", nrow(dupl_ids), "\n")
  cat("Max repetitions for a single ID:", max(dupl_ids$n), "\n")

  true_dupl_rows <- obis_raw %>%
    dplyr::filter(occurrenceID %in% dupl_ids$occurrenceID)

  cat("\nTrue duplicates by species (top 20):\n")
  print(as.data.frame(
    true_dupl_rows %>%
      dplyr::count(species, sort = TRUE) %>%
      dplyr::slice_head(n = 20)
  ))

  cat("\nTrue duplicates by year (top 20):\n")
  print(as.data.frame(
    true_dupl_rows %>%
      dplyr::count(date_year, sort = TRUE) %>%
      dplyr::slice_head(n = 20)
  ))

  cat("---\n")

  n_before <- nrow(obis_raw)
  obis_raw <- obis_raw %>%
    dplyr::distinct(occurrenceID, .keep_all = TRUE)
  n_after <- nrow(obis_raw)

  cat("Deduplication: removed", n_before - n_after, "true duplicates\n")
  cat("Rows after deduplication:", n_after, "\n")

  n_remaining_dupl <- n_after - n_distinct(obis_raw$occurrenceID)
  if (n_remaining_dupl > 0) {
    stop("ERROR: ", n_remaining_dupl, " true duplicates still remain after deduplication.")
  }
  cat("Verification passed: no true duplicates remain.\n")
}

obis_raw <- obis_raw %>%
  dplyr::select(-occurrenceID, -eventDate)
cat("occurrenceID and eventDate columns removed.\n")
cat("---\n")


# --- Aggregate to (year, lon, lat, species) and write ---

IS_region_total <- obis_raw %>%
  dplyr::filter(date_year >= YEAR_MIN, date_year <= YEAR_MAX) %>%
  dplyr::mutate(nb = 1) %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude,
                  species) %>%
  dplyr::summarise(
    occurence           = sum(nb),
    mean_bathymetry     = mean(bathymetry, na.rm = TRUE),
    mean_sst            = mean(sst, na.rm = TRUE),
    mean_sss            = mean(sss, na.rm = TRUE),
    mean_shore_distance = mean(shoredistance, na.rm = TRUE),
    .groups = "drop"
  )

write.csv(IS_region_total, file = "Data/Processed/IS_region_total.csv")

cat("IS_region_total:", nrow(IS_region_total), "rows,",
    n_distinct(IS_region_total$species), "species\n")

# Free memory before Section 2
rm(obis_raw, IS_region_total)
gc()


# ############################################################
#  SECTION 2 -- ALL marine + brackish species (Caribbean bbox)
# ############################################################

cat("\n========================================\n")
cat("  SECTION 2: ALL OBIS marine + brackish (monitoring denominator)\n")
cat("  Caribbean bbox:", LAT_MIN, "-", LAT_MAX, "N,", LON_MIN, "-", LON_MAX, "W\n")
cat("  Years:", YEAR_MIN, "-", YEAR_MAX, "\n")
cat("========================================\n\n")

CHECKPOINT_MARINE   <- "Data/Processed/obis_all_caribbean_checkpoint.rds"
CHECKPOINT_BRACKISH <- "Data/Processed/obis_all_caribbean_brackish_checkpoint.rds"
OUTPUT_ALL          <- "Data/Processed/obis_all_caribbean.csv"

# --- Helper: download all OBIS records for a given environment ---
download_obis_all <- function(env_filter, year_min, year_max, label) {
  cat(paste0("Downloading ", label, " records (", year_min, "-", year_max, ")...\n"))
  cat("This may take 20-60 minutes...\n")

  obis_ds <- arrow::open_dataset(
    arrow::s3_bucket("obis-open-data/occurrence",
                     region = "us-east-1",
                     anonymous = TRUE)
  )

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

# --- Marine records ---
if (file.exists(CHECKPOINT_MARINE)) {
  cat("Marine checkpoint found. Loading from:", CHECKPOINT_MARINE, "\n")
  obis_marine <- readRDS(CHECKPOINT_MARINE)
  cat("Marine records:", nrow(obis_marine), "rows,",
      n_distinct(obis_marine$species), "species\n")

  max_year <- max(obis_marine$date_year, na.rm = TRUE)
  if (max_year < YEAR_MAX) {
    cat("  Checkpoint covers up to", max_year, "- downloading", max_year + 1, "-", YEAR_MAX, "...\n")
    obis_marine_ext <- download_obis_all("marine", max_year + 1, YEAR_MAX, "marine")
    obis_marine <- dplyr::bind_rows(obis_marine, obis_marine_ext)
    saveRDS(obis_marine, CHECKPOINT_MARINE)
    cat("  Updated marine checkpoint to", YEAR_MAX, "\n")
  }
} else {
  obis_marine <- download_obis_all("marine", YEAR_MIN, YEAR_MAX, "marine")
  saveRDS(obis_marine, CHECKPOINT_MARINE)
  cat("Marine checkpoint saved to:", CHECKPOINT_MARINE, "\n")
}

# --- Brackish records ---
if (file.exists(CHECKPOINT_BRACKISH)) {
  cat("Brackish checkpoint found. Loading from:", CHECKPOINT_BRACKISH, "\n")
  obis_brackish <- readRDS(CHECKPOINT_BRACKISH)
  cat("Brackish records:", nrow(obis_brackish), "rows,",
      n_distinct(obis_brackish$species), "species\n")

  max_year <- max(obis_brackish$date_year, na.rm = TRUE)
  if (max_year < YEAR_MAX) {
    cat("  Checkpoint covers up to", max_year, "- downloading", max_year + 1, "-", YEAR_MAX, "...\n")
    obis_brackish_ext <- download_obis_all("brackish", max_year + 1, YEAR_MAX, "brackish")
    obis_brackish <- dplyr::bind_rows(obis_brackish, obis_brackish_ext)
    saveRDS(obis_brackish, CHECKPOINT_BRACKISH)
    cat("  Updated brackish checkpoint to", YEAR_MAX, "\n")
  }
} else {
  obis_brackish <- download_obis_all("brackish", YEAR_MIN, YEAR_MAX, "brackish")
  saveRDS(obis_brackish, CHECKPOINT_BRACKISH)
  cat("Brackish checkpoint saved to:", CHECKPOINT_BRACKISH, "\n")
}

# --- Combine, deduplicate, summarise, write ---
obis_carib <- dplyr::bind_rows(obis_marine, obis_brackish) %>%
  dplyr::distinct()
cat("\nCombined (marine + brackish, deduplicated):", nrow(obis_carib), "rows,",
    n_distinct(obis_carib$species), "species\n")
rm(obis_marine, obis_brackish)
gc()

cat("\n--- Summary ---\n")
cat("Total records:", nrow(obis_carib), "\n")
cat("Total species:", n_distinct(obis_carib$species), "\n")

obis_carib$wrims[is.na(obis_carib$wrims)] <- FALSE
n_wrims  <- sum(obis_carib$wrims == TRUE)
n_native <- sum(obis_carib$wrims == FALSE)
cat("WRiMS (introduced):", n_wrims, "(", round(100 * n_wrims / nrow(obis_carib), 1), "%)\n")
cat("Non-WRiMS (native):", n_native, "(", round(100 * n_native / nrow(obis_carib), 1), "%)\n")

cat("\nRecords by year:\n")
print(table(obis_carib$date_year))

# Aggregate to location-species-year to reduce file size
obis_agg <- obis_carib %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude, species) %>%
  dplyr::summarise(
    n_records       = n(),
    wrims           = max(wrims, na.rm = TRUE),
    mean_bathymetry = mean(bathymetry, na.rm = TRUE),
    n_datasets      = n_distinct(dataset_id),
    .groups         = "drop"
  )

cat("\nAggregated to location-species-year:", nrow(obis_agg), "rows\n")
cat("Species:", n_distinct(obis_agg$species), "\n")

write_csv(obis_agg, OUTPUT_ALL)
cat("Saved to:", OUTPUT_ALL, "\n")

cat("\n========================================\n")
cat("  Download complete (", YEAR_MIN, "-", YEAR_MAX, ")\n")
cat("========================================\n")
