# ============================================================
#  Invasive marine species occurrences and ballast water
#  treatment data preparation for econometric estimation
# ============================================================
#
#  Last update: 2026-04-01
#
#  Description:
#    Downloads marine/brackish invasive species occurrences from
#    OBIS (GeoParquet) using two species lists (WRiMS and GRIIS).
#    Assigns occurrences to ports via constrained Voronoi (MAX_DIST_KM).
#    Constructs ballast water exchange (D1) and treatment (D2)
#    variables. Produces estimation datasets merging species
#    occurrences with treatment variables.
#
#  REQUIRED FILES (in Data/Raw/):
#    - world_port_index.shp         : World Port Index (NGA)
#        Source: https://msi.nga.mil/Publications/WPI
#    - griis_alien_species_by_country.csv : GRIIS alien species list
#        Source: http://www.griis.org/ (Global Register of Introduced and Invasive Species)
#    - nbic_tank_level_ballast.csv  : NBIC tank-level ballast water management data
#        Source: National Ballast Information Clearinghouse, Smithsonian Environmental
#        Research Center. https://nbic.si.edu/ (restricted access)
#    - lloyds_vessel_movements.csv  : Lloyd's List Intelligence vessel movements
#        Source: Lloyd's List Intelligence (licensed, 2016-2021)
#    - ship_bwts_installations.csv  : BWTS installation records
#        Source: Derived from NBIC treatment system reports
#    - nbic_vessel_arrivals.csv     : NBIC US ship arrivals (voyage-level)
#        Source: Same as nbic_tank_level_ballast.csv (NBIC/Smithsonian)
#    - un_locode_ports.csv          : UN/LOCODE port codes
#        Source: https://unece.org/trade/cefact/unlocode-code-list-country-and-territory
#    - marine_eez_world.gpkg        : Marine EEZ boundaries
#        Source: Flanders Marine Institute (VLIZ). https://www.marineregions.org/
#    OBIS data downloaded via GeoParquet (not from Raw/):
#        Source: https://obis.org/ via s3://obis-open-data/occurrence
#
#  OUTPUTS (in Data/Processed/):
#    - IS_region_total.csv                  : WRiMS occurrences by location
#    - IS_occurence_port.csv                : WRiMS occurrences by port
#    - IS_occurence_port_griis.csv          : GRIIS occurrences by port
#    - D1_US_BDD.csv / D1_noUS_BDD.csv     : D1 estimation (WRiMS)
#    - D2_US_BDD.csv / D2_noUS_BDD.csv     : D2 estimation (WRiMS)
#    - D1_US_BDD_griis.csv / D1_noUS_BDD_griis.csv : D1 estimation (GRIIS)
#    - D2_US_BDD_griis.csv / D2_noUS_BDD_griis.csv : D2 estimation (GRIIS)
#    - lloyds_share_treatment_noUS.csv      : D2 share for non-US ports
#    - NBIC_BW_volume_US.csv               : D2 BW volume share for US ports
# ============================================================

rm(list = ls())
gc()


# ============================================================
# PACKAGES
# ============================================================

library(tidyverse)
library(dplyr)
library(data.table)
library(here)
library(countrycode)
library(arrow)
library(readr)
library(sf)
library(stringr)
library(tidyr)
library(ggplot2)
library(geosphere)


# ============================================================
# YEAR RANGES
# ============================================================
# Intermediate files (occurrences, treatment shares)
YEAR_MIN <- 2007
YEAR_MAX <- 2019
# D1 estimation datasets (Ballast Water Exchange)
D1_YEAR_MIN <- 2007
D1_YEAR_MAX <- 2015
# D2 estimation datasets (Ballast Water Treatment Systems)
D2_YEAR_MIN <- 2015
D2_YEAR_MAX <- 2019


# ############################################################
#  PART 1 — Download OBIS via GeoParquet
# ############################################################

# --- 1a. Connect to OBIS GeoParquet on AWS S3 ---

cat("\n========================================\n")
cat("  Downloading OBIS data via GeoParquet\n")
cat("========================================\n")

obis_ds <- arrow::open_dataset(
  arrow::s3_bucket("obis-open-data/occurrence",
                   region = "us-east-1",
                   anonymous = TRUE)
)

# --- 1b. Download WRiMS species (marine + brackish) ---

CHECKPOINT_FILE <- "Data/Processed/obis_raw_checkpoint.rds"

if (file.exists(CHECKPOINT_FILE)) {
  cat("Checkpoint found. Loading from:", CHECKPOINT_FILE, "\n")
  obis_raw <- readRDS(CHECKPOINT_FILE)
  cat("Loaded:", nrow(obis_raw), "rows,", n_distinct(obis_raw$species), "species\n")
} else {
  cat("Filtering: wrims=TRUE, marine=TRUE OR brackish=TRUE\n")
  cat("This may take several minutes...\n")

  # Download marine WRiMS species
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

  # Download brackish WRiMS species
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

  # Combine marine + brackish and deduplicate by occurrenceID
  obis_raw <- dplyr::bind_rows(obis_marine, obis_brackish) %>%
    dplyr::distinct(occurrenceID, .keep_all = TRUE)

  cat("Combined (marine + brackish, deduplicated):", nrow(obis_raw), "\n")
  cat("Species:", n_distinct(obis_raw$species), "\n")

  rm(obis_marine, obis_brackish)
  gc()

  # Save checkpoint so the script can restart without re-downloading
  saveRDS(obis_raw, CHECKPOINT_FILE)
  cat("Checkpoint saved to:", CHECKPOINT_FILE, "\n")
}


# --- 1c. GRIIS pathway (neutralized) ---
# GRIIS pipeline not used in the paper (WRiMS only). Code retained for reference.
if (FALSE) {  # NEUTRALIZED
# Uses same method: 2 scans (marine + brackish) with separate checkpoint.

CHECKPOINT_GRIIS <- "Data/Processed/obis_griis_checkpoint.rds"

# Load GRIIS species list (alien + invasive: marine, brackish, brackish|marine)
griis_species_list <- read.csv("Data/Raw/griis_alien_species_by_country.csv") %>%
  dplyr::filter(habitat %in% c("MARINE", "BRACKISH", "BRACKISH|MARINE")) %>%
  dplyr::filter(!is.na(species), species != "") %>%
  dplyr::distinct(species) %>%
  dplyr::pull(species)

cat("\nGRIIS marine species (alien + invasive):", length(griis_species_list), "\n")

if (file.exists(CHECKPOINT_GRIIS)) {
  cat("GRIIS checkpoint found. Loading from:", CHECKPOINT_GRIIS, "\n")
  obis_griis <- readRDS(CHECKPOINT_GRIIS)
  cat("Loaded:", nrow(obis_griis), "rows,", n_distinct(obis_griis$species), "species\n")
} else {
  cat("\n========================================\n")
  cat("  Downloading OBIS for GRIIS species\n")
  cat("========================================\n")
  cat("Scanning for", length(griis_species_list), "species...\n")
  cat("This may take several minutes...\n")

  # Scan 1: marine
  obis_griis_marine <- obis_ds %>%
    dplyr::select(interpreted) %>%
    dplyr::filter(
      interpreted$species %in% griis_species_list,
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

  cat("GRIIS marine records:", nrow(obis_griis_marine), "\n")

  # Scan 2: brackish
  obis_griis_brackish <- obis_ds %>%
    dplyr::select(interpreted) %>%
    dplyr::filter(
      interpreted$species %in% griis_species_list,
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

  cat("GRIIS brackish records:", nrow(obis_griis_brackish), "\n")

  # Combine and deduplicate
  obis_griis <- dplyr::bind_rows(obis_griis_marine, obis_griis_brackish) %>%
    dplyr::distinct(occurrenceID, .keep_all = TRUE)

  cat("GRIIS combined (deduplicated):", nrow(obis_griis), "\n")
  cat("GRIIS species found in OBIS:", n_distinct(obis_griis$species), "/",
      length(griis_species_list), "\n")

  rm(obis_griis_marine, obis_griis_brackish)
  gc()

  saveRDS(obis_griis, CHECKPOINT_GRIIS)
  cat("GRIIS checkpoint saved to:", CHECKPOINT_GRIIS, "\n")
}

# Summary: WRiMS vs GRIIS (kept separate for now)
cat("\n--- WRiMS vs GRIIS comparison ---\n")
cat("WRiMS:", nrow(obis_raw), "rows,", n_distinct(obis_raw$species), "species\n")
cat("GRIIS:", nrow(obis_griis), "rows,", n_distinct(obis_griis$species), "species\n")
cat("Species overlap:",
    length(intersect(unique(obis_raw$species), unique(obis_griis$species))), "\n")
cat("Species only in WRiMS:",
    length(setdiff(unique(obis_raw$species), unique(obis_griis$species))), "\n")
cat("Species only in GRIIS:",
    length(setdiff(unique(obis_griis$species), unique(obis_raw$species))), "\n")
}  # END NEUTRALIZED (GRIIS download)


# --- 1d. Check for duplicates ---

cat("\n--- DUPLICATE CHECK ---\n")

# 1) True duplicates: same occurrenceID appearing more than once
n_total <- nrow(obis_raw)
n_unique_id <- n_distinct(obis_raw$occurrenceID)
n_true_dupl <- n_total - n_unique_id

cat("Total rows:", n_total, "\n")
cat("Unique occurrenceIDs:", n_unique_id, "\n")
cat("True duplicates (same occurrenceID):", n_true_dupl, "(",
    round(n_true_dupl / n_total * 100, 2), "%)\n")

# 2) Distinct observations with identical values (different occurrenceID)
n_unique_values <- obis_raw %>%
  dplyr::distinct(species, decimalLatitude, decimalLongitude, date_year,
                  bathymetry, sst, sss, shoredistance) %>%
  nrow()
n_same_values <- n_unique_id - n_unique_values

cat("Distinct observations with identical values:", n_same_values, "\n")
cat("Unique value combinations:", n_unique_values, "\n")

# Report on true duplicates if any
if (n_true_dupl > 0) {
  cat("\n--- TRUE DUPLICATE STATISTICS (same occurrenceID) ---\n")

  dupl_ids <- obis_raw %>%
    dplyr::count(occurrenceID, sort = TRUE) %>%
    dplyr::filter(n > 1)

  cat("OccurrenceIDs appearing more than once:", nrow(dupl_ids), "\n")
  cat("Max repetitions for a single ID:", max(dupl_ids$n), "\n")

  # Species breakdown of true duplicates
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

  # Deduplicate: keep one row per occurrenceID
  n_before <- nrow(obis_raw)
  obis_raw <- obis_raw %>%
    dplyr::distinct(occurrenceID, .keep_all = TRUE)
  n_after <- nrow(obis_raw)

  cat("Deduplication: removed", n_before - n_after, "true duplicates\n")
  cat("Rows after deduplication:", n_after, "\n")

  # Verify no true duplicates remain
  n_remaining_dupl <- n_after - n_distinct(obis_raw$occurrenceID)
  if (n_remaining_dupl > 0) {
    stop("ERROR: ", n_remaining_dupl, " true duplicates still remain after deduplication.")
  }
  cat("Verification passed: no true duplicates remain.\n")
}

# Remove occurrenceID and eventDate (no longer needed)
obis_raw <- obis_raw %>%
  dplyr::select(-occurrenceID, -eventDate)
cat("occurrenceID and eventDate columns removed.\n")
cat("---\n")


# --- 1e. Aggregate by (year, lon, lat, species) ---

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


# ############################################################
#  PART 2 — Assign species occurrences to ports
# ############################################################

# --- 2a. Load ports (WPI shapefile) ---

ports <- st_read("Data/Raw/world_port_index.shp") %>%
  dplyr::select(unlocode, geometry) %>%
  dplyr::filter(!is.na(unlocode))

# Fix WPI data quality issues:
# - BSCBT: Canadian port (Cockburn Is., Lake Huron) wrongly coded as BS (Bahamas)
# - GBTOB: Canadian port (Tobermory, Ontario) wrongly coded as GB (Great Britain)
# These are WPI errors — correct country prefix to CA (Canada)
ports <- ports %>%
  dplyr::mutate(unlocode = dplyr::case_when(
    trimws(unlocode) == "BSCBT" ~ "CACBT",
    trimws(unlocode) == "GBTOB" ~ "CATOB",
    TRUE ~ unlocode
  ))

# Deduplicate: keep one entry per UNLOCODE (some ports have multiple
# facilities with slightly different coordinates, e.g., Dunkerque Port
# Ouest / Port Est). Keeping the first avoids duplicate assignments
# in the Voronoi step.
ports <- ports %>%
  dplyr::group_by(unlocode) %>%
  dplyr::slice(1) %>%
  dplyr::ungroup()

# Ensure the sf object is in WGS84 (EPSG:4326)
ports <- st_transform(ports, crs = 4326)

# Extract coordinates (latitude and longitude)
ports <- ports %>%
  mutate(longitude = st_coordinates(.)[, 1],  # X = longitude
         latitude  = st_coordinates(.)[, 2])  # Y = latitude

# ==============================================================
# METHOD A (neutralized): Fixed buffer with st_intersects
# Problem: overlapping buffers cause the same observation to be
# assigned to multiple ports simultaneously.
# ==============================================================

if (FALSE) {

  # --- 2b. Compute port buffers once ---
  buffer_ports <- st_buffer(ports, dist = 30000) %>%
    filter(!is.na(unlocode))

  # --- 2c. Year-by-year port assignment loop ---
  year <- (YEAR_MIN:YEAR_MAX)
  cat("Starting port assignment loop for years", min(year), "to", max(year), "...\n")

  for (i in year) {
    cat("  Processing year", i, "...\n")

    IS <- IS_region_total %>%
      dplyr::filter(date_year == i) %>%
      dplyr::select(species, occurence, decimalLatitude, decimalLongitude,
                    date_year, ECO_code, pathway,
                    mean_bathymetry, mean_sst, mean_sss, mean_shore_distance) %>%
      dplyr::distinct(species, decimalLatitude, decimalLongitude, date_year,
                      occurence, ECO_code, pathway,
                      mean_bathymetry, mean_sst, mean_sss, mean_shore_distance) %>%
      dplyr::filter(!is.na(decimalLongitude)) %>%
      dplyr::filter(!is.na(decimalLatitude)) %>%
      unique()

    IS_sf <- st_as_sf(IS, coords = c("decimalLongitude", "decimalLatitude"), crs = 4326)
    IS_dans_buffer <- st_join(IS_sf, buffer_ports, join = st_intersects)

    IS_dans_buffer_df <- st_drop_geometry(IS_dans_buffer) %>%
      filter(!is.na(species)) %>%
      filter(!is.na(unlocode)) %>%
      filter(!is.na(date_year)) %>%
      dplyr::group_by(unlocode, species, date_year, latitude, longitude,
                      pathway) %>%
      dplyr::summarise(
        occurence           = sum(occurence),
        mean_bathymetry     = mean(mean_bathymetry, na.rm = TRUE),
        mean_sst            = mean(mean_sst, na.rm = TRUE),
        mean_sss            = mean(mean_sss, na.rm = TRUE),
        mean_shore_distance = mean(mean_shore_distance, na.rm = TRUE),
        .groups = "drop"
      )

    assign(paste0("IS_port_", i), IS_dans_buffer_df)
  }

  IS_port_total <- do.call(rbind, mget(ls()[grepl("IS_port_", ls())]))

} # End of neutralized Method A


# ==============================================================
# METHOD B (active): Constrained Voronoi — nearest port within MAX_DIST_KM
#
# Principle: Voronoi tessellation partitions space so that each
# point belongs to the region of its nearest seed (port).
# Adding a distance threshold means: assign each occurrence to its
# nearest port, but discard it if the distance exceeds MAX_DIST_KM.
#
# This guarantees:
#   - Each occurrence is assigned to exactly ONE port (no double-counting)
#   - No ambiguity when port buffers would overlap
#   - A maximum distance threshold is still enforced
#
# Implementation uses sf::st_nearest_feature() for efficient
# nearest-neighbor search (no full distance matrix needed).
# ==============================================================

# --- 2b. Prepare ports for nearest-neighbor search ---

MAX_DIST_KM <- 30

ports_valid <- ports %>%
  dplyr::filter(!is.na(unlocode))

cat("Constrained Voronoi assignment (nearest port, max", MAX_DIST_KM, "km)\n")
cat("Number of ports:", nrow(ports_valid), "\n")

# --- 2c. Year-by-year nearest-port assignment loop ---

year <- (YEAR_MIN:YEAR_MAX)

cat("Starting port assignment loop for years", min(year), "to", max(year), "...\n")

for (i in year) {

  cat("  Processing year", i, "...\n")

  # Filter species data for one year
  IS <- IS_region_total %>%
    dplyr::filter(date_year == i) %>%
    dplyr::select(species, occurence, decimalLatitude, decimalLongitude,
                  date_year,
                  mean_bathymetry, mean_sst, mean_sss, mean_shore_distance) %>%
    dplyr::distinct(species, decimalLatitude, decimalLongitude, date_year,
                    occurence,
                    mean_bathymetry, mean_sst, mean_sss, mean_shore_distance) %>%
    dplyr::filter(!is.na(decimalLongitude)) %>%
    dplyr::filter(!is.na(decimalLatitude))

  if (nrow(IS) == 0) next

  # Convert to spatial sf object
  IS_sf <- st_as_sf(IS, coords = c("decimalLongitude", "decimalLatitude"),
                    crs = 4326, remove = FALSE)

  # Find the index of the nearest port for each occurrence
  nearest_idx <- st_nearest_feature(IS_sf, ports_valid)

  # Compute distance to nearest port (in meters)
  nearest_dist <- st_distance(IS_sf, ports_valid[nearest_idx, ], by_element = TRUE)
  nearest_dist_km <- as.numeric(nearest_dist) / 1000

  # Assign port info
  IS_sf$unlocode      <- ports_valid$unlocode[nearest_idx]
  IS_sf$longitude     <- ports_valid$longitude[nearest_idx]
  IS_sf$latitude      <- ports_valid$latitude[nearest_idx]
  IS_sf$dist_to_port  <- nearest_dist_km

  # Keep only occurrences within MAX_DIST_KM of their nearest port
  IS_nearest <- st_drop_geometry(IS_sf) %>%
    dplyr::filter(dist_to_port <= MAX_DIST_KM) %>%
    dplyr::filter(!is.na(species)) %>%
    dplyr::filter(!is.na(unlocode)) %>%
    dplyr::filter(!is.na(date_year))

  # Aggregate by (species, port, year)
  IS_port_df <- IS_nearest %>%
    dplyr::group_by(unlocode, species, date_year, latitude, longitude) %>%
    dplyr::summarise(
      occurence           = sum(occurence),
      mean_bathymetry     = mean(mean_bathymetry, na.rm = TRUE),
      mean_sst            = mean(mean_sst, na.rm = TRUE),
      mean_sss            = mean(mean_sss, na.rm = TRUE),
      mean_shore_distance = mean(mean_shore_distance, na.rm = TRUE),
      .groups = "drop"
    )

  assign(paste0("IS_port_", i), IS_port_df)
}

# --- 2d. Combine all years and clean ---

IS_port_total <- do.call(rbind, mget(ls()[grepl("IS_port_", ls())]))

IS_port_all <- IS_port_total %>%
  dplyr::rename(latitude_port = latitude, longitude_port = longitude) %>%
  mutate(unlocode = str_remove_all(unlocode, " ")) %>%
  mutate(iso2 = substring(unlocode, 1, 2)) %>%
  mutate(iso3 = countrycode(iso2, origin = "iso2c", destination = "iso3c")) %>%
  dplyr::filter(iso2 != "JB") %>%
  dplyr::rename(year = date_year) %>%
  dplyr::select(iso3, iso2, unlocode, year,
                species, occurence,
                mean_bathymetry, mean_sst, mean_sss,
                latitude_port, longitude_port)

# Summary: countries and ports in IS_port_all
cat("\n--- IS_port_all summary ---\n")
cat("Countries:", n_distinct(IS_port_all$iso3), "\n")
cat(paste(sort(unique(IS_port_all$iso3)), collapse = ", "), "\n")
cat("Ports:", n_distinct(IS_port_all$unlocode), "\n")
cat(paste(sort(unique(IS_port_all$unlocode)), collapse = ", "), "\n")
cat("---\n\n")


# --- 2e. Fill missing SST from NOAA OISST (annual mean by port) ---
#
# Some OBIS observations lack SST (inland/estuarine locations outside the
# Bio-ORACLE grid). We fill NAs at the port-year level using NOAA's
# Optimum Interpolation SST v2.1 (0.25° resolution, daily → annual mean).
# Queried via the rerddap package from ERDDAP servers.

SST_CACHE <- "Data/Processed/noaa_sst_cache.csv"

if (!requireNamespace("rerddap", quietly = TRUE)) {
  cat("Installing rerddap package...\n")
  install.packages("rerddap", repos = "https://cloud.r-project.org")
}
library(rerddap)

# Identify port-years with missing SST
port_year_sst <- IS_port_all %>%
  dplyr::group_by(unlocode, year, latitude_port, longitude_port) %>%
  dplyr::summarise(mean_sst = mean(mean_sst, na.rm = TRUE), .groups = "drop")

na_port_years <- port_year_sst %>%
  dplyr::filter(is.nan(mean_sst) | is.na(mean_sst))

cat("SST fill: ", nrow(na_port_years), " port-years with missing SST (",
    n_distinct(na_port_years$unlocode), " ports)\n")

if (nrow(na_port_years) > 0) {

  # Load cache if exists
  sst_cache <- data.frame(unlocode = character(), year = integer(),
                          latitude_port = numeric(), longitude_port = numeric(),
                          noaa_sst = numeric(), stringsAsFactors = FALSE)
  if (file.exists(SST_CACHE)) {
    sst_cache <- read.csv(SST_CACHE, stringsAsFactors = FALSE)
    cat("  Loaded SST cache:", nrow(sst_cache), "entries\n")
  }

  # --- Batch ERDDAP approach ---
  # Instead of 1 query per port-year, download SST for spatial tiles
  # (30° × 30°) covering all years at once, then extract at port coords.
  # ~20 tile requests instead of 1,031 individual queries.

  # Unique port locations needing SST
  na_ports <- na_port_years %>%
    dplyr::distinct(unlocode, latitude_port, longitude_port)

  # Filter out already-cached port-years
  if (nrow(sst_cache) > 0) {
    cached_keys <- paste(sst_cache$unlocode, sst_cache$year, sep = "_")
    na_port_years_todo <- na_port_years %>%
      dplyr::mutate(.key = paste(unlocode, year, sep = "_")) %>%
      dplyr::filter(!.key %in% cached_keys) %>%
      dplyr::select(-.key)
    na_ports <- na_port_years_todo %>%
      dplyr::distinct(unlocode, latitude_port, longitude_port)
  } else {
    na_port_years_todo <- na_port_years
  }

  cat("  Port-years to query (after cache):", nrow(na_port_years_todo), "\n")

  if (nrow(na_port_years_todo) > 0) {

    # Connect to ERDDAP
    erddap_urls <- c(
      "https://upwell.pfeg.noaa.gov/erddap/",
      "https://coastwatch.pfeg.noaa.gov/erddap/"
    )
    noaa_info <- NULL
    for (url in erddap_urls) {
      tryCatch({
        noaa_info <- rerddap::info("ncdcOisst21Agg_LonPM180", url = url)
        cat("  Connected to ERDDAP:", url, "\n")
        break
      }, error = function(e) {
        cat("  ERDDAP server failed:", url, "-", conditionMessage(e), "\n")
      })
    }

    if (!is.null(noaa_info)) {

      # Query one port at a time but request only annual mean (1 value per year)
      # using ERDDAP's stride parameter to get monthly data, then average.
      # Much smaller requests than daily tiles.
      new_results <- list()
      erddap_base <- attr(noaa_info, "base_url")
      if (is.null(erddap_base)) erddap_base <- "https://upwell.pfeg.noaa.gov/erddap"

      cat("  Querying", nrow(na_ports), "ports via ERDDAP CSV...\n")

      for (p in seq_len(nrow(na_ports))) {
        port_row <- na_ports[p, ]
        lat <- round(port_row$latitude_port * 4) / 4  # snap to 0.25° grid
        lon <- round(port_row$longitude_port * 4) / 4

        # Direct CSV URL: one grid cell, all years, monthly stride (every 30 days)
        csv_url <- paste0(
          erddap_base,
          "/griddap/ncdcOisst21Agg_LonPM180.csv",
          "?sst[(",  YEAR_MIN, "-01-01):30:(", YEAR_MAX, "-12-31)]",
          "[(0.0)]",
          "[(", lat, "):(", lat, ")]",
          "[(", lon, "):(", lon, ")]"
        )

        tryCatch({
          tmp <- read.csv(csv_url, skip = 1, stringsAsFactors = FALSE)
          if (nrow(tmp) > 0) {
            names(tmp) <- c("time", "altitude", "latitude", "longitude", "sst")
            tmp$sst <- as.numeric(tmp$sst)
            tmp$yr  <- as.integer(substring(tmp$time, 1, 4))

            annual <- tmp %>%
              dplyr::group_by(yr) %>%
              dplyr::summarise(noaa_sst = mean(sst, na.rm = TRUE), .groups = "drop")

            for (a in seq_len(nrow(annual))) {
              if (!is.nan(annual$noaa_sst[a])) {
                new_results[[length(new_results) + 1]] <- data.frame(
                  unlocode = port_row$unlocode,
                  year = annual$yr[a],
                  latitude_port = port_row$latitude_port,
                  longitude_port = port_row$longitude_port,
                  noaa_sst = annual$noaa_sst[a],
                  stringsAsFactors = FALSE
                )
              }
            }
          }
        }, error = function(e) {
          # Silently skip failed ports (likely inland/no ocean SST)
        })

        if (p %% 25 == 0) cat("  ", p, "/", nrow(na_ports), "ports queried\n")
        Sys.sleep(0.5)
      }

      # Update cache
      if (length(new_results) > 0) {
        new_df <- do.call(rbind, new_results)
        # Remove NaN
        new_df <- new_df[!is.nan(new_df$noaa_sst), ]
        sst_cache <- rbind(sst_cache, new_df)
        sst_cache <- sst_cache %>% dplyr::distinct(unlocode, year, .keep_all = TRUE)
        write.csv(sst_cache, SST_CACHE, row.names = FALSE)
        cat("  SST cache updated:", nrow(sst_cache), "total entries\n")
      }

    } else {
      cat("  WARNING: All ERDDAP servers failed. Using cache only.\n")
    }
  } else {
    cat("  All port-years found in cache.\n")
  }

  # Build fill lookup: port-year → noaa_sst
  sst_fill <- sst_cache %>%
    dplyr::filter(!is.na(noaa_sst)) %>%
    dplyr::select(unlocode, year, noaa_sst)

  # Fill NAs in IS_port_all
  n_before <- sum(is.na(IS_port_all$mean_sst) | is.nan(IS_port_all$mean_sst))
  IS_port_all <- IS_port_all %>%
    dplyr::left_join(sst_fill, by = c("unlocode", "year")) %>%
    dplyr::mutate(
      mean_sst = ifelse(is.na(mean_sst) | is.nan(mean_sst), noaa_sst, mean_sst)
    ) %>%
    dplyr::select(-noaa_sst)
  n_after <- sum(is.na(IS_port_all$mean_sst) | is.nan(IS_port_all$mean_sst))

  cat("  SST fill: ", n_before, " NAs before -> ", n_after, " NAs after\n")
  cat("  Filled: ", n_before - n_after, " values from NOAA OISST\n")

} else {
  cat("  No missing SST to fill.\n")
}


write.csv(IS_port_all, file = "Data/Processed/IS_occurence_port.csv")


# ############################################################
#  PART 2-bis — GRIIS port assignment (neutralized)
# ############################################################
# GRIIS pipeline not used in the paper. Code retained for reference.
if (FALSE) {  # NEUTRALIZED

cat("\n========================================\n")
cat("  Processing GRIIS OBIS data\n")
cat("========================================\n")

# Load GRIIS (species, country) pairs for filtering
griis_pairs <- read.csv("Data/Raw/griis_alien_species_by_country.csv") %>%
  dplyr::filter(habitat %in% c("MARINE", "BRACKISH", "BRACKISH|MARINE")) %>%
  dplyr::filter(!is.na(species), species != "") %>%
  dplyr::distinct(species, iso3 = countryCode_alpha3)

cat("GRIIS (species, country) pairs:", nrow(griis_pairs), "\n")

# Include territory mapping (same as Part 5)
territory_mapping <- data.frame(
  iso3_territory = c(
    "MTQ", "GLP", "REU", "NCL", "PYF", "GUF", "SPM", "WLF", "BLM", "MAF",
    "ASM", "GUM", "MNP", "PRI", "VIR",
    "BMU", "CYM", "FLK", "GGY", "IMN", "JEY", "SGS", "SHN", "TCA", "VGB", "IOT",
    "ABW", "BES", "CUW", "SXM",
    "FRO", "GRL",
    "CXR",
    "COK", "NIU",
    "HKG", "TWN"
  ),
  iso3_parent = c(
    rep("FRA", 10), rep("USA", 5), rep("GBR", 11), rep("NLD", 4),
    rep("DNK", 2), "AUS", rep("NZL", 2), rep("CHN", 2)
  ),
  stringsAsFactors = FALSE
)

griis_territories <- griis_pairs %>%
  dplyr::inner_join(territory_mapping, by = c("iso3" = "iso3_parent")) %>%
  dplyr::select(species, iso3 = iso3_territory)

griis_pairs_expanded <- dplyr::bind_rows(griis_pairs, griis_territories) %>%
  dplyr::distinct(species, iso3)

cat("GRIIS pairs after territory expansion:", nrow(griis_pairs_expanded), "\n")

# --- 2-bis-a. Aggregate GRIIS OBIS data ---

# Remove occurrenceID from obis_griis
obis_griis_clean <- obis_griis %>%
  dplyr::select(-occurrenceID)

IS_griis_total <- obis_griis_clean %>%
  dplyr::mutate(nb = 1) %>%
  dplyr::group_by(date_year, decimalLongitude, decimalLatitude, species) %>%
  dplyr::summarise(
    occurence           = sum(nb),
    mean_bathymetry     = mean(bathymetry, na.rm = TRUE),
    mean_sst            = mean(sst, na.rm = TRUE),
    mean_sss            = mean(sss, na.rm = TRUE),
    mean_shore_distance = mean(shoredistance, na.rm = TRUE),
    .groups = "drop"
  )

cat("IS_griis_total:", nrow(IS_griis_total), "rows,",
    n_distinct(IS_griis_total$species), "species\n")

# --- 2-bis-b. Voronoi port assignment (same as Part 2) ---

year_griis <- YEAR_MIN:YEAR_MAX

cat("Voronoi port assignment for GRIIS (years",
    min(year_griis), "to", max(year_griis), ")...\n")

# Clean up any IS_port_ objects from Part 2
rm(list = ls()[grepl("IS_port_\\d", ls())])

for (i in year_griis) {

  IS <- IS_griis_total %>%
    dplyr::filter(date_year == i) %>%
    dplyr::select(species, occurence, decimalLatitude, decimalLongitude,
                  date_year,
                  mean_bathymetry, mean_sst, mean_sss, mean_shore_distance) %>%
    dplyr::distinct() %>%
    dplyr::filter(!is.na(decimalLongitude), !is.na(decimalLatitude))

  if (nrow(IS) == 0) next

  IS_sf <- st_as_sf(IS, coords = c("decimalLongitude", "decimalLatitude"),
                    crs = 4326, remove = FALSE)

  nearest_idx <- st_nearest_feature(IS_sf, ports_valid)
  nearest_dist <- st_distance(IS_sf, ports_valid[nearest_idx, ], by_element = TRUE)
  nearest_dist_km <- as.numeric(nearest_dist) / 1000

  IS_sf$unlocode  <- ports_valid$unlocode[nearest_idx]
  IS_sf$longitude <- ports_valid$longitude[nearest_idx]
  IS_sf$latitude  <- ports_valid$latitude[nearest_idx]
  IS_sf$dist_to_port <- nearest_dist_km

  IS_nearest <- st_drop_geometry(IS_sf) %>%
    dplyr::filter(dist_to_port <= MAX_DIST_KM) %>%
    dplyr::filter(!is.na(species), !is.na(unlocode), !is.na(date_year))

  IS_port_df <- IS_nearest %>%
    dplyr::group_by(unlocode, species, date_year, latitude, longitude) %>%
    dplyr::summarise(
      occurence           = sum(occurence),
      mean_bathymetry     = mean(mean_bathymetry, na.rm = TRUE),
      mean_sst            = mean(mean_sst, na.rm = TRUE),
      mean_sss            = mean(mean_sss, na.rm = TRUE),
      mean_shore_distance = mean(mean_shore_distance, na.rm = TRUE),
      .groups = "drop"
    )

  assign(paste0("IS_port_", i), IS_port_df)
}

IS_griis_port_total <- do.call(rbind, mget(ls()[grepl("IS_port_\\d", ls())]))

IS_griis_port <- IS_griis_port_total %>%
  dplyr::rename(latitude_port = latitude, longitude_port = longitude) %>%
  mutate(unlocode = str_remove_all(unlocode, " ")) %>%
  mutate(iso2 = substring(unlocode, 1, 2)) %>%
  mutate(iso3 = countrycode(iso2, origin = "iso2c", destination = "iso3c")) %>%
  dplyr::filter(iso2 != "JB") %>%
  dplyr::rename(year = date_year) %>%
  dplyr::select(iso3, iso2, unlocode, year,
                species, occurence,
                mean_bathymetry, mean_sst, mean_sss,
                latitude_port, longitude_port)

cat("IS_griis_port (before country filter):", nrow(IS_griis_port), "rows,",
    n_distinct(IS_griis_port$species), "species,",
    n_distinct(IS_griis_port$iso3), "countries,",
    n_distinct(IS_griis_port$unlocode), "ports\n")

# --- 2-bis-c. Filter by GRIIS (species, country) pairs ---

IS_griis_port_filtered <- IS_griis_port %>%
  dplyr::inner_join(griis_pairs_expanded, by = c("species", "iso3"))

cat("IS_griis_port (after country filter):", nrow(IS_griis_port_filtered), "rows,",
    n_distinct(IS_griis_port_filtered$species), "species,",
    n_distinct(IS_griis_port_filtered$iso3), "countries,",
    n_distinct(IS_griis_port_filtered$unlocode), "ports\n")

write.csv(IS_griis_port_filtered,
          file = "Data/Processed/IS_occurence_port_griis.csv")

cat("GRIIS port data saved.\n")
}  # END NEUTRALIZED (GRIIS port assignment)

# Clean up
rm(list = ls()[grepl("IS_port_\\d", ls())])


# ############################################################
#  PART 3 — Build BWE dataset [D1 compliance reference]
# ############################################################
# BWE = Ballast Water Exchange volume by port × year
#
# 3.1 BWE for USA: sum(Disch_Vol_MT + BWE_MT) / 1M by arrival port × year
# 3.2 BWE for neighbours: Voronoi nearest port (MAX_DIST_KM) using BWE_Lat/BWE_Lon
#     Exchange and discharge volumes aggregated separately
#     Filtered to D1 neighbour countries only

cat("\n--- Part 3: Building BWE dataset [D1] ---\n")

# Port correspondence table
UN_LOCODE <- read_csv("Data/Raw/un_locode_ports.csv") %>%
  dplyr::rename(Arrival_State = Subdivision, port_code = Location,
                Arrival_Port = Name, Arrival_Country = Country) %>%
  dplyr::select(-Change, -NameWoDiacritics, -Date, -IATA, -Coordinates, -Remarks) %>%
  mutate(Arrival_Port = str_replace(Arrival_Port, " \\s*\\([^\\)]+\\)", "")) %>%
  mutate(Arrival_Port = gsub("(.*),.*", "\\1", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Aransas Pass", "Aransas", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Hampton Roads Pt", "Hampton Roads", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Grays Harbor City", "Grays Harbor", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Gloucester City" & Arrival_State == "NJ", "Gloucester", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Port Of South Louisiana", "Port of South Louisiana", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Loop Terminal", "Loop", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Port Bienville", "Bienville", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Marina del Rey", "Marina Del Rey", Arrival_Port))

# Load tank-level data
tank_data <- read.csv("Data/Raw/nbic_tank_level_ballast.csv", stringsAsFactors = FALSE)
cat("Tank data loaded:", nrow(tank_data), "records\n")

# Extract year from Arrival_Date
tank_data <- tank_data %>%
  dplyr::mutate(year = as.numeric(substring(Arrival_Date, 1, 4)))


# --- 3.1 BWE for USA ---
# Filter by Disch_CountryCode == US, aggregate BWE = sum(Disch_Vol_MT + BWE_MT) / 1M

cat("Building BWE for US ports...\n")

tank_us <- tank_data %>%
  dplyr::filter(Disch_CountryCode == "US") %>%
  dplyr::mutate(
    Arrival_Port_clean = Arrival_Port,
    Arrival_Port_clean = ifelse(Arrival_Port_clean == "Alabama", "Alabama Pt.", Arrival_Port_clean),
    Arrival_Port_clean = str_replace(Arrival_Port_clean, " \\s*\\([^\\)]+\\)", "")
  ) %>%
  dplyr::left_join(UN_LOCODE,
                   by = c("Arrival_Port_clean" = "Arrival_Port",
                          "Arrival_State" = "Arrival_State",
                          "Arrival_Country" = "Arrival_Country")) %>%
  dplyr::filter(!is.na(port_code)) %>%
  tidyr::unite(unlocode, Arrival_Country, port_code, sep = "", remove = FALSE)

BWE_US <- tank_us %>%
  dplyr::filter(!is.na(year)) %>%
  dplyr::filter(year >= YEAR_MIN, year <= YEAR_MAX) %>%
  dplyr::mutate(
    iso2 = substring(unlocode, 1, 2),
    iso3 = countrycode(iso2, origin = "iso2c", destination = "iso3c")
  ) %>%
  dplyr::filter(!is.na(iso3)) %>%
  dplyr::group_by(iso3, iso2, unlocode, year) %>%
  dplyr::summarise(
    BWE = sum(Disch_Vol_MT + BWE_MT, na.rm = TRUE) / 1000000,
    n_events = n(),
    .groups = "drop"
  )

cat("  BWE_US:", nrow(BWE_US), "rows,",
    n_distinct(BWE_US$unlocode), "ports\n")


# --- 3.2 BWE for neighbouring countries ---
# Filter voyages bound for US, use BWE_Lat/BWE_Lon for Voronoi nearest port (MAX_DIST_KM)
# Aggregate exchange and discharge volumes separately

cat("Building BWE for neighbouring countries...\n")

# D1 neighbour countries (from 6_subsample_neighbors.tex)
d1_neighbours_names <- c(
  "Antigua and Barbuda", "Aruba", "Bahamas", "Barbados", "Belize",
  "British Virgin Islands", "Cayman Islands", "Colombia", "Costa Rica",
  "Cuba", "Dominica", "Dominican Republic", "Grenada", "Haiti",
  "Honduras", "Jamaica", "Mexico", "Montserrat", "Nicaragua",
  "Panama", "Puerto Rico", "Saint Lucia", "Sint Maarten",
  "Saint Kitts and Nevis", "Trinidad and Tobago",
  "Turks and Caicos Islands", "United States Virgin Islands", "Venezuela"
)

# Convert to ISO3 using countrycode + hardcoded fixes
d1_neighbours_iso3 <- countrycode(d1_neighbours_names,
                                   origin = "country.name",
                                   destination = "iso3c",
                                   warn = FALSE)

# Hardcoded fixes for unmatched
d1_neighbours_iso3[d1_neighbours_names == "British Virgin Islands"] <- "VGB"
d1_neighbours_iso3[d1_neighbours_names == "Sint Maarten"] <- "SXM"
d1_neighbours_iso3[d1_neighbours_names == "United States Virgin Islands"] <- "VIR"
d1_neighbours_iso3[d1_neighbours_names == "Turks and Caicos Islands"] <- "TCA"

cat("  D1 neighbour countries:", length(d1_neighbours_iso3), "\n")
cat("  ", paste(d1_neighbours_iso3, collapse = ", "), "\n")

# Filter: US-bound voyages with valid BWE coordinates
tank_neighbours <- tank_data %>%
  dplyr::filter(Arrival_Country == "US") %>%
  dplyr::filter(!is.na(BWE_Lat), !is.na(BWE_Lon),
                abs(BWE_Lat) <= 90, abs(BWE_Lon) <= 180) %>%
  dplyr::filter(!is.na(year)) %>%
  dplyr::filter(year >= YEAR_MIN, year <= YEAR_MAX)

cat("  Tank records with BWE coordinates:", nrow(tank_neighbours), "\n")

# Voronoi: assign each BWE location to nearest port within MAX_DIST_KM
bwe_sf <- st_as_sf(tank_neighbours,
                    coords = c("BWE_Lon", "BWE_Lat"),
                    crs = 4326, remove = FALSE)

nearest_idx <- st_nearest_feature(bwe_sf, ports_valid)
nearest_dist <- st_distance(bwe_sf, ports_valid[nearest_idx, ], by_element = TRUE)
nearest_dist_km <- as.numeric(nearest_dist) / 1000

tank_neighbours$nearest_unlocode <- gsub(" ", "", ports_valid$unlocode[nearest_idx])
tank_neighbours$dist_to_port <- nearest_dist_km

# Keep only within BWE_MAX_DIST_KM and non-US ports.
# BWE events are mid-ocean (median ~380 km from shore), so the 30 km
# species-to-port threshold (MAX_DIST_KM) is too restrictive here.
# A 300 km radius captures ~35% of Caribbean BWE events while preserving
# port-level variation in the Voronoi assignment.
BWE_MAX_DIST_KM <- 300

bwe_near_port <- tank_neighbours %>%
  dplyr::filter(dist_to_port <= BWE_MAX_DIST_KM) %>%
  dplyr::filter(!grepl("^US", nearest_unlocode))

cat("  BWE events within", BWE_MAX_DIST_KM, "km of a foreign port:", nrow(bwe_near_port), "\n")

# Aggregate by neighbouring port × year (exchange and discharge separately)
BWE_noUS <- bwe_near_port %>%
  dplyr::mutate(
    iso2 = substring(nearest_unlocode, 1, 2),
    iso3 = countrycode(iso2, origin = "iso2c", destination = "iso3c")
  ) %>%
  dplyr::filter(!is.na(iso3)) %>%
  # Filter to D1 neighbour countries only
  dplyr::filter(iso3 %in% d1_neighbours_iso3) %>%
  dplyr::group_by(iso3, iso2, unlocode = nearest_unlocode, year) %>%
  dplyr::summarise(
    BWE_exchange = sum(BWE_MT, na.rm = TRUE) / 1000000,
    BWE_discharge = sum(Disch_Vol_MT, na.rm = TRUE) / 1000000,
    n_events = n(),
    .groups = "drop"
  )

cat("  BWE_noUS:", nrow(BWE_noUS), "rows,",
    n_distinct(BWE_noUS$unlocode), "ports,",
    n_distinct(BWE_noUS$iso3), "countries\n")

rm(bwe_sf, tank_neighbours, bwe_near_port, tank_us)
gc()


# ############################################################
#  PART 4 — Computing Share of BWTS vessels [D2 compliance reference]
# ############################################################

cat("\n--- Part 4: Computing D2 treatment variables ---\n")

# --- 4.1 Lloyd's shipping data ---

lloyds <- read_csv("Data/Raw/lloyds_vessel_movements.csv")

# --- 4.2 Share of treatment system by ports (non-US) ---

# All vessels (aggregated across all ship sizes)

ships <- read_csv("Data/Raw/ship_bwts_installations.csv",
                  col_types = cols(.default = col_character())) %>%
  dplyr::select(-...1) %>%
  dplyr::mutate(IMO_Number = as.numeric(substr(IMO_Number, 1, 7))) %>%
  dplyr::mutate(treatment_implementation = as.numeric(substr(treatment_implementation, 1, 1))) %>%
  dplyr::mutate(first_treatment = as.numeric(first_treatment)) %>%
  dplyr::mutate(year_implementation = as.numeric(substr(date_treatment_systems, 1, 4))) %>%
  dplyr::select(treatment_implementation, IMO_Number, year_implementation) %>%
  distinct(treatment_implementation, IMO_Number, year_implementation)

total_ships <- lloyds %>%
  filter(!country_i == "") %>%
  filter(!country_j == "") %>%
  dplyr::mutate(count = 1) %>%
  dplyr::group_by(year, iso3_j, port_code_j) %>%
  dplyr::summarise(nb_ships_total = sum(count)) %>%
  filter(iso3_j != "-") %>%
  dplyr::ungroup() %>%
  dplyr::filter(port_code_j != "NA")

# Create variable: share of ships with BWTS over total (ship-level proportion)
# Note: this is a vessel count ratio, not a volume ratio
# Fix: compute year of first BWTS installation per vessel, then flag all
# subsequent years as BWTS-equipped (cumulative stock, not installation year only)
year_first_bwts <- ships %>%
  dplyr::filter(treatment_implementation == 1) %>%
  dplyr::group_by(IMO_Number) %>%
  dplyr::summarise(year_first_bwts = min(year_implementation, na.rm = TRUE))

share_treatment <- lloyds %>%
  left_join(year_first_bwts, by = c("imo" = "IMO_Number")) %>%
  dplyr::mutate(nb_ships_BWTS_total = ifelse(!is.na(year_first_bwts) & year >= year_first_bwts, 1, 0)) %>%
  dplyr::select(-year_first_bwts) %>%
  dplyr::group_by(iso3_j, year, port_code_j) %>%
  dplyr::summarise(nb_ships_BWTS_total = sum(nb_ships_BWTS_total)) %>%
  left_join(total_ships, by = c("year", "iso3_j", "port_code_j")) %>%
  filter(iso3_j != "-") %>%
  dplyr::mutate(share_BWTS_ships = nb_ships_BWTS_total / nb_ships_total) %>%
  dplyr::ungroup() %>%
  distinct(year, port_code_j, iso3_j, share_BWTS_ships) %>%
  ungroup() %>%
  dplyr::filter(port_code_j != "NA") %>%
  dplyr::rename(iso3 = iso3_j, unlocode = port_code_j) %>%
  dplyr::mutate(iso2 = countrycode(iso3, origin = "iso3c", destination = "iso2c")) %>%
  dplyr::select(iso3, iso2, unlocode, year, share_BWTS_ships) %>%
  dplyr::ungroup() %>%
  dplyr::mutate(unlocode = str_remove_all(unlocode, " ")) %>%
  dplyr::filter(unlocode != "NA") %>%
  dplyr::filter(year >= YEAR_MIN, year <= YEAR_MAX)

write.csv(share_treatment, "Data/Processed/lloyds_share_treatment_noUS.csv")

# --- 4.3 Share of ballast water volume treated by ports (US) ---
# Uses NBIC self-reported ballast water volumes:
# share_BW_treated = Treatment_MT / (Treatment_MT + Exchange_MT + OtherBWM_MT)
# This is a volume-based ratio (MT), not a vessel count ratio

ship_arrivals <- read.csv("Data/Raw/nbic_vessel_arrivals.csv") %>%
  filter(Arrival_Country == "US") %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Alabama", "Alabama Pt.", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Dutch Harbour", "Dutch Harbor", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Burns Harbour", "Burns Harbor", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Los Angeles-Long Beach" & Arrival_State == "CA", "Los Angeles", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "GIBBSTOWN", "Gibbstown", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Bayou La Batre", "Bayou la Batre", Arrival_Port)) %>%
  mutate(Arrival_Port = ifelse(Arrival_Port == "Aransas Pass" & Arrival_State == "TX", "Aransas", Arrival_Port)) %>%
  dplyr::filter(Transit_Type == "Overseas")

NBIC <- ship_arrivals %>%
  dplyr::mutate(Arrival_Port = str_replace(Arrival_Port, " \\s*\\([^\\)]+\\)", "")) %>%
  dplyr::left_join(UN_LOCODE, by = c("Arrival_Port", "Arrival_State", "Arrival_Country")) %>%
  dplyr::filter(!is.na(port_code)) %>%
  unite(UNLOCODE, Arrival_Country, port_code, sep = "", remove = FALSE) %>%
  dplyr::mutate(year = substring(Arrival_Date, 1, 4)) %>%
  dplyr::mutate(unlocode = UNLOCODE, iso2 = Arrival_Country) %>%
  dplyr::mutate(year = as.numeric(year)) %>%
  dplyr::group_by(iso2, unlocode, year, Arrival_State) %>%
  dplyr::summarise(
    sum_Exchange_MT  = sum(sum_Exchange_MT),
    sum_Treatment_MT = sum(sum_Treatment_MT),
    sum_OtherBWM_MT  = sum(sum_OtherBWM_MT),
    sum_TBOB_MT      = sum(TBOB_MT)
  ) %>%
  dplyr::mutate(iso3 = countrycode(iso2, origin = "iso2c", destination = "iso3c")) %>%
  dplyr::mutate(US_state = Arrival_State) %>%
  dplyr::select(iso3, iso2, US_state, unlocode, year,
                sum_Exchange_MT, sum_Treatment_MT, sum_OtherBWM_MT, sum_TBOB_MT) %>%
  dplyr::ungroup() %>%
  dplyr::mutate(sum_ballast_total = sum_Treatment_MT + sum_Exchange_MT + sum_OtherBWM_MT) %>%
  dplyr::mutate(share_BW_treated = sum_Treatment_MT / sum_ballast_total) %>%
  dplyr::mutate(share_BW_treated = ifelse(share_BW_treated == "NaN", 0, share_BW_treated)) %>%
  dplyr::select(iso3, iso2, US_state, unlocode, year, share_BW_treated) %>%
  dplyr::filter(year >= YEAR_MIN, year <= YEAR_MAX)

write.csv(NBIC, "Data/Processed/NBIC_BW_volume_US.csv")


# ############################################################
#  PART 5 — Merge D1 and D2 with IS_port_all (WRiMS)
# ############################################################

cat("\n--- Part 5: Merge D1 and D2 with WRiMS occurrences ---\n")

# Rename, clean columns, and check for duplicates
clean_bdd <- function(df, name) {
  df_clean <- df %>%
    dplyr::rename(port_lat = latitude_port, port_lon = longitude_port) %>%
    dplyr::select(-iso3)

  # Check for duplicates
  n_before <- nrow(df_clean)
  df_clean <- df_clean %>% dplyr::distinct()
  n_after <- nrow(df_clean)
  n_dupl <- n_before - n_after

  if (n_dupl > 0) {
    cat(name, ": removed", n_dupl, "duplicates (", n_before, "->", n_after, ")\n")
  } else {
    cat(name, ": no duplicates (", n_after, "rows)\n")
  }

  return(df_clean)
}

# D1 standard: US (BWE at US arrival ports)
D1_US_BDD <- IS_port_all %>%
  dplyr::filter(iso3 == "USA") %>%
  dplyr::filter(year >= D1_YEAR_MIN, year <= D1_YEAR_MAX) %>%
  left_join(BWE_US, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(BWE)) %>%
  clean_bdd("D1_US_BDD")

write.csv(D1_US_BDD, "Data/Processed/D1_US_BDD.csv")

# D1 standard: Non-US (BWE at neighbouring ports)
D1_noUS_BDD <- IS_port_all %>%
  dplyr::filter(iso3 != "USA") %>%
  dplyr::filter(year >= D1_YEAR_MIN, year <= D1_YEAR_MAX) %>%
  left_join(BWE_noUS, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(BWE_exchange)) %>%
  clean_bdd("D1_noUS_BDD")

write.csv(D1_noUS_BDD, "Data/Processed/D1_noUS_BDD.csv")

# D2 standard: Non-US (share of vessels with BWTS, from Lloyd's)
# Filter iso3 != "USA" to prevent the D2 Partners sample from containing US
# ports (the file is named "noUS" but the original builder lacked this filter,
# unlike the D1_noUS_BDD builder above). Without this, ~900 US port-years
# silently entered every D2 Partners regression (Tables 5, 14, 15, 16, 17,
# Figure 10) because 3_estim_D2.py's df_partners = df_noUS.copy() does not
# re-filter on iso3.
D2_noUS_BDD <- IS_port_all %>%
  dplyr::filter(iso3 != "USA") %>%
  dplyr::filter(year >= D2_YEAR_MIN, year <= D2_YEAR_MAX) %>%
  left_join(share_treatment, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(share_BWTS_ships)) %>%
  clean_bdd("D2_noUS_BDD")

write.csv(D2_noUS_BDD, "Data/Processed/D2_noUS_BDD.csv")

# D2 standard: US (share of BW volume treated, from NBIC)
D2_US_BDD <- IS_port_all %>%
  dplyr::filter(year >= D2_YEAR_MIN, year <= D2_YEAR_MAX) %>%
  left_join(NBIC, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(share_BW_treated)) %>%
  clean_bdd("D2_US_BDD")

write.csv(D2_US_BDD, "Data/Processed/D2_US_BDD.csv")


# ############################################################
#  PART 5-bis — GRIIS estimation datasets (neutralized)
# ############################################################
# GRIIS pipeline not used in the paper. Code retained for reference.
if (FALSE) {  # NEUTRALIZED

cat("\n--- Part 5-bis: Merge D1 and D2 with GRIIS occurrences ---\n")

# D1 standard: US (GRIIS)
D1_US_BDD_griis <- IS_griis_port_filtered %>%
  dplyr::filter(iso3 == "USA") %>%
  dplyr::filter(year >= D1_YEAR_MIN, year <= D1_YEAR_MAX) %>%
  left_join(BWE_US, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(BWE)) %>%
  clean_bdd("D1_US_BDD_griis")

write.csv(D1_US_BDD_griis, "Data/Processed/D1_US_BDD_griis.csv")

# D1 standard: Non-US (GRIIS)
D1_noUS_BDD_griis <- IS_griis_port_filtered %>%
  dplyr::filter(iso3 != "USA") %>%
  dplyr::filter(year >= D1_YEAR_MIN, year <= D1_YEAR_MAX) %>%
  left_join(BWE_noUS, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(BWE_exchange)) %>%
  clean_bdd("D1_noUS_BDD_griis")

write.csv(D1_noUS_BDD_griis, "Data/Processed/D1_noUS_BDD_griis.csv")

# D2 standard: Non-US (GRIIS)
D2_noUS_BDD_griis <- IS_griis_port_filtered %>%
  dplyr::filter(year >= D2_YEAR_MIN, year <= D2_YEAR_MAX) %>%
  left_join(share_treatment, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(share_BWTS_ships)) %>%
  clean_bdd("D2_noUS_BDD_griis")

write.csv(D2_noUS_BDD_griis, "Data/Processed/D2_noUS_BDD_griis.csv")

# D2 standard: US (GRIIS)
D2_US_BDD_griis <- IS_griis_port_filtered %>%
  dplyr::filter(year >= D2_YEAR_MIN, year <= D2_YEAR_MAX) %>%
  left_join(NBIC, by = c("iso3", "iso2", "unlocode", "year")) %>%
  dplyr::filter(!is.na(share_BW_treated)) %>%
  clean_bdd("D2_US_BDD_griis")

write.csv(D2_US_BDD_griis, "Data/Processed/D2_US_BDD_griis.csv")

cat("GRIIS estimation datasets complete.\n")
}  # END NEUTRALIZED (GRIIS estimation datasets)


