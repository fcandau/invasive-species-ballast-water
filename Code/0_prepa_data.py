"""
0_prepa_data.py
===============
Prepare all estimation datasets from raw inputs for the Invasive Species
& Ballast Water paper (Candau, Lafferrere, Schlick).

Produces four CSV files in Data/Processed/:
  1. D1_data.csv            -- D1 exchange-based compliance (Section 4-5)
  1b. D1_data_balanced.csv  -- D1 balanced panel with zeros (Appendix robustness)
  2. D2_US_data.csv         -- D2 treatment-based compliance, US ports (Section 6)
  3. D2_noUS_data.csv       -- D2 treatment-based compliance, non-US ports (Section 6)

Usage:
  C:\\Users\\fcanda01\\AppData\\Local\\anaconda3\\envs\\r-env\\python.exe 0_prepa_data.py

Author: Fabien Candau and Claude Code
"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
import time

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(r"c:\Users\fcanda01\Desktop\Recherche\Invasive")
RAW = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT = ROOT / "Output"
PROCESSED.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
GBIF_CACHE = PROCESSED / "gbif_survey_cache.csv"


# ---------------------------------------------------------------------------
# Helper: add first_detect and richness
# ---------------------------------------------------------------------------
def add_first_detect(df, port_col, year_col="year", species_col="species"):
    """Flag rows where species is first detected at a port (min year).

    No persistence filter: every species counts in its first year at a port.
    Shannon H' retains its own persistence filter (standard ecological
    practice for diversity indices), but first_detect and new_arrivals
    now capture all first observations without backward-looking filtering.
    """
    grp = df.groupby([port_col, species_col])[year_col]
    min_yr = grp.transform("min")
    df["first_detect"] = (df[year_col] == min_yr).astype(int)
    return df


def add_new_arrivals(df, port_col, year_col="year", species_col="species"):
    """Count distinct new species per port-year.

    Counts unique species with first_detect==1, avoiding inflation from
    multiple OBIS observation records per (port, year, species).
    Requires first_detect to already exist in df.
    """
    fd = df.loc[df["first_detect"] == 1]
    na = (
        fd.groupby([port_col, year_col])[species_col]
        .nunique()
        .reset_index(name="new_arrivals")
    )
    df = df.merge(na, on=[port_col, year_col], how="left")
    df["new_arrivals"] = df["new_arrivals"].fillna(0).astype(int)
    return df


def add_richness(df, port_col, year_col="year", species_col="species"):
    """Count distinct species per port-year."""
    rich = (
        df.groupby([port_col, year_col])[species_col]
        .nunique()
        .reset_index(name="richness")
    )
    df = df.merge(rich, on=[port_col, year_col], how="left")
    return df


# ---------------------------------------------------------------------------
# Helper: add Shannon diversity index (port-year level)
# ---------------------------------------------------------------------------
def add_shannon(df, port_col, year_col, species_col, occ_col):
    """Compute Shannon H' per port-year and merge back.

    Shannon-Wiener diversity: H' = -sum(p_i * ln(p_i))
    where p_i = n_i / N is the relative abundance of species i.

    Persistence filter: only species observed at a port in >=2 distinct
    years are included. This removes transient OBIS dataset artifacts
    that inflate diversity when a one-off dataset adds many low-count
    species to a single year.

    Returns DataFrame with new column: shannon.
    """
    # Filter to persistent species (>=2 years at this port)
    n_years = df.groupby([port_col, species_col])[year_col].transform("nunique")
    persistent = df[n_years >= 2].copy()
    n_dropped = (n_years < 2).sum()
    n_total = len(df)
    print(f"    Shannon: using {n_total - n_dropped:,}/{n_total:,} rows "
          f"({n_dropped:,} transient species-port-year rows excluded)")

    def _compute(g):
        n = g[occ_col].values.astype(float)
        N = n.sum()
        if N == 0 or len(n) == 0:
            return np.nan
        p = n / N
        mask = p > 0
        return -(p[mask] * np.log(p[mask])).sum()

    idx = (
        persistent.groupby([port_col, year_col])
        .apply(_compute)
        .reset_index(name="shannon")
    )

    df = df.merge(idx, on=[port_col, year_col], how="left")
    return df


# ---------------------------------------------------------------------------
# Helper: GBIF survey effort (number of contributing datasets per port-year)
# ---------------------------------------------------------------------------
def _query_gbif_datasets(lat, lon, year, radius_deg=0.5, max_retries=3):
    """Count distinct GBIF datasets within bounding box of a port for one year."""
    url = "https://api.gbif.org/v1/occurrence/search"
    params = {
        "decimalLatitude": f"{lat - radius_deg},{lat + radius_deg}",
        "decimalLongitude": f"{lon - radius_deg},{lon + radius_deg}",
        "year": str(int(year)),
        "facet": "datasetKey",
        "facetLimit": 500,
        "limit": 0,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            facets = data.get("facets", [])
            if facets:
                return len(facets[0].get("counts", []))
            return 0
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"    WARNING: GBIF query failed for "
                      f"({lat:.2f}, {lon:.2f}, {year}): {e}")
                return np.nan
    return np.nan


def build_survey_effort(df, port_col, lat_col, lon_col, year_col="year"):
    """Build survey effort variable from GBIF dataset counts.

    For each unique (port, year), queries GBIF to count distinct contributing
    datasets within 0.5 degrees of port coordinates. Results are cached to
    Output/gbif_survey_cache.csv to avoid repeated API calls.

    Returns DataFrame with columns: [port_col, year_col, survey, log_survey].
    """
    # Load cache if exists
    cache = {}
    if GBIF_CACHE.exists():
        cached = pd.read_csv(GBIF_CACHE)
        cached = cached.dropna(subset=["lat", "lon", "year", "n_datasets"])
        for _, row in cached.iterrows():
            cache[(round(row["lat"], 2), round(row["lon"], 2),
                   int(row["year"]))] = int(row["n_datasets"])
        print(f"    Loaded {len(cache):,} cached GBIF queries")

    # Get unique port-year combos with coordinates
    ports = (
        df.groupby([port_col, year_col])
        .agg(lat=(lat_col, "first"), lon=(lon_col, "first"))
        .reset_index()
    )
    # Drop rows without valid coordinates
    ports = ports.dropna(subset=["lat", "lon"])

    results = []
    n_new = 0
    n_total = len(ports)
    for idx, row in ports.iterrows():
        lat_r = round(row["lat"], 2)
        lon_r = round(row["lon"], 2)
        yr = int(row[year_col])
        key = (lat_r, lon_r, yr)

        if key in cache:
            n_ds = cache[key]
        else:
            n_ds = _query_gbif_datasets(row["lat"], row["lon"], yr)
            if not (n_ds is None or (isinstance(n_ds, float) and np.isnan(n_ds))):
                cache[key] = n_ds  # only cache successful queries
            n_new += 1
            if n_new % 100 == 0:
                print(f"      Queried {n_new} new port-years from GBIF "
                      f"({n_new + len(results) - n_new}/{n_total}) ...")
            time.sleep(0.35)  # Rate limit: ~3 requests/sec

        results.append({
            port_col: row[port_col],
            year_col: yr,
            "survey": n_ds,
        })

    # Save updated cache
    cache_rows = [{"lat": k[0], "lon": k[1], "year": k[2], "n_datasets": v}
                  for k, v in cache.items()]
    pd.DataFrame(cache_rows).to_csv(GBIF_CACHE, index=False)
    if n_new > 0:
        print(f"    GBIF survey: {n_new} new queries, {len(cache):,} total cached")
    else:
        print(f"    GBIF survey: all {len(results)} port-years found in cache")

    result_df = pd.DataFrame(results)
    result_df["log_survey"] = np.log(result_df["survey"] + 1)
    return result_df


# ---------------------------------------------------------------------------
# Helper: NBIC vessel arrival counts for D1 US ports
# ---------------------------------------------------------------------------
def _build_d1_port_traffic():
    """Count overseas vessel arrivals per US port-year from raw NBIC data.

    Returns a DataFrame with columns:
        arrival_port_lower, year, n_arrivals, log_arrivals
    where arrival_port_lower is the lowercased NBIC Arrival_Port name,
    matching D1's arrival_port_official.
    """
    sa_path = RAW /"nbic_vessel_arrivals.csv"
    print(f"  Loading {sa_path.name} for D1 vessel counts ...")
    sa = pd.read_csv(sa_path, low_memory=False,
                     usecols=["Arrival_Port", "Arrival_Country",
                              "Transit_Type", "Arrival_Date"])
    sa = sa[sa["Arrival_Country"] == "US"].copy()
    sa = sa[sa["Transit_Type"] == "Overseas"]

    # Extract year
    sa["year"] = pd.to_numeric(sa["Arrival_Date"].str[:4], errors="coerce")
    sa = sa.dropna(subset=["year"])
    sa["year"] = sa["year"].astype(int)

    # Keep D1 period (2005-2015): BWE data starts in 2005
    sa = sa[(sa["year"] >= 2005) & (sa["year"] <= 2015)]

    # Clean port names and lowercase for matching with arrival_port_official
    sa["Arrival_Port"] = (
        sa["Arrival_Port"]
        .str.replace(r"\s*\([^)]+\)", "", regex=True)
    )
    sa["arrival_port_lower"] = sa["Arrival_Port"].str.lower().str.strip()

    # Count arrivals per port-year
    traffic = (
        sa.groupby(["arrival_port_lower", "year"], as_index=False)
        .size()
        .rename(columns={"size": "n_arrivals"})
    )
    traffic["log_arrivals"] = np.log(traffic["n_arrivals"] + 1)

    print(f"    D1 port traffic: {len(traffic):,} port-year pairs, "
          f"{traffic['arrival_port_lower'].nunique()} ports")
    return traffic


# ============================= OUTPUT 1: D1 ===============================
def build_d1():
    print("=" * 70)
    print("Building D1_data.csv")
    print("=" * 70)

    # 1. Load raw data
    path = RAW /"obis_species_occurrences.csv"
    print(f"  Loading {path.name} ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"    Raw rows: {len(df):,}")

    # Lowercase all column names
    df.columns = df.columns.str.lower()
    print(f"    Columns (lowercased): {list(df.columns)}")

    # 2. Compute bwe: open-ocean exchange volume summed across vessel types.
    #    Note: disch_vol_mt_* (discharge at port) equals bwe_mt_* (corr=1.0),
    #    so bwe_mt_* captures the exchange-and-discharge event in a single measure.
    #    gen bwe = bwe_mt_bulker + bwe_mt_container + bwe_mt_generalcargo + bwe_mt_tanker
    bwe_cols = ["bwe_mt_bulker", "bwe_mt_container",
                "bwe_mt_general cargo", "bwe_mt_tanker"]
    for c in bwe_cols:
        df[c] = df[c].fillna(0)
    bwe_mt = df[bwe_cols].sum(axis=1)              # in metric tons
    df["bwe"] = bwe_mt / 1_000_000                  # levels, millions MT (for PPML)
    df["log_bwe"] = np.log(bwe_mt + 1)              # log(MT + 1) (for OLS)
    print(f"    BWE computed (exchange only, mean={df['bwe'].mean():.4f} M MT)")

    # 3. Destring equivalents
    for c in ["mean_sst", "mean_bathymetry", "occurence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 3b. Collapse to port × species × year level
    #     Raw data is at location level (multiple OBIS lat/lon per port-species-year).
    #     Treatment varies only at port-year → location-level rows are pseudo-replication.
    #     Sum occurrence counts, average environmental controls across locations.
    n_before = len(df)
    group_keys = ["arrival_port_official", "year", "species"]
    agg_dict = {
        "occurence": "sum",
        "bwe": "first",              # same within port-year
        "log_bwe": "first",          # same within port-year
        "mean_sst": "mean",
        "mean_bathymetry": "mean",
        "port_country": "first",
        "iso_a2": "first",
        "all_period": "first",
        "port_lat": "first",
        "port_lon": "first",
    }
    df = df.groupby(group_keys, as_index=False).agg(agg_dict)
    print(f"    Collapsed to port-species-year: {n_before:,} → {len(df):,} rows")

    # 4. Policy dummy
    df["policy"] = (df["year"] > 2011).astype(int)

    # 5. Fill missing all_period
    df["all_period"] = df["all_period"].fillna(0)

    # 6. Neighbor flag
    neighbors = {
        "AG", "BB", "CU", "DM", "DO", "GD", "HT", "JM", "KN", "LC",
        "TT", "VC", "VE", "PA", "BZ", "HN", "NI", "CR", "MX", "BS",
        "KY", "TC", "VG", "VI", "PR", "AI", "MS", "GP", "MQ", "BL",
        "MF", "AW", "CW", "BQ", "SX", "GF", "CO",
    }
    df["keep_flag"] = df["iso_a2"].isin(neighbors).astype(int)
    print(f"    Neighbors flagged: {df['keep_flag'].sum():,} rows")

    # 7. First detect
    df = add_first_detect(df, port_col="arrival_port_official")
    print(f"    First detections: {df['first_detect'].sum():,}")

    # 8. New arrivals (count of first detections per port-year)
    df = add_new_arrivals(df, port_col="arrival_port_official")
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 9. Richness
    df = add_richness(df, port_col="arrival_port_official")
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate: new_arrivals must never exceed richness
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, (
        f"BUG: {len(bad)} rows have new_arrivals > richness. "
        f"Example: {bad[['arrival_port_official','year','new_arrivals','richness']].head()}"
    )

    # 10. Shannon diversity index
    df = add_shannon(df, port_col="arrival_port_official", year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 10b. Survey effort (GBIF dataset counts)
    survey_df = build_survey_effort(df, port_col="arrival_port_official",
                                     lat_col="port_lat", lon_col="port_lon")
    df = df.merge(survey_df, on=["arrival_port_official", "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 11. Merge NBIC vessel arrival counts (US ports only)
    traffic = _build_d1_port_traffic()
    df["arrival_port_lower"] = df["arrival_port_official"].str.lower().str.strip()
    df = df.merge(traffic, on=["arrival_port_lower", "year"], how="left")
    df["log_arrivals"] = df["log_arrivals"].fillna(0)
    df["n_arrivals"] = df["n_arrivals"].fillna(0)
    us_mask = df["port_country"] == "US"
    n_matched = us_mask.sum() - df.loc[us_mask, "log_arrivals"].eq(0).sum()
    n_total_us = us_mask.sum()
    print(f"    NBIC traffic merge: {n_matched:,}/{n_total_us:,} US rows matched")
    df = df.drop(columns=["arrival_port_lower"])

    # 12. Keep columns (include port coordinates for Conley SE)
    keep = [
        "arrival_port_official", "year", "species", "port_country", "iso_a2",
        "occurence", "bwe", "log_bwe", "mean_sst", "mean_bathymetry", "all_period",
        "policy", "keep_flag", "first_detect", "new_arrivals", "richness",
        "shannon", "port_lat", "port_lon", "n_arrivals", "log_arrivals",
        "survey", "log_survey",
    ]
    df = df[keep]

    # 12. Save
    out_path = PROCESSED / "D1_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# ==================== OUTPUT 1b: D1 BALANCED (WITH ZEROS) =================

def build_d1_balanced():
    """Build a balanced D1 panel with zeros for Panel A robustness.

    For each port, the species universe is all species ever observed there
    in 2007-2015. The panel is expanded so that every (port, species, year)
    cell exists; unobserved cells get occurrence = 0.  Controls are filled
    from port-year level data (SST/bathymetry averaged across observed
    species within each port-year).

    Reads the already-prepared D1_data.csv to avoid re-running GBIF and
    NBIC queries.  Saves Output/D1_data_balanced.csv.
    """
    print("=" * 70)
    print("Building D1_data_balanced.csv (balanced panel with zeros)")
    print("=" * 70)

    # --- 1. Load collapsed D1 panel, filter to estimation window ----------
    path = PROCESSED / "D1_data.csv"
    df = pd.read_csv(path, low_memory=False)
    for c in ["year", "occurence", "policy", "keep_flag", "first_detect",
              "all_period", "n_arrivals", "survey"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["bwe", "log_bwe", "mean_sst", "mean_bathymetry",
              "log_arrivals", "log_survey", "shannon",
              "new_arrivals", "richness", "port_lat", "port_lon"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[(df["year"] >= 2007) & (df["year"] <= 2015)].copy()
    print(f"  Loaded D1_data.csv, 2007-2015: {len(df):,} rows")
    print(f"  Unique ports: {df['arrival_port_official'].nunique()}")
    print(f"  Unique species: {df['species'].nunique()}")

    # --- 2. Port-year reference table (for filling zero rows) -------------
    py = df.groupby(["arrival_port_official", "year"]).agg(
        bwe=("bwe", "first"),
        log_bwe=("log_bwe", "first"),
        policy=("policy", "first"),
        mean_sst_py=("mean_sst", "mean"),
        mean_bathymetry_py=("mean_bathymetry", "mean"),
        n_arrivals=("n_arrivals", "first"),
        log_arrivals=("log_arrivals", "first"),
        survey=("survey", "first"),
        log_survey=("log_survey", "first"),
        new_arrivals=("new_arrivals", "first"),
        richness=("richness", "first"),
        shannon=("shannon", "first"),
        port_country=("port_country", "first"),
        iso_a2=("iso_a2", "first"),
        keep_flag=("keep_flag", "first"),
    ).reset_index()

    # Port-level coordinates (first non-null per port)
    port_coords = (
        df.groupby("arrival_port_official")
        .agg(port_lat=("port_lat", "first"), port_lon=("port_lon", "first"))
        .reset_index()
    )

    # Species-level all_period flag
    all_period_lkp = df.groupby("species")["all_period"].first().reset_index()

    # --- 3. Build full cross-product: port × species_ever × existing years -
    #     For each port, expand to all species ever observed there × years
    #     where that port appears in the data.
    port_species = (
        df.groupby("arrival_port_official")["species"]
        .apply(lambda x: x.unique().tolist())
        .reset_index()
        .rename(columns={"species": "sp_list"})
    )
    port_years = df[["arrival_port_official", "year"]].drop_duplicates()

    chunks = []
    for _, row in port_species.iterrows():
        port = row["arrival_port_official"]
        sp_arr = row["sp_list"]
        yrs = port_years.loc[
            port_years["arrival_port_official"] == port, "year"
        ].values
        idx = pd.MultiIndex.from_product(
            [sp_arr, yrs], names=["species", "year"]
        )
        chunk = pd.DataFrame(index=idx).reset_index()
        chunk["arrival_port_official"] = port
        chunks.append(chunk)

    full_index = pd.concat(chunks, ignore_index=True)
    print(f"  Full cross-product: {len(full_index):,} rows")

    # --- 4. Left-merge observed occurrence data ---------------------------
    obs_cols = ["arrival_port_official", "year", "species",
                "occurence", "mean_sst", "mean_bathymetry", "first_detect"]
    obs = df[obs_cols].copy()

    balanced = full_index.merge(
        obs, on=["arrival_port_official", "year", "species"], how="left"
    )
    n_zeros = balanced["occurence"].isna().sum()
    balanced["occurence"] = balanced["occurence"].fillna(0).astype(int)
    balanced["first_detect"] = balanced["first_detect"].fillna(0).astype(int)
    print(f"  Zero rows added: {n_zeros:,} ({100 * n_zeros / len(balanced):.1f}%)")

    # --- 5. Fill port-year controls for zero rows -------------------------
    balanced = balanced.merge(py, on=["arrival_port_official", "year"], how="left")

    # SST/bathymetry: keep species-specific value where observed,
    # use port-year mean for zero rows
    balanced["mean_sst"] = balanced["mean_sst"].fillna(balanced["mean_sst_py"])
    balanced["mean_bathymetry"] = balanced["mean_bathymetry"].fillna(
        balanced["mean_bathymetry_py"]
    )
    balanced.drop(columns=["mean_sst_py", "mean_bathymetry_py"], inplace=True)

    # Port coordinates
    balanced = balanced.merge(port_coords, on="arrival_port_official", how="left")

    # all_period (species-level)
    balanced = balanced.merge(all_period_lkp, on="species", how="left")
    balanced["all_period"] = balanced["all_period"].fillna(0)

    # --- 6. Select columns and save (same structure as D1_data.csv) -------
    keep = [
        "arrival_port_official", "year", "species", "port_country", "iso_a2",
        "occurence", "bwe", "log_bwe", "mean_sst", "mean_bathymetry",
        "all_period", "policy", "keep_flag", "first_detect", "new_arrivals",
        "richness", "shannon", "port_lat", "port_lon", "n_arrivals",
        "log_arrivals", "survey", "log_survey",
    ]
    balanced = balanced[keep]

    out_path = PROCESSED / "D1_data_balanced.csv"
    balanced.to_csv(out_path, index=False)

    n_z = (balanced["occurence"] == 0).sum()
    n_pos = (balanced["occurence"] > 0).sum()
    n_us = (balanced["port_country"] == "US").sum()
    n_nb = (balanced["keep_flag"] == 1).sum()
    print(f"  Saved {out_path}")
    print(f"  Total: {len(balanced):,}  |  Positive: {n_pos:,}  |  Zeros: {n_z:,}")
    print(f"  US rows: {n_us:,}  |  Neighbor rows: {n_nb:,}")
    print()
    return balanced


# ============================ OUTPUT 2: D2 US =============================

def _build_d2_port_traffic():
    """Count overseas vessel arrivals per US port-year from raw NBIC data (2015-2019).

    Same logic as _build_d1_port_traffic() but for the D2 estimation period.
    Returns a DataFrame with columns:
        arrival_port_lower, year, n_arrivals, log_arrivals
    """
    sa_path = RAW /"nbic_vessel_arrivals.csv"
    print(f"  Loading {sa_path.name} for D2 vessel counts ...")
    sa = pd.read_csv(sa_path, low_memory=False,
                     usecols=["Arrival_Port", "Arrival_Country",
                              "Transit_Type", "Arrival_Date"])
    sa = sa[sa["Arrival_Country"] == "US"].copy()
    sa = sa[sa["Transit_Type"] == "Overseas"]

    # Extract year
    sa["year"] = pd.to_numeric(sa["Arrival_Date"].str[:4], errors="coerce")
    sa = sa.dropna(subset=["year"])
    sa["year"] = sa["year"].astype(int)

    # Keep D2 period (2015-2019)
    sa = sa[(sa["year"] >= 2015) & (sa["year"] <= 2019)]

    # Clean port names and lowercase for matching with arrival_port_official
    sa["Arrival_Port"] = (
        sa["Arrival_Port"]
        .str.replace(r"\s*\([^)]+\)", "", regex=True)
    )
    sa["arrival_port_lower"] = sa["Arrival_Port"].str.lower().str.strip()

    # Count arrivals per port-year
    traffic = (
        sa.groupby(["arrival_port_lower", "year"], as_index=False)
        .size()
        .rename(columns={"size": "n_arrivals"})
    )
    traffic["log_arrivals"] = np.log(traffic["n_arrivals"] + 1)

    print(f"    D2 port traffic: {len(traffic):,} port-year pairs, "
          f"{traffic['arrival_port_lower'].nunique()} ports")
    return traffic


def _build_d2_us_bwts_count():
    """Build BWTS treatment variables per US port-year from NBIC data (2015-2019).

    Computes:
        nb_bwts       : count of BWTS-equipped overseas vessels per port-year
        share_treated : sum_Treatment_MT / (sum_Treatment_MT + sum_Exchange_MT)
                        i.e. share of ballast water volume treated (vs exchanged)
                        at each US port-year. This mirrors the July 2025 paper's
                        "Share of Water Treated in the US" variable.

    Steps:
        1. Load nbic_vessel_arrivals.csv, filter to US overseas arrivals 2015-2019.
        2. Load nbic_bwts_registry.csv, get year_first_bwts per IMO.
        3. Flag each arrival as is_bwts if year >= year_first_bwts.
        4. Aggregate per (port, year): nb_bwts count + volume share.

    Returns a DataFrame with columns:
        arrival_port_lower, year, nb_bwts, share_treated
    """
    # 1. Load NBIC vessel arrivals with IMO and volume columns
    sa_path = RAW /"nbic_vessel_arrivals.csv"
    print(f"  Loading {sa_path.name} for D2 US BWTS counts + volumes ...")
    sa = pd.read_csv(sa_path, low_memory=False,
                     usecols=["Arrival_Port", "Arrival_Country",
                              "Transit_Type", "Arrival_Date", "IMO_Number",
                              "sum_Treatment_MT", "sum_Exchange_MT",
                              "sum_OtherBWM_MT"])
    sa = sa[sa["Arrival_Country"] == "US"].copy()
    sa = sa[sa["Transit_Type"] == "Overseas"]

    # Extract year
    sa["year"] = pd.to_numeric(sa["Arrival_Date"].str[:4], errors="coerce")
    sa = sa.dropna(subset=["year"])
    sa["year"] = sa["year"].astype(int)
    sa = sa[(sa["year"] >= 2015) & (sa["year"] <= 2019)]

    # Clean IMO
    sa["IMO_Number"] = pd.to_numeric(sa["IMO_Number"], errors="coerce")
    sa = sa.dropna(subset=["IMO_Number"])
    sa["IMO_Number"] = sa["IMO_Number"].astype(int)

    # Clean volume columns
    for vc in ["sum_Treatment_MT", "sum_Exchange_MT", "sum_OtherBWM_MT"]:
        sa[vc] = pd.to_numeric(sa[vc], errors="coerce").fillna(0)

    # Diagnostic: OtherBWM relative to Treatment+Exchange
    total_te = sa["sum_Treatment_MT"].sum() + sa["sum_Exchange_MT"].sum()
    total_other = sa["sum_OtherBWM_MT"].sum()
    pct_other = 100 * total_other / (total_te + total_other) if (total_te + total_other) > 0 else 0
    print(f"    Volume diagnostic: Treatment+Exchange={total_te:,.0f} MT, "
          f"OtherBWM={total_other:,.0f} MT ({pct_other:.2f}% of total)")

    # Clean port names (same logic as _build_d2_port_traffic)
    sa["Arrival_Port"] = (
        sa["Arrival_Port"]
        .str.replace(r"\s*\([^)]+\)", "", regex=True)
    )
    sa["arrival_port_lower"] = sa["Arrival_Port"].str.lower().str.strip()
    print(f"    US overseas arrivals 2015-2019: {len(sa):,} rows, "
          f"{sa['arrival_port_lower'].nunique()} ports, "
          f"{sa['IMO_Number'].nunique():,} vessels")

    # 2. Load treatment file — same as build_d2_nous step 6b
    treat_path = RAW /"nbic_bwts_registry.csv"
    print(f"  Loading {treat_path.name} ...")
    treat = pd.read_csv(treat_path, low_memory=False)
    treat = treat.loc[treat["treatment_implementation"] == 1].copy()
    treat["IMO_Number"] = treat["IMO_Number"].dropna().astype(int)
    treat["Arrival_Date"] = pd.to_datetime(treat["Arrival_Date"], errors="coerce")
    year_first_bwts = (
        treat.groupby("IMO_Number")["Arrival_Date"]
        .min()
        .dt.year
        .reset_index(name="year_first_bwts")
    )
    print(f"    BWTS-equipped IMOs: {len(year_first_bwts):,}")

    # 3. Flag BWTS vessels (time-varying)
    sa = sa.merge(year_first_bwts, on="IMO_Number", how="left")
    sa["is_bwts"] = (
        sa["year_first_bwts"].notna()
        & (sa["year"] >= sa["year_first_bwts"])
    ).astype(int)
    print(f"    BWTS-flagged arrivals: {sa['is_bwts'].sum():,} / {len(sa):,}")

    # 4. Aggregate per (port, year): count + volume share
    agg = sa.groupby(["arrival_port_lower", "year"]).agg(
        nb_bwts=("is_bwts", "sum"),
        total_treatment_mt=("sum_Treatment_MT", "sum"),
        total_exchange_mt=("sum_Exchange_MT", "sum"),
    ).reset_index()

    # share_treated = treated / (treated + exchanged)
    # Denominator intentionally excludes OtherBWM (negligible; see diagnostic above).
    # This captures the substitution margin between exchange and treatment.
    total_vol = agg["total_treatment_mt"] + agg["total_exchange_mt"]
    agg["share_treated"] = np.where(
        total_vol > 0,
        agg["total_treatment_mt"] / total_vol,
        0.0
    )
    n_zero_vol = (total_vol == 0).sum()
    print(f"    Port-years with zero treatment+exchange volume: "
          f"{n_zero_vol}/{len(agg)}")

    print(f"    nb_bwts computed for {len(agg):,} US port-year pairs")
    print(f"    nb_bwts > 0: {(agg['nb_bwts'] > 0).sum():,} port-years")
    print(f"    share_treated: mean={agg['share_treated'].mean():.4f}, "
          f"median={agg['share_treated'].median():.4f}, "
          f"max={agg['share_treated'].max():.4f}")
    print(f"    share_treated > 0: {(agg['share_treated'] > 0).sum():,} port-years")

    return agg[["arrival_port_lower", "year", "nb_bwts", "share_treated"]]


def build_d2_us():
    """Build D2 US dataset from obis_species_occurrences.csv.

    Uses the SAME data source and SAME BWE computation as D1,
    filtered to 2015-2019. This ensures perfect consistency between
    D1 and D2 US treatment variables.
    """
    print("=" * 70)
    print("Building D2_US_data.csv  (from OBIS species occurrences, same base)")
    print("=" * 70)

    # 1. Load raw data — SAME source as D1
    path = RAW /"obis_species_occurrences.csv"
    print(f"  Loading {path.name} ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"    Raw rows: {len(df):,}")

    # Lowercase all column names
    df.columns = df.columns.str.lower()

    # 2. Filter to US ports only
    df = df[df["port_country"] == "US"].copy()
    print(f"    US rows: {len(df):,}")

    # 3. Compute BWE — IDENTICAL to D1
    bwe_cols = ["bwe_mt_bulker", "bwe_mt_container",
                "bwe_mt_general cargo", "bwe_mt_tanker"]
    for c in bwe_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    bwe_mt = df[bwe_cols].sum(axis=1)              # in metric tons
    df["bwe"] = bwe_mt / 1_000_000                  # levels, millions MT (for PPML)
    df["log_bwe"] = np.log(bwe_mt + 1)              # log(MT + 1) (for OLS)
    print(f"    BWE computed (exchange only, mean={df['bwe'].mean():.4f} M MT)")

    # 4. Destring equivalents
    for c in ["mean_sst", "mean_bathymetry", "occurence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 5. Collapse to port x species x year — IDENTICAL to D1
    n_before = len(df)
    group_keys = ["arrival_port_official", "year", "species"]
    agg_dict = {
        "occurence": "sum",
        "bwe": "first",              # same within port-year
        "log_bwe": "first",          # same within port-year
        "mean_sst": "mean",
        "mean_bathymetry": "mean",
        "all_period": "first",
        "port_lat": "first",
        "port_lon": "first",
    }
    df = df.groupby(group_keys, as_index=False).agg(agg_dict)
    print(f"    Collapsed to port-species-year: {n_before:,} -> {len(df):,} rows")

    # 6. Fill missing all_period
    df["all_period"] = df["all_period"].fillna(0)

    # 7. First detect on FULL time range (before year filter)
    #    D1 official data spans 2004-2019, so species first seen in 2004-2014
    #    are NOT flagged as new in 2015-2019.
    df = add_first_detect(df, port_col="arrival_port_official")
    n_fd_all = df["first_detect"].sum()
    print(f"    First detections (all years): {n_fd_all:,}")

    # 8. Filter to D2 estimation period 2015-2019
    df = df[(df["year"] >= 2015) & (df["year"] <= 2019)].copy()
    print(f"    After year filter (2015-2019): {len(df):,} rows")
    print(f"    US ports: {df['arrival_port_official'].nunique()}")
    print(f"    First detections (2015-2019): {df['first_detect'].sum():,}")

    # 9. New arrivals (count of first detections per port-year)
    df = add_new_arrivals(df, port_col="arrival_port_official")
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 10. Richness
    df = add_richness(df, port_col="arrival_port_official")
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate: new_arrivals must never exceed richness
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, (
        f"BUG: {len(bad)} rows have new_arrivals > richness. "
        f"Example: {bad[['arrival_port_official','year','new_arrivals','richness']].head()}"
    )

    # 11. Shannon diversity index
    df = add_shannon(df, port_col="arrival_port_official", year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 12. Survey effort (GBIF dataset counts)
    survey_df = build_survey_effort(df, port_col="arrival_port_official",
                                     lat_col="port_lat", lon_col="port_lon")
    df = df.merge(survey_df, on=["arrival_port_official", "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 13. Merge NBIC vessel arrival counts (same as D1)
    traffic = _build_d2_port_traffic()
    df["arrival_port_lower"] = df["arrival_port_official"].str.lower().str.strip()
    df = df.merge(traffic, on=["arrival_port_lower", "year"], how="left")
    df["log_arrivals"] = df["log_arrivals"].fillna(0)
    df["n_arrivals"] = df["n_arrivals"].fillna(0)
    n_matched = (df["n_arrivals"] > 0).sum()
    print(f"    NBIC traffic merge: {n_matched:,}/{len(df):,} US rows matched")

    # 14. Build nb_bwts for US ports from NBIC arrivals + BWTS registry
    #     Mirrors the non-US construction (build_d2_nous step 6) but uses
    #     nbic_vessel_arrivals.csv (US port arrivals) instead of Lloyd's.
    nb_bwts_us = _build_d2_us_bwts_count()
    df = df.merge(nb_bwts_us, on=["arrival_port_lower", "year"], how="left")
    df["nb_bwts"] = df["nb_bwts"].fillna(0).astype(int)
    df["share_treated"] = df["share_treated"].fillna(0.0)
    n_bwts_matched = (df["nb_bwts"] > 0).sum()
    print(f"    nb_bwts merge: {n_bwts_matched:,}/{len(df):,} US rows with BWTS>0")
    print(f"    nb_bwts distribution: mean={df.groupby(['arrival_port_official','year'])['nb_bwts'].first().mean():.1f}, "
          f"max={df['nb_bwts'].max()}")
    print(f"    share_treated merge: mean={df.groupby(['arrival_port_official','year'])['share_treated'].first().mean():.4f}")

    # Port name matching diagnostic
    ports_main = set(df["arrival_port_lower"].unique())
    ports_bwts = set(nb_bwts_us["arrival_port_lower"].unique())
    unmatched_bwts = ports_bwts - ports_main
    unmatched_main = ports_main - ports_bwts
    print(f"    Ports in nb_bwts but not in main data: {len(unmatched_bwts)}")
    print(f"    Ports in main data but not in nb_bwts: {len(unmatched_main)}")
    if unmatched_bwts:
        print(f"      Examples (nb_bwts only): {sorted(unmatched_bwts)[:10]}")
    if unmatched_main:
        print(f"      Examples (main only): {sorted(unmatched_main)[:10]}")

    # Compute n_non_bwts = n_arrivals - nb_bwts (orthogonal traffic control)
    df["n_non_bwts"] = (df["n_arrivals"] - df["nb_bwts"]).clip(lower=0)

    df = df.drop(columns=["arrival_port_lower"])

    # 15. Keep columns (same structure as D1, without policy/keep_flag)
    keep = [
        "arrival_port_official", "year", "species",
        "occurence", "bwe", "log_bwe", "nb_bwts", "n_non_bwts", "share_treated",
        "mean_sst", "mean_bathymetry",
        "all_period", "first_detect", "new_arrivals", "richness",
        "shannon", "port_lat", "port_lon", "n_arrivals", "log_arrivals",
        "survey", "log_survey",
    ]
    df = df[keep]

    # 16. Save
    out_path = PROCESSED / "D2_US_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# =========================== OUTPUT 3: D2 noUS ============================
def build_d2_nous():
    print("=" * 70)
    print("Building D2_noUS_data.csv")
    print("=" * 70)

    # 1. Load non-US OBIS occurrences
    path = RAW /"obis_nonus_occurrences.csv"
    print(f"  Loading {path.name} ...")
    df = pd.read_csv(path, low_memory=False)
    print(f"    Raw rows: {len(df):,}")

    # Drop unnamed columns
    drop_cols = [c for c in df.columns if c.startswith("Unnamed") or c == "v1"]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Lowercase column names
    df.columns = df.columns.str.lower()
    print(f"    Columns (lowercased): {list(df.columns)}")

    # 2. Convert to numeric (before any filtering, needed for collapse)
    for c in ["mean_sst", "mean_bathymetry", "occurence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 3. Collapse across gt_quant on ALL years (before year filter)
    drop_before_collapse = ["gt_quant", "share_bwts_ships", "bwts_newvessel"]
    group_keys = ["unlocode", "year", "species", "iso3"]
    agg_cols = [c for c in df.columns if c not in group_keys + drop_before_collapse]
    agg_dict = {c: "first" for c in agg_cols}
    df = df.groupby(group_keys, as_index=False).agg(agg_dict)
    print(f"    After collapse across gt_quant: {len(df):,} rows")

    # 4. Compute first_detect on FULL time range (before year filter)
    #    This ensures species first seen before 2015 are NOT flagged as new in 2015.
    df = add_first_detect(df, port_col="unlocode")
    n_fd_all = df["first_detect"].sum()
    print(f"    First detections (all years): {n_fd_all:,}")

    # 5. Now filter to estimation period 2015-2019
    df = df[(df["year"] >= 2015) & (df["year"] <= 2019)].copy()
    print(f"    After year filter (2015-2019): {len(df):,} rows")
    print(f"    First detections (2015-2019): {df['first_detect'].sum():,}")

    # 6. Build nb_bwts and Bartik instrument from Lloyd's data
    # 6a. Load Lloyd's vessel routes (include port_code_i for Bartik)
    lloyds_path = RAW /"lloyds_vessel_routes.csv"
    print(f"  Loading {lloyds_path.name} ...")
    lloyds = pd.read_csv(lloyds_path, low_memory=False)
    print(f"    Lloyd's raw rows: {len(lloyds):,}")

    # Keep needed columns and filter
    lloyds = lloyds[["port_code_i", "port_code_j", "year", "imo", "iso3_i"]].copy()
    lloyds = lloyds[(lloyds["year"] >= 2015) & (lloyds["year"] <= 2019)]
    lloyds = lloyds[lloyds["iso3_i"] == "USA"]
    print(f"    Lloyd's after filter (2015-2019, USA origin): {len(lloyds):,}")

    # 6b. Load NBIC BWTS registry (time-varying BWTS flag)
    treat_path = RAW /"nbic_bwts_registry.csv"
    print(f"  Loading {treat_path.name} ...")
    treat = pd.read_csv(treat_path, low_memory=False)
    treat = treat.loc[treat["treatment_implementation"] == 1].copy()
    treat["IMO_Number"] = treat["IMO_Number"].dropna().astype(int)
    treat["Arrival_Date"] = pd.to_datetime(treat["Arrival_Date"], errors="coerce")
    # Year of first US arrival with BWTS = proxy for "equipped from this year on"
    year_first_bwts = (
        treat.groupby("IMO_Number")["Arrival_Date"]
        .min()
        .dt.year
        .reset_index(name="year_first_bwts")
    )
    print(f"    BWTS-equipped IMOs: {len(year_first_bwts):,}")
    print(f"    Year first BWTS distribution:")
    print(year_first_bwts["year_first_bwts"].value_counts().sort_index().to_string())

    # 6c. Flag BWTS vessels in Lloyd's (time-varying)
    lloyds = lloyds.merge(
        year_first_bwts.rename(columns={"IMO_Number": "imo"}),
        on="imo", how="left",
    )
    lloyds["is_bwts"] = (
        lloyds["year_first_bwts"].notna()
        & (lloyds["year"] >= lloyds["year_first_bwts"])
    ).astype(int)

    # 6d. Group by [port_code_j, year], sum is_bwts -> nb_bwts
    #     Also compute n_arrivals_us (total US-origin arrivals) and
    #     share_bwts = nb_bwts / n_arrivals_us for port-FE robustness.
    bwts_agg = (
        lloyds.groupby(["port_code_j", "year"])
        .agg(nb_bwts=("is_bwts", "sum"), n_arrivals_us=("imo", "size"))
        .reset_index()
    )
    bwts_agg["share_bwts"] = bwts_agg["nb_bwts"] / bwts_agg["n_arrivals_us"]
    bwts_agg = bwts_agg.rename(columns={"port_code_j": "unlocode"})
    print(f"    nb_bwts computed for {len(bwts_agg):,} port-year pairs")
    print(f"    share_bwts: mean={bwts_agg['share_bwts'].mean():.4f}, "
          f"sd={bwts_agg['share_bwts'].std():.4f}")

    # 6e. Bartik / shift-share instrument for D2 causal identification.
    #
    #   Used by: 3_Bartik_D2.py (reduced-form PPML + Mundlak decomposition).
    #
    #   Design (Goldsmith-Pinkham, Sorkin & Swift 2020):
    #     shock_kt  = BWTS adoption rate at US departure port k in year t
    #     share_jk  = foreign port j's baseline (2015) share of traffic from US port k
    #     bartik_jt = Σ_k share_jk × shock_kt   (predicted BWTS exposure)
    #
    #   Identifying variation: different US ports adopt BWTS at different rates
    #   (e.g., Portland 37% vs Miami 0% by 2019). Foreign ports connected to
    #   early-adopting US ports get higher predicted treatment. This variation
    #   is within-country-year and NOT absorbed by country or year FE.
    print("    Building Bartik instrument ...")

    # Shock: BWTS rate by US departure port × year
    us_port_rate = (
        lloyds.groupby(["port_code_i", "year"])
        .agg(bwts_sum=("is_bwts", "sum"), vessel_count=("imo", "size"))
        .reset_index()
    )
    us_port_rate["bwts_rate_kt"] = us_port_rate["bwts_sum"] / us_port_rate["vessel_count"]

    # Share: baseline (2015) connectivity from foreign port j to US port k
    baseline = lloyds[lloyds["year"] == 2015].copy()
    share_jk = (
        baseline.groupby(["port_code_j", "port_code_i"])
        .size()
        .reset_index(name="n_routes_2015")
    )
    total_j = (
        share_jk.groupby("port_code_j")["n_routes_2015"]
        .sum()
        .reset_index(name="total_routes_2015")
    )
    share_jk = share_jk.merge(total_j, on="port_code_j")
    share_jk["share_jk"] = share_jk["n_routes_2015"] / share_jk["total_routes_2015"]

    # Predicted treatment: sum of share × shock over US ports
    bartik = share_jk[["port_code_j", "port_code_i", "share_jk"]].merge(
        us_port_rate[["port_code_i", "year", "bwts_rate_kt"]],
        on="port_code_i", how="inner",
    )
    bartik["weighted_rate"] = bartik["share_jk"] * bartik["bwts_rate_kt"]
    bartik_agg = (
        bartik.groupby(["port_code_j", "year"])["weighted_rate"]
        .sum()
        .reset_index(name="bartik")
    )
    bartik_agg = bartik_agg.rename(columns={"port_code_j": "unlocode"})
    print(f"    Bartik computed for {len(bartik_agg):,} port-year pairs")
    print(f"    bartik: mean={bartik_agg['bartik'].mean():.4f}, "
          f"sd={bartik_agg['bartik'].std():.4f}, "
          f"nonzero={(bartik_agg['bartik'] > 0).sum():,}")

    # Merge Bartik onto bwts_agg
    bwts_agg = bwts_agg.merge(bartik_agg, on=["unlocode", "year"], how="left")
    bwts_agg["bartik"] = bwts_agg["bartik"].fillna(0.0)
    nb_bwts = bwts_agg

    # 6f. Merge onto main data
    df = df.merge(nb_bwts, on=["unlocode", "year"], how="left")
    df["nb_bwts"] = df["nb_bwts"].fillna(0).astype(int)
    df["n_arrivals_us"] = df["n_arrivals_us"].fillna(0).astype(int)
    df["share_bwts"] = df["share_bwts"].fillna(0.0)
    df["bartik"] = df["bartik"].fillna(0.0)
    print(f"    After merge nb_bwts + bartik: {len(df):,} rows")

    # 7. Merge all_period
    sp_path = RAW /"species_panel_coverage.csv"
    print(f"  Loading {sp_path.name} ...")
    sp = pd.read_csv(sp_path)
    sp = sp[["species", "all_period"]].drop_duplicates(subset=["species"])
    df = df.merge(sp, on="species", how="left")
    df["all_period"] = df["all_period"].fillna(0)
    print(f"    After merge all_period: {len(df):,} rows")

    # 9. New arrivals (count of first detections per port-year)
    df = add_new_arrivals(df, port_col="unlocode")
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 10. Richness
    df = add_richness(df, port_col="unlocode")
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate: new_arrivals must never exceed richness
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, (
        f"BUG: {len(bad)} rows have new_arrivals > richness. "
        f"Example: {bad[['unlocode','year','new_arrivals','richness']].head()}"
    )

    # 11. Shannon diversity index
    df = add_shannon(df, port_col="unlocode", year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 11b. Survey effort (GBIF dataset counts)
    survey_df = build_survey_effort(df, port_col="unlocode",
                                     lat_col="latitude_port",
                                     lon_col="longitude_port")
    df = df.merge(survey_df, on=["unlocode", "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 12. Keep columns (include port coordinates for Conley SE)
    keep = [
        "unlocode", "year", "species", "iso3", "occurence",
        "mean_sst", "mean_bathymetry", "imo", "nb_bwts", "n_arrivals_us", "share_bwts", "bartik",
        "all_period", "first_detect", "new_arrivals", "richness",
        "shannon", "latitude_port", "longitude_port",
        "survey", "log_survey",
    ]
    df = df[keep]

    # 12. Save
    out_path = PROCESSED / "D2_noUS_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("Invasive Species Data Preparation")
    print("=" * 70)
    print(f"  ROOT:   {ROOT}")
    print(f"  RAW:       {RAW}")
    print(f"  PROCESSED: {PROCESSED}")
    print(f"  OUTPUT:    {OUTPUT}")
    print()

    d1 = build_d1()
    d1_bal = build_d1_balanced()
    d2_us = build_d2_us()
    d2_nous = build_d2_nous()

    print("=" * 70)
    print("All datasets built successfully.")
    print(f"  D1_data.csv:          {len(d1):>10,} rows")
    print(f"  D1_data_balanced.csv: {len(d1_bal):>10,} rows")
    print(f"  D2_US_data.csv:       {len(d2_us):>10,} rows")
    print(f"  D2_noUS_data.csv:     {len(d2_nous):>10,} rows")
    print("=" * 70)
