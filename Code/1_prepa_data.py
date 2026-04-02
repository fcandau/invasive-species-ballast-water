"""
1_prepa_data.py
===============
Prepare estimation datasets from R-constructed IAS datasets.

Reads outputs of 0_construct_IAS_datasets.R (in Data/Processed/):
  - D1_US_BDD.csv, D1_noUS_BDD.csv   (D1 occurrences + BWE)
  - D2_US_BDD.csv, D2_noUS_BDD.csv   (D2 occurrences + treatment shares)

Adds derived variables not computed in R:
  - policy, log_bwe, keep_flag
  - first_detect, new_arrivals, richness, shannon
  - survey (GBIF API), n_arrivals (NBIC traffic), log transforms
  - Bartik instrument for D2 non-US (from Lloyd's + NBIC registry)

Produces four CSV files in Data/Processed/:
  1. D1_data.csv            -- D1 exchange-based compliance (Section 4-5)
  1b. D1_data_balanced.csv  -- D1 balanced panel with zeros (Appendix robustness)
  2. D2_US_data.csv         -- D2 treatment-based compliance, US ports (Section 6)
  3. D2_noUS_data.csv       -- D2 treatment-based compliance, non-US ports (Section 6)

Usage:
  python 1_prepa_data.py

Author: Fabien Candau, Julie Schlick, and Claude Code
"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
import time

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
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
    """Flag rows where species is first detected at a port (min year)."""
    grp = df.groupby([port_col, species_col])[year_col]
    min_yr = grp.transform("min")
    df["first_detect"] = (df[year_col] == min_yr).astype(int)
    return df


def add_new_arrivals(df, port_col, year_col="year", species_col="species"):
    """Count distinct new species per port-year."""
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

    Persistence filter: only species observed at a port in >=2 distinct
    years are included.
    """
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
# Helper: GBIF survey effort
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
    """Build survey effort variable from GBIF dataset counts."""
    cache = {}
    if GBIF_CACHE.exists():
        cached = pd.read_csv(GBIF_CACHE)
        cached = cached.dropna(subset=["lat", "lon", "year", "n_datasets"])
        for _, row in cached.iterrows():
            cache[(round(row["lat"], 2), round(row["lon"], 2),
                   int(row["year"]))] = int(row["n_datasets"])
        print(f"    Loaded {len(cache):,} cached GBIF queries")

    ports = (
        df.groupby([port_col, year_col])
        .agg(lat=(lat_col, "first"), lon=(lon_col, "first"))
        .reset_index()
    )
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
                cache[key] = n_ds
            n_new += 1
            if n_new % 100 == 0:
                print(f"      Queried {n_new} new port-years from GBIF "
                      f"({n_new}/{n_total}) ...")
            time.sleep(0.35)

        results.append({
            port_col: row[port_col],
            year_col: yr,
            "survey": n_ds,
        })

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
# Helper: NBIC vessel arrival counts (US ports, needs port name crosswalk)
# ---------------------------------------------------------------------------
def _build_nbic_traffic(year_min, year_max):
    """Count overseas vessel arrivals per US port-year from raw NBIC data.

    Returns a DataFrame with columns:
        unlocode, year, n_arrivals, log_arrivals

    Matching NBIC port names to unlocodes uses the same UN_LOCODE
    crosswalk as the R script (0_construct_IAS_datasets.R).
    """
    sa_path = RAW / "nbic_vessel_arrivals.csv"
    print(f"  Loading {sa_path.name} for vessel counts ({year_min}-{year_max}) ...")
    sa = pd.read_csv(sa_path, low_memory=False,
                     usecols=["Arrival_Port", "Arrival_State", "Arrival_Country",
                              "Transit_Type", "Arrival_Date"])
    sa = sa[sa["Arrival_Country"] == "US"].copy()
    sa = sa[sa["Transit_Type"] == "Overseas"]

    sa["year"] = pd.to_numeric(sa["Arrival_Date"].str[:4], errors="coerce")
    sa = sa.dropna(subset=["year"])
    sa["year"] = sa["year"].astype(int)
    sa = sa[(sa["year"] >= year_min) & (sa["year"] <= year_max)]

    # Clean port names
    sa["Arrival_Port"] = (
        sa["Arrival_Port"]
        .str.replace(r"\s*\([^)]+\)", "", regex=True)
    )

    # Load UN_LOCODE crosswalk (same as R script)
    locode_path = RAW / "un_locode_ports.csv"
    if locode_path.exists():
        locode = pd.read_csv(locode_path)
        locode = locode.rename(columns={
            "Subdivision": "Arrival_State",
            "Location": "port_code",
            "Name": "Arrival_Port",
            "Country": "Arrival_Country",
        })
        locode = locode[["Arrival_Port", "Arrival_State", "Arrival_Country", "port_code"]].copy()
        # Clean port names to match NBIC
        locode["Arrival_Port"] = (
            locode["Arrival_Port"]
            .str.replace(r"\s*\([^)]+\)", "", regex=True)
            .str.replace(r",.*", "", regex=True)
        )
        # Manual fixes (same as R script)
        fixes = {
            "Aransas Pass": "Aransas",
            "Hampton Roads Pt": "Hampton Roads",
            "Grays Harbor City": "Grays Harbor",
            "Port Of South Louisiana": "Port of South Louisiana",
            "Loop Terminal": "Loop",
            "Port Bienville": "Bienville",
            "Marina del Rey": "Marina Del Rey",
        }
        for old, new in fixes.items():
            locode.loc[locode["Arrival_Port"] == old, "Arrival_Port"] = new

        sa = sa.merge(locode, on=["Arrival_Port", "Arrival_State", "Arrival_Country"],
                      how="left")
        sa = sa.dropna(subset=["port_code"])
        sa["unlocode"] = sa["Arrival_Country"] + sa["port_code"]
    else:
        # Fallback: use lowercase port name (less reliable)
        print("    WARNING: un_locode_ports.csv not found, using port names as fallback")
        sa["unlocode"] = sa["Arrival_Port"].str.lower().str.strip()

    traffic = (
        sa.groupby(["unlocode", "year"], as_index=False)
        .size()
        .rename(columns={"size": "n_arrivals"})
    )
    traffic["log_arrivals"] = np.log(traffic["n_arrivals"] + 1)

    print(f"    Traffic: {len(traffic):,} port-year pairs, "
          f"{traffic['unlocode'].nunique()} ports")
    return traffic


# ---------------------------------------------------------------------------
# Neighbor countries (D1)
# ---------------------------------------------------------------------------
NEIGHBORS_ISO2 = {
    "AG", "BB", "CU", "DM", "DO", "GD", "HT", "JM", "KN", "LC",
    "TT", "VC", "VE", "PA", "BZ", "HN", "NI", "CR", "MX", "BS",
    "KY", "TC", "VG", "VI", "PR", "AI", "MS", "GP", "MQ", "BL",
    "MF", "AW", "CW", "BQ", "SX", "GF", "CO",
}

PORT_COL = "unlocode"


# ============================= OUTPUT 1: D1 ===============================
def build_d1():
    print("=" * 70)
    print("Building D1_data.csv (from R outputs)")
    print("=" * 70)

    # 1. Load R outputs
    us = pd.read_csv(PROCESSED / "D1_US_BDD.csv", low_memory=False)
    nonus = pd.read_csv(PROCESSED / "D1_noUS_BDD.csv", low_memory=False)
    print(f"  D1_US_BDD:   {len(us):,} rows, {us['unlocode'].nunique()} ports")
    print(f"  D1_noUS_BDD: {len(nonus):,} rows, {nonus['unlocode'].nunique()} ports")

    # 2. Harmonize columns before stacking
    #    US has BWE (single col), noUS has BWE_exchange + BWE_discharge
    us["bwe"] = us["BWE"]  # already in millions MT
    nonus["bwe"] = nonus["BWE_exchange"] + nonus.get("BWE_discharge", 0)

    # Drop R-specific columns
    us = us.drop(columns=["BWE", "n_events"], errors="ignore")
    nonus = nonus.drop(columns=["BWE_exchange", "BWE_discharge", "n_events"],
                       errors="ignore")

    # Rename port coordinates for consistency
    for d in [us, nonus]:
        if "port_lat" not in d.columns and "latitude_port" in d.columns:
            d.rename(columns={"latitude_port": "port_lat",
                              "longitude_port": "port_lon"}, inplace=True)

    # 3. Stack US + non-US
    df = pd.concat([us, nonus], ignore_index=True)
    print(f"  Combined: {len(df):,} rows, {df['unlocode'].nunique()} ports, "
          f"{df['species'].nunique()} species")

    # Drop unnamed columns
    drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols, errors="ignore")

    # 4. Numeric coercion
    for c in ["occurence", "mean_sst", "mean_bathymetry", "bwe"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 5. BWE transforms
    bwe_mt = df["bwe"] * 1_000_000  # back to MT for log transform
    df["log_bwe"] = np.log(bwe_mt + 1)
    print(f"    BWE: mean={df['bwe'].mean():.4f} M MT")

    # 6. Policy dummy
    df["policy"] = (df["year"] > 2011).astype(int)

    # 7. Country codes and neighbor flag
    if "iso2" not in df.columns and "iso3" in df.columns:
        from functools import lru_cache
        try:
            import pycountry
            @lru_cache(maxsize=300)
            def iso3_to_iso2(c):
                try: return pycountry.countries.get(alpha_3=c).alpha_2
                except: return c[:2] if c else None
            df["iso2"] = df["iso3"].map(iso3_to_iso2)
        except ImportError:
            df["iso2"] = df["unlocode"].str[:2]

    if "iso2" not in df.columns:
        df["iso2"] = df["unlocode"].str[:2]

    df["keep_flag"] = df["iso2"].isin(NEIGHBORS_ISO2).astype(int)
    df["port_country"] = np.where(df["iso2"] == "US", "US", df["iso2"])
    print(f"    US rows: {(df['port_country'] == 'US').sum():,}")
    print(f"    Neighbor rows: {df['keep_flag'].sum():,}")

    # 8. First detect
    df = add_first_detect(df, port_col=PORT_COL)
    print(f"    First detections: {df['first_detect'].sum():,}")

    # 9. New arrivals
    df = add_new_arrivals(df, port_col=PORT_COL)
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 10. Richness
    df = add_richness(df, port_col=PORT_COL)
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, f"BUG: {len(bad)} rows have new_arrivals > richness."

    # 11. Shannon
    df = add_shannon(df, port_col=PORT_COL, year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 12. Survey effort (GBIF)
    survey_df = build_survey_effort(df, port_col=PORT_COL,
                                   lat_col="port_lat", lon_col="port_lon")
    df = df.merge(survey_df, on=[PORT_COL, "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 13. NBIC vessel traffic (US ports only)
    traffic = _build_nbic_traffic(2005, 2015)
    df = df.merge(traffic, on=["unlocode", "year"], how="left")
    df["n_arrivals"] = df["n_arrivals"].fillna(0)
    df["log_arrivals"] = df["log_arrivals"].fillna(0)
    us_mask = df["port_country"] == "US"
    n_matched = us_mask.sum() - df.loc[us_mask, "n_arrivals"].eq(0).sum()
    print(f"    NBIC traffic merge: {n_matched:,}/{us_mask.sum():,} US rows matched")

    # 14. Keep columns
    keep = [
        "unlocode", "year", "species", "port_country", "iso2",
        "occurence", "bwe", "log_bwe", "mean_sst", "mean_bathymetry",
        "policy", "keep_flag", "first_detect", "new_arrivals", "richness",
        "shannon", "port_lat", "port_lon", "n_arrivals", "log_arrivals",
        "survey", "log_survey",
    ]
    df = df[[c for c in keep if c in df.columns]]

    # 16. Save
    out_path = PROCESSED / "D1_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# ==================== OUTPUT 1b: D1 BALANCED (WITH ZEROS) =================

def build_d1_balanced():
    """Build a balanced D1 panel with zeros for Panel A robustness."""
    print("=" * 70)
    print("Building D1_data_balanced.csv (balanced panel with zeros)")
    print("=" * 70)

    path = PROCESSED / "D1_data.csv"
    df = pd.read_csv(path, low_memory=False)
    # Numeric coercion for non-string columns only
    numeric_cols = ["year", "occurence", "bwe", "log_bwe", "mean_sst",
                    "mean_bathymetry", "policy", "keep_flag",
                    "first_detect", "new_arrivals", "richness", "shannon",
                    "port_lat", "port_lon", "n_arrivals", "log_arrivals",
                    "survey", "log_survey"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[(df["year"] >= 2007) & (df["year"] <= 2015)].copy()
    print(f"  Loaded D1_data.csv, 2007-2015: {len(df):,} rows")
    print(f"  Unique ports: {df['unlocode'].nunique()}")
    print(f"  Unique species: {df['species'].nunique()}")

    # Port-year reference table
    py = df.groupby(["unlocode", "year"]).agg(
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
        iso2=("iso2", "first"),
        keep_flag=("keep_flag", "first"),
    ).reset_index()

    port_coords = (
        df.groupby("unlocode")
        .agg(port_lat=("port_lat", "first"), port_lon=("port_lon", "first"))
        .reset_index()
    )

    # Full cross-product
    port_species = (
        df.groupby("unlocode")["species"]
        .apply(lambda x: x.unique().tolist())
        .reset_index()
        .rename(columns={"species": "sp_list"})
    )
    port_years = df[["unlocode", "year"]].drop_duplicates()

    chunks = []
    for _, row in port_species.iterrows():
        port = row["unlocode"]
        sp_arr = row["sp_list"]
        yrs = port_years.loc[port_years["unlocode"] == port, "year"].values
        idx = pd.MultiIndex.from_product(
            [sp_arr, yrs], names=["species", "year"]
        )
        chunk = pd.DataFrame(index=idx).reset_index()
        chunk["unlocode"] = port
        chunks.append(chunk)

    full_index = pd.concat(chunks, ignore_index=True)
    print(f"  Full cross-product: {len(full_index):,} rows")

    obs_cols = ["unlocode", "year", "species",
                "occurence", "mean_sst", "mean_bathymetry", "first_detect"]
    obs = df[obs_cols].copy()

    balanced = full_index.merge(
        obs, on=["unlocode", "year", "species"], how="left"
    )
    n_zeros = balanced["occurence"].isna().sum()
    balanced["occurence"] = balanced["occurence"].fillna(0).astype(int)
    balanced["first_detect"] = balanced["first_detect"].fillna(0).astype(int)
    print(f"  Zero rows added: {n_zeros:,} ({100 * n_zeros / len(balanced):.1f}%)")

    balanced = balanced.merge(py, on=["unlocode", "year"], how="left")
    balanced["mean_sst"] = balanced["mean_sst"].fillna(balanced["mean_sst_py"])
    balanced["mean_bathymetry"] = balanced["mean_bathymetry"].fillna(
        balanced["mean_bathymetry_py"])
    balanced.drop(columns=["mean_sst_py", "mean_bathymetry_py"], inplace=True)
    balanced = balanced.merge(port_coords, on="unlocode", how="left")

    keep = [
        "unlocode", "year", "species", "port_country", "iso2",
        "occurence", "bwe", "log_bwe", "mean_sst", "mean_bathymetry",
        "policy", "keep_flag", "first_detect", "new_arrivals",
        "richness", "shannon", "port_lat", "port_lon", "n_arrivals",
        "log_arrivals", "survey", "log_survey",
    ]
    balanced = balanced[[c for c in keep if c in balanced.columns]]

    out_path = PROCESSED / "D1_data_balanced.csv"
    balanced.to_csv(out_path, index=False)

    n_z = (balanced["occurence"] == 0).sum()
    n_pos = (balanced["occurence"] > 0).sum()
    print(f"  Saved {out_path}")
    print(f"  Total: {len(balanced):,}  |  Positive: {n_pos:,}  |  Zeros: {n_z:,}")
    print()
    return balanced


# ============================ OUTPUT 2: D2 US =============================

def build_d2_us():
    """Build D2 US dataset from R output D2_US_BDD.csv."""
    print("=" * 70)
    print("Building D2_US_data.csv (from R output)")
    print("=" * 70)

    # 1. Load R output
    df = pd.read_csv(PROCESSED / "D2_US_BDD.csv", low_memory=False)
    print(f"  D2_US_BDD: {len(df):,} rows, {df['unlocode'].nunique()} ports")

    # Drop unnamed columns
    drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Rename port coordinates
    if "port_lat" not in df.columns and "latitude_port" in df.columns:
        df.rename(columns={"latitude_port": "port_lat",
                           "longitude_port": "port_lon"}, inplace=True)

    # 2. Numeric coercion
    for c in ["occurence", "mean_sst", "mean_bathymetry", "share_BW_treated"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 3. BWE: D2 US uses share_BW_treated from R (volume ratio)
    #    Keep as treatment variable; also create bwe = 0 placeholder
    #    for compatibility with estimation scripts expecting bwe column.
    if "share_BW_treated" in df.columns:
        df["share_treated"] = df["share_BW_treated"].fillna(0)
    df["bwe"] = df.get("share_treated", 0)
    df["log_bwe"] = np.log(df["bwe"] * 1_000_000 + 1) if "BWE" in df.columns else 0

    # 4. First detect on FULL time range (before year filter if needed)
    df = add_first_detect(df, port_col=PORT_COL)
    print(f"    First detections: {df['first_detect'].sum():,}")

    # 5. New arrivals
    df = add_new_arrivals(df, port_col=PORT_COL)
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 6. Richness
    df = add_richness(df, port_col=PORT_COL)
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, f"BUG: {len(bad)} rows have new_arrivals > richness."

    # 7. Shannon
    df = add_shannon(df, port_col=PORT_COL, year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 8. Survey effort (GBIF)
    survey_df = build_survey_effort(df, port_col=PORT_COL,
                                   lat_col="port_lat", lon_col="port_lon")
    df = df.merge(survey_df, on=[PORT_COL, "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 9. NBIC vessel traffic
    traffic = _build_nbic_traffic(2015, 2019)
    df = df.merge(traffic, on=["unlocode", "year"], how="left")
    df["n_arrivals"] = df["n_arrivals"].fillna(0)
    df["log_arrivals"] = df["log_arrivals"].fillna(0)
    print(f"    NBIC traffic merge: {(df['n_arrivals'] > 0).sum():,}/{len(df):,} matched")

    # 10. Keep columns
    keep = [
        "unlocode", "year", "species",
        "occurence", "bwe", "log_bwe", "share_treated",
        "mean_sst", "mean_bathymetry",
        "first_detect", "new_arrivals", "richness",
        "shannon", "port_lat", "port_lon", "n_arrivals", "log_arrivals",
        "survey", "log_survey",
    ]
    df = df[[c for c in keep if c in df.columns]]

    out_path = PROCESSED / "D2_US_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# =========================== OUTPUT 3: D2 noUS ============================
def build_d2_nous():
    """Build D2 non-US dataset from R output + Bartik from Lloyd's."""
    print("=" * 70)
    print("Building D2_noUS_data.csv (from R output + Bartik)")
    print("=" * 70)

    # 1. Load R output
    df = pd.read_csv(PROCESSED / "D2_noUS_BDD.csv", low_memory=False)
    print(f"  D2_noUS_BDD: {len(df):,} rows, {df['unlocode'].nunique()} ports")

    # Drop unnamed columns
    drop_cols = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Rename port coordinates
    if "port_lat" not in df.columns and "latitude_port" in df.columns:
        df.rename(columns={"latitude_port": "port_lat",
                           "longitude_port": "port_lon"}, inplace=True)

    # 2. Numeric coercion
    for c in ["occurence", "mean_sst", "mean_bathymetry", "share_BWTS_ships"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 3. Treatment variable: nb_bwts from share_BWTS_ships
    #    R computes share; estimation scripts expect nb_bwts (count) or share_bwts
    df["share_bwts"] = df["share_BWTS_ships"].fillna(0)

    # 3b. Derive iso3 from iso2 (needed by 4_estim_D2.py for neighbor filtering)
    if "iso3" not in df.columns and "iso2" in df.columns:
        try:
            import pycountry
            _iso2_to_3 = {c.alpha_2: c.alpha_3 for c in pycountry.countries}
            df["iso3"] = df["iso2"].map(_iso2_to_3)
        except ImportError:
            # Fallback: derive from unlocode prefix
            from functools import lru_cache
            @lru_cache(maxsize=300)
            def _iso2_to_iso3(c):
                # Common mappings for countries in the dataset
                _MAP = {"US": "USA", "GB": "GBR", "FR": "FRA", "DE": "DEU",
                        "JP": "JPN", "KR": "KOR", "CN": "CHN", "BR": "BRA",
                        "MX": "MEX", "CA": "CAN", "AU": "AUS", "NZ": "NZL",
                        "IN": "IND", "IT": "ITA", "ES": "ESP", "NL": "NLD",
                        "SE": "SWE", "NO": "NOR", "DK": "DNK", "FI": "FIN",
                        "PT": "POR", "GR": "GRC", "TR": "TUR", "RU": "RUS",
                        "ZA": "ZAF", "EG": "EGY", "NG": "NGA", "KE": "KEN",
                        "CL": "CHL", "AR": "ARG", "CO": "COL", "VE": "VEN",
                        "PA": "PAN", "CU": "CUB", "JM": "JAM", "TT": "TTO",
                        "DO": "DOM", "BS": "BHS", "HT": "HTI", "CR": "CRI",
                        "HN": "HND", "NI": "NIC", "BZ": "BLZ", "SV": "SLV",
                        "GT": "GTM", "PE": "PER", "EC": "ECU", "UY": "URY",
                        "PH": "PHL", "TH": "THA", "VN": "VNM", "ID": "IDN",
                        "MY": "MYS", "SG": "SGP", "AE": "ARE", "SA": "SAU",
                        "IL": "ISR", "IE": "IRL", "BE": "BEL", "PL": "POL",
                        "HR": "HRV", "RO": "ROU", "BG": "BGR", "CY": "CYP",
                        "MT": "MLT", "EE": "EST", "LV": "LVA", "LT": "LTU"}
                return _MAP.get(c, c)
            df["iso3"] = df["iso2"].map(_iso2_to_iso3)

    # 4. First detect
    df = add_first_detect(df, port_col=PORT_COL)
    print(f"    First detections: {df['first_detect'].sum():,}")

    # 5. New arrivals
    df = add_new_arrivals(df, port_col=PORT_COL)
    print(f"    New arrivals computed (mean={df['new_arrivals'].mean():.1f})")

    # 6. Richness
    df = add_richness(df, port_col=PORT_COL)
    print(f"    Richness computed (mean={df['richness'].mean():.1f})")

    # Validate
    bad = df.loc[df["new_arrivals"] > df["richness"]]
    assert len(bad) == 0, f"BUG: {len(bad)} rows have new_arrivals > richness."

    # 7. Shannon
    df = add_shannon(df, port_col=PORT_COL, year_col="year",
                     species_col="species", occ_col="occurence")
    print(f"    Shannon computed (mean={df['shannon'].mean():.4f})")

    # 8. Survey effort (GBIF)
    survey_df = build_survey_effort(df, port_col=PORT_COL,
                                   lat_col="port_lat", lon_col="port_lon")
    df = df.merge(survey_df, on=[PORT_COL, "year"], how="left")
    df["survey"] = df["survey"].fillna(0).astype(int)
    df["log_survey"] = np.log(df["survey"] + 1)
    print(f"    Survey effort merged (mean={df['survey'].mean():.1f})")

    # 9. Bartik instrument (needs Lloyd's + NBIC registry)
    print("  Building Bartik instrument from Lloyd's ...")
    lloyds_path = RAW / "lloyds_vessel_movements.csv"
    if lloyds_path.exists():
        lloyds = pd.read_csv(lloyds_path, low_memory=False)
        lloyds = lloyds[["port_code_i", "port_code_j", "year", "imo", "iso3_i"]].copy()
        lloyds = lloyds[(lloyds["year"] >= 2015) & (lloyds["year"] <= 2019)]
        lloyds = lloyds[lloyds["iso3_i"] == "USA"]
        print(f"    Lloyd's after filter (2015-2019, USA origin): {len(lloyds):,}")

        # BWTS registry
        treat_path = RAW / "ship_bwts_installations.csv"
        treat = pd.read_csv(treat_path, low_memory=False)
        treat = treat.loc[treat["treatment_implementation"] == 1].copy()
        treat["IMO_Number"] = treat["IMO_Number"].dropna().astype(int)
        treat["Arrival_Date"] = pd.to_datetime(treat["Arrival_Date"], errors="coerce")
        year_first_bwts = (
            treat.groupby("IMO_Number")["Arrival_Date"]
            .min().dt.year
            .reset_index(name="year_first_bwts")
        )

        # Flag BWTS
        lloyds = lloyds.merge(
            year_first_bwts.rename(columns={"IMO_Number": "imo"}),
            on="imo", how="left",
        )
        lloyds["is_bwts"] = (
            lloyds["year_first_bwts"].notna()
            & (lloyds["year"] >= lloyds["year_first_bwts"])
        ).astype(int)

        # nb_bwts + n_arrivals_us
        bwts_agg = (
            lloyds.groupby(["port_code_j", "year"])
            .agg(nb_bwts=("is_bwts", "sum"), n_arrivals_us=("imo", "size"))
            .reset_index()
            .rename(columns={"port_code_j": "unlocode"})
        )
        bwts_agg["share_bwts_lloyd"] = bwts_agg["nb_bwts"] / bwts_agg["n_arrivals_us"]

        # Bartik shock: BWTS rate by US departure port x year
        us_port_rate = (
            lloyds.groupby(["port_code_i", "year"])
            .agg(bwts_sum=("is_bwts", "sum"), vessel_count=("imo", "size"))
            .reset_index()
        )
        us_port_rate["bwts_rate_kt"] = us_port_rate["bwts_sum"] / us_port_rate["vessel_count"]

        # Bartik share: baseline (2015) connectivity
        baseline = lloyds[lloyds["year"] == 2015].copy()
        share_jk = (
            baseline.groupby(["port_code_j", "port_code_i"])
            .size().reset_index(name="n_routes_2015")
        )
        total_j = share_jk.groupby("port_code_j")["n_routes_2015"].sum().reset_index(name="total_routes_2015")
        share_jk = share_jk.merge(total_j, on="port_code_j")
        share_jk["share_jk"] = share_jk["n_routes_2015"] / share_jk["total_routes_2015"]

        bartik = share_jk[["port_code_j", "port_code_i", "share_jk"]].merge(
            us_port_rate[["port_code_i", "year", "bwts_rate_kt"]],
            on="port_code_i", how="inner",
        )
        bartik["weighted_rate"] = bartik["share_jk"] * bartik["bwts_rate_kt"]
        bartik_agg = (
            bartik.groupby(["port_code_j", "year"])["weighted_rate"]
            .sum().reset_index(name="bartik")
            .rename(columns={"port_code_j": "unlocode"})
        )

        # Merge Bartik + nb_bwts onto bwts_agg
        bwts_agg = bwts_agg.merge(bartik_agg, on=["unlocode", "year"], how="left")
        bwts_agg["bartik"] = bwts_agg["bartik"].fillna(0.0)

        # Merge onto main data
        df = df.merge(bwts_agg[["unlocode", "year", "nb_bwts", "n_arrivals_us", "bartik"]],
                      on=["unlocode", "year"], how="left")
        df["nb_bwts"] = df["nb_bwts"].fillna(0).astype(int)
        df["n_arrivals_us"] = df["n_arrivals_us"].fillna(0).astype(int)
        df["bartik"] = df["bartik"].fillna(0.0)
        print(f"    Bartik + nb_bwts merged: {(df['nb_bwts'] > 0).sum():,} rows with nb_bwts > 0")
    else:
        print("    WARNING: lloyds_vessel_movements.csv not found, skipping Bartik")
        df["nb_bwts"] = 0
        df["n_arrivals_us"] = 0
        df["bartik"] = 0.0

    # 10. Keep columns
    keep = [
        "unlocode", "year", "species", "iso3", "occurence",
        "mean_sst", "mean_bathymetry", "nb_bwts", "n_arrivals_us",
        "share_bwts", "bartik",
        "first_detect", "new_arrivals", "richness",
        "shannon", "port_lat", "port_lon",
        "survey", "log_survey",
    ]
    df = df[[c for c in keep if c in df.columns]]

    out_path = PROCESSED / "D2_noUS_data.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows, {len(df.columns)} cols)")
    print()
    return df


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("Invasive Species Data Preparation (from R outputs)")
    print("=" * 70)
    print(f"  ROOT:      {ROOT}")
    print(f"  RAW:       {RAW}")
    print(f"  PROCESSED: {PROCESSED}")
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
