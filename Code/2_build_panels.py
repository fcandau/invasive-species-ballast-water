"""
2_build_panels.py
=================
Build coastal segments, run Lagrangian particle simulation, and construct
the unified 2007-2019 estimation panel.

NO ESTIMATION — this script only builds data. Estimation is in 3_estimate.py.

Inputs:
  Data/Raw/nbic_tank_level_ballast.csv   — BWE events with lat/lon/date/volume
  Data/Processed/IS_region_total.csv     — IAS occurrences (from step 0)
  Data/Raw/World_EEZ_v12_20231025_gpkg/eez_v12.gpkg — EEZ boundaries (VLIZ v12)
  Data/Raw/ne_10m_admin_0_countries/     — Natural Earth 10m country polygons (for US buffer)
  Data/Raw/world_port_index.shp          — Port locations

Downloads (one-time):
  Data/Raw/ne_coastline/ne_10m_coastline.shp  — Natural Earth 1:10m coastline
      Source: https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip
  Data/Raw/HYCOM/hycom_caribbean_clim.nc      — HYCOM GLBu0.08 monthly climatology
      Source: https://tds.hycom.org/thredds/dodsC/GLBu0.08/expt_19.1 (OpenDAP)

Outputs:
  Data/Processed/coastal_segments.gpkg        — Segment polygons
  Data/Processed/D1_segment_IAS.csv           — IAS at segment-species-year
  Data/Processed/D1_segment_monitoring.csv    — All OBIS monitoring per segment-year
  Data/Processed/D1_segment_BWE.csv           — Treatment at segment-year
  Data/Processed/D1_unified_segment_data.csv  — Merged estimation panel (2007-2019, conditional)
  Data/Processed/D1_segment_balanced.csv      — Balanced panel with monitoring exposure
  Data/Processed/particle_finals.npz          — Cached particle positions (DO NOT DELETE)

Usage:
  python 2_build_panels.py
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, LineString, MultiLineString, box
from shapely.ops import unary_union, split, nearest_points
import shapely
from pathlib import Path
import zipfile
import requests
import xarray as xr
import warnings
import time
import gc
from lagrangian_utils import load_current_field, advect_particles

warnings.filterwarnings("ignore", message=".*CRS.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
HYCOM_DIR = RAW / "HYCOM"
NE_DIR    = RAW / "ne_coastline"
EEZ_PATH  = RAW / "World_EEZ_v12_20231025_gpkg" / "eez_v12.gpkg"
NE_COUNTRIES = RAW / "ne_10m_admin_0_countries"  # Natural Earth 10m country polygons
EEZ_ISO_COL = "ISO_TER1"  # Column name for ISO3 codes in EEZ v12

for d in [HYCOM_DIR, NE_DIR, PROCESSED]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Caribbean + Pacific Central America bounding box
BBOX_LAT = (0, 35)
BBOX_LON = (-120, -55)
BBOX_GEOM = box(BBOX_LON[0], BBOX_LAT[0], BBOX_LON[1], BBOX_LAT[1])

# D1 neighbor countries (ISO3) — 39 Caribbean + Pacific Central American EEZ territories
# NOTE: PRI (Puerto Rico) and VIR (US Virgin Islands) are US territories subject
# to the same BWMA regulation as mainland US. They are included here because their
# EEZ codes differ from "USA" in the VLIZ Marine Regions data (ISO_TER1 = "PRI"/"VIR"),
# and they receive BWE drift from passing vessels. Their inclusion is a conservative
# choice: if regulation protects their coastlines (as it should for US territories),
# including them biases AGAINST finding an externality. A robustness check excluding
# PRI/VIR is warranted.
NEIGHBOR_ISO3 = {
    # Original 28 Caribbean (includes PRI and VIR — see note above)
    "ATG", "ABW", "BHS", "BRB", "BLZ", "VGB", "CYM", "COL", "CRI",
    "CUB", "DMA", "DOM", "GRD", "HTI", "HND", "JAM", "MEX", "MSR",
    "NIC", "PAN", "PRI", "LCA", "SXM", "KNA", "TTO", "TCA", "VIR", "VEN",
    # French/Dutch territories + Central American mainland
    "AIA", "BES", "BLM", "CUW", "GLP", "GTM", "MAF", "MTQ", "VCT",
    # Pacific additions
    "SLV", "ECU",
}

# Segment parameters (can be overridden via command line: python 6a_... --segment-km 25)
import sys
SEGMENT_KM     = 25     # arc length per segment (paper default)
BUFFER_KM      = 100    # seaward buffer width
UTM_CRS        = "EPSG:32617"  # UTM zone 17N (central Caribbean)
if "--segment-km" in sys.argv:
    SEGMENT_KM = int(sys.argv[sys.argv.index("--segment-km") + 1])

# Particle tracking parameters
N_PARTICLES       = 100
PERTURBATION_DEG  = 0.1
DT_HOURS          = 6
DURATION_DAYS     = 60
K_H               = 50       # horizontal eddy diffusivity (m²/s), Caribbean mesoscale

# Command-line overrides for sensitivity analysis
if "--advection-days" in sys.argv:
    DURATION_DAYS = int(sys.argv[sys.argv.index("--advection-days") + 1])
if "--diffusion-kh" in sys.argv:
    K_H = float(sys.argv[sys.argv.index("--diffusion-kh") + 1])
BATCH_SIZE        = 5000

# Spatial filtering thresholds (named constants — see Bug review 2026-04-16)
COASTAL_BATHY_M   = 200      # max bathymetry (m) for "coastal" IAS/OBIS records
PORT_BUFFER_M     = 30_000   # buffer around ports when constructing port_buffer
US_LAND_BUFFER_M  = 30_000   # buffer around US land for the Strategy-B exclusion
SJOIN_MAX_DEG     = 1.0      # sjoin_nearest max distance (degrees, ~111km @ equator)
NAIVE_BWE_KM      = 300      # radius for the naive (non-Lagrangian) BWE comparator

# Year range for the unified 2007-2019 panel
YEAR_MIN = 2007
YEAR_MAX = 2019


# ---------------------------------------------------------------------------
# country_basin helper
# ---------------------------------------------------------------------------
# Seven countries have coastlines in two ocean basins separated by land
# (Pacific vs Atlantic/Caribbean/Gulf). For these, shocks are physically
# uncorrelated across basins: ocean currents do not cross the isthmus, species
# pools differ by biogeographic realm, and hurricanes do not jump land bridges.
# The clustering-at-country rule conflates two independent sub-units for these
# countries; clustering at country x basin is the correct refinement.
#
# Cutoffs below are hand-tuned from segment centroids. Single-coast countries
# keep country_basin == iso3.
_TWO_COAST = {"MEX", "GTM", "HND", "NIC", "CRI", "PAN", "COL"}


def country_basin_from_iso3_latlon(iso3, lat, lon):
    """Scalar helper. Returns iso3 for single-coast countries; iso3_PAC or
    iso3_CAR (iso3_ATL for Mexico) for the seven two-coast countries."""
    if pd.isna(iso3):
        return iso3
    if iso3 not in _TWO_COAST:
        return iso3
    if iso3 == "MEX":
        return "MEX_PAC" if (not pd.isna(lon) and lon < -94)   else "MEX_ATL"
    if iso3 == "GTM":
        return "GTM_PAC" if (not pd.isna(lat) and lat <  15)   else "GTM_CAR"
    if iso3 == "HND":
        return "HND_PAC" if (not pd.isna(lat) and lat <  14)   else "HND_CAR"
    if iso3 == "NIC":
        return "NIC_PAC" if (not pd.isna(lon) and lon < -85)   else "NIC_CAR"
    if iso3 == "CRI":
        if pd.isna(lon) or pd.isna(lat): return "CRI_CAR"
        pacific = (lon < -84) or (lat < 9 and lon < -83)
        return "CRI_PAC" if pacific else "CRI_CAR"
    if iso3 == "PAN":
        return "PAN_PAC" if (not pd.isna(lat) and lat <  9.1) else "PAN_CAR"
    if iso3 == "COL":
        return "COL_PAC" if (not pd.isna(lat) and lat <  8)   else "COL_CAR"
    return iso3


def assign_country_basin(df, iso3_col="iso3",
                          lat_col="centroid_lat", lon_col="centroid_lon"):
    """Vectorized wrapper: add `country_basin` column to a DataFrame."""
    df = df.copy()
    df["country_basin"] = [
        country_basin_from_iso3_latlon(i, la, lo)
        for i, la, lo in zip(df[iso3_col], df[lat_col], df[lon_col])
    ]
    return df


# ############################################################################
#  STEP 0 — DOWNLOADS
# ############################################################################

def download_natural_earth():
    """Download Natural Earth 1:10m coastline if not present."""
    shp = NE_DIR / "ne_10m_coastline.shp"
    if shp.exists():
        print(f"  Natural Earth coastline already present: {shp}")
        return shp

    url = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip"
    zip_path = NE_DIR / "ne_10m_coastline.zip"
    print(f"  Downloading Natural Earth coastline...")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)
    print(f"  Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(NE_DIR)
    zip_path.unlink()
    print(f"  Saved to {NE_DIR}")
    return shp


def download_ocean_currents():
    """Download HYCOM monthly climatology for Caribbean via OpenDAP.

    Uses HYCOM GLBu0.08 expt_19.1. We subsample every 4th grid point
    (~0.32 degree) and compute monthly climatology.
    """
    nc_path = HYCOM_DIR / "hycom_caribbean_clim.nc"
    if nc_path.exists():
        print(f"  HYCOM climatology already present: {nc_path}")
        return nc_path

    print(f"  Downloading HYCOM surface currents via OpenDAP...")
    print(f"  Subsetting to Caribbean, surface (depth=0), monthly snapshots...")
    print(f"  This may take 5-10 minutes...")

    # HYCOM expt_19.1: 3-hourly from ~1995 to 2012
    # We take the 1st of each month at 00:00 as monthly snapshots
    hycom_url = "https://tds.hycom.org/thredds/dodsC/GLBu0.08/expt_19.1"

    ds = xr.open_dataset(hycom_url, engine="netcdf4", decode_times=False)

    # Subset spatially: Caribbean bbox, surface only, subsample every 4 points
    lat_idx = (ds.lat.values >= BBOX_LAT[0]) & (ds.lat.values <= BBOX_LAT[1])
    lon_idx = (ds.lon.values >= BBOX_LON[0]) & (ds.lon.values <= BBOX_LON[1])

    lat_slice = slice(np.where(lat_idx)[0][0], np.where(lat_idx)[0][-1] + 1, 4)
    lon_slice = slice(np.where(lon_idx)[0][0], np.where(lon_idx)[0][-1] + 1, 4)

    # Time: HYCOM uses "hours since analysis" — we need to figure out the base
    # Take one snapshot per month: pick every ~240th timestep (3-hourly × 30 days)
    # Simpler: just take 12 evenly spaced snapshots per year for years 2007-2012
    n_times = len(ds.time)
    # Take ~72 snapshots (12 months × 6 years) evenly spread through the data
    # First, estimate the time range: 6325 timesteps at 3-hourly = ~2.2 years?
    # Actually, the time values are hours. Let's check span.
    t_vals = ds.time.values
    t_span_hours = t_vals[-1] - t_vals[0]
    t_span_years = t_span_hours / (365.25 * 24)
    print(f"  HYCOM time span: {t_span_years:.1f} years, {n_times} steps")

    # Take 120 evenly spaced snapshots (12 per year × ~10 years)
    n_samples = min(120, n_times)
    time_indices = np.linspace(0, n_times - 1, n_samples, dtype=int)

    print(f"  Downloading {n_samples} snapshots, "
          f"{np.sum(lat_idx)//4} lats × {np.sum(lon_idx)//4} lons...")

    # Download in chunks to avoid timeout
    u_all = []
    v_all = []
    chunk_size = 12
    for i in range(0, len(time_indices), chunk_size):
        chunk_idx = time_indices[i:i+chunk_size]
        u_chunk = ds["water_u"].isel(time=chunk_idx, depth=0,
                                      lat=lat_slice, lon=lon_slice).values
        v_chunk = ds["water_v"].isel(time=chunk_idx, depth=0,
                                      lat=lat_slice, lon=lon_slice).values
        u_all.append(u_chunk)
        v_all.append(v_chunk)
        print(f"    Downloaded {min(i+chunk_size, len(time_indices))}/{len(time_indices)} snapshots")

    u_data = np.concatenate(u_all, axis=0)  # (n_samples, lat, lon)
    v_data = np.concatenate(v_all, axis=0)

    lats = ds.lat.values[lat_slice]
    lons = ds.lon.values[lon_slice]
    ds.close()

    # Decode actual calendar months from HYCOM time axis
    # HYCOM expt_19.1 uses "hours since 2000-01-01 00:00:00"
    time_unit_str = ds.time.attrs.get("units", "hours since 2000-01-01 00:00:00")
    # Extract reference date from units string
    ref_str = time_unit_str.split("since")[-1].strip().split()[0]
    ref_date = pd.Timestamp(ref_str)
    snapshot_times = t_vals[time_indices]
    snapshot_dates = pd.to_datetime(ref_date) + pd.to_timedelta(snapshot_times, unit="h")
    months = np.array([d.month for d in snapshot_dates])
    print(f"  Snapshot date range: {snapshot_dates[0].date()} to {snapshot_dates[-1].date()}")
    print(f"  Month distribution: {dict(zip(*np.unique(months, return_counts=True)))}")

    u_clim = np.zeros((12, len(lats), len(lons)))
    v_clim = np.zeros((12, len(lats), len(lons)))
    for m in range(1, 13):
        mask = months == m
        u_clim[m-1] = np.nanmean(u_data[mask], axis=0)
        v_clim[m-1] = np.nanmean(v_data[mask], axis=0)

    # Save as NetCDF
    clim_ds = xr.Dataset(
        {
            "u": (["month", "latitude", "longitude"], u_clim),
            "v": (["month", "latitude", "longitude"], v_clim),
        },
        coords={
            "month": np.arange(1, 13),
            "latitude": lats,
            "longitude": lons,
        },
    )
    clim_ds.to_netcdf(nc_path)
    print(f"  Saved climatology to {nc_path}")
    print(f"  Grid: {len(lats)} lats × {len(lons)} lons, 12 months")

    return nc_path


# ############################################################################
#  STEP 1 — BUILD COASTAL SEGMENTS
# ############################################################################

def _split_line_by_distance(line, distance_m):
    """Split a LineString into sub-segments of approximately `distance_m` meters."""
    if line.is_empty or line.length < distance_m:
        return [line] if not line.is_empty else []

    segments = []
    current_pos = 0.0
    total_length = line.length
    while current_pos < total_length:
        end_pos = min(current_pos + distance_m, total_length)
        seg = shapely.ops.substring(line, current_pos, end_pos)
        if not seg.is_empty and seg.length > distance_m * 0.1:
            segments.append(seg)
        current_pos = end_pos
    return segments


def build_coastal_segments():
    """Build coastal segments (default 25km) for D1 neighbor countries."""
    print("\n" + "=" * 70)
    print("STEP 1: Building coastal segments")
    print("=" * 70)

    # Load Natural Earth coastline
    ne_shp = NE_DIR / "ne_10m_coastline.shp"
    coast = gpd.read_file(ne_shp)
    print(f"  Natural Earth coastline: {len(coast)} features")

    # Clip to Caribbean bbox
    coast = coast.clip(BBOX_GEOM)
    coast = coast[~coast.is_empty]
    print(f"  After Caribbean clip: {len(coast)} features")

    # Load EEZ and filter to neighbor countries
    eez = gpd.read_file(EEZ_PATH)
    eez_nb = eez[eez[EEZ_ISO_COL].isin(NEIGHBOR_ISO3)].copy()
    eez_nb = eez_nb.to_crs("EPSG:4326")
    print(f"  Neighbor EEZ polygons: {len(eez_nb)}")

    # Fix invalid EEZ geometries before dissolving
    eez_nb["geometry"] = eez_nb.geometry.make_valid()
    eez_dissolved = eez_nb.dissolve(by=EEZ_ISO_COL).reset_index()

    # Clip coastline to neighbor EEZs (keep only coast within neighbor waters)
    # Buffer EEZ slightly (1km) to catch coastline on the boundary
    eez_union = unary_union(eez_nb.geometry.make_valid())
    coast_nb = coast.clip(eez_union.buffer(0.01))  # ~1km buffer in degrees
    coast_nb = coast_nb[~coast_nb.is_empty]
    print(f"  Coastline within neighbor EEZs: {len(coast_nb)} features")

    # Project to UTM for metric operations
    coast_utm = coast_nb.to_crs(UTM_CRS)

    # Merge all coastline into a single MultiLineString, then extract individual lines
    all_lines = []
    for geom in coast_utm.geometry:
        if isinstance(geom, MultiLineString):
            all_lines.extend(geom.geoms)
        elif isinstance(geom, LineString):
            all_lines.append(geom)

    print(f"  Individual coastline arcs: {len(all_lines)}")

    # Split each line into segments of SEGMENT_KM length (default 25km)
    segment_km_m = SEGMENT_KM * 1000
    buffer_m = BUFFER_KM * 1000
    segment_polys = []
    segment_lines = []

    for line in all_lines:
        # Densify: ensure vertices every ~1km for smooth splitting
        line = shapely.segmentize(line, 1000)
        # Split into segments
        sub_segs = _split_line_by_distance(line, segment_km_m)
        for seg in sub_segs:
            # Buffer seaward: create polygon around the arc
            poly = seg.buffer(buffer_m, cap_style="flat")
            if not poly.is_empty:
                segment_polys.append(poly)
                segment_lines.append(seg)

    print(f"  Raw segments created: {len(segment_polys)}")

    # Build GeoDataFrame in UTM
    segments = gpd.GeoDataFrame(
        {"segment_id": range(len(segment_polys))},
        geometry=segment_polys,
        crs=UTM_CRS,
    )

    # Compute centroids in lat/lon for storage
    segments_4326 = segments.to_crs("EPSG:4326")
    centroids_ll = segments_4326.geometry.centroid
    segments_4326["centroid_lat"] = centroids_ll.y
    segments_4326["centroid_lon"] = centroids_ll.x

    # Assign country via spatial join to EEZ (on centroid)
    centroid_gdf = gpd.GeoDataFrame(
        {"segment_id": segments_4326["segment_id"]},
        geometry=centroids_ll,
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(centroid_gdf, eez_dissolved[[EEZ_ISO_COL, "geometry"]],
                       how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    segments_4326["iso3"] = joined[EEZ_ISO_COL].values

    # Segments not in any EEZ: try nearest EEZ
    missing = segments_4326["iso3"].isna()
    if missing.any():
        print(f"  {missing.sum()} segments not inside any EEZ — assigning nearest")
        missing_pts = centroid_gdf.loc[missing]
        nearest_join = gpd.sjoin_nearest(missing_pts, eez_dissolved[[EEZ_ISO_COL, "geometry"]],
                                          how="left")
        nearest_join = nearest_join[~nearest_join.index.duplicated(keep="first")]
        segments_4326.loc[missing, "iso3"] = nearest_join[EEZ_ISO_COL].values

    # Drop segments outside neighbor countries (shouldn't happen after EEZ clip)
    segments_4326 = segments_4326[segments_4326["iso3"].isin(NEIGHBOR_ISO3)].copy()
    segments_4326["segment_id"] = range(len(segments_4326))

    # Clip each segment to its country's EEZ to prevent overlap between islands
    print("  Clipping segments to country EEZs (prevents island overlap)...")
    clipped_geoms = []
    for _, row in segments_4326.iterrows():
        country_eez = eez_dissolved[eez_dissolved[EEZ_ISO_COL] == row["iso3"]]
        if len(country_eez) > 0:
            eez_geom = shapely.make_valid(country_eez.geometry.iloc[0])
            seg_geom = shapely.make_valid(row.geometry)
            try:
                clipped = seg_geom.intersection(eez_geom)
                clipped_geoms.append(clipped if not clipped.is_empty else row.geometry)
            except Exception:
                clipped_geoms.append(row.geometry)
        else:
            clipped_geoms.append(row.geometry)
    segments_4326["geometry"] = clipped_geoms
    # Drop any that became empty after clipping
    segments_4326 = segments_4326[~segments_4326.is_empty].copy()
    segments_4326["segment_id"] = range(len(segments_4326))
    # Recompute centroids after clipping
    centroids_ll = segments_4326.geometry.centroid
    segments_4326["centroid_lat"] = centroids_ll.y
    segments_4326["centroid_lon"] = centroids_ll.x

    # country x basin refinement (two-coast countries split at the isthmus)
    segments_4326 = assign_country_basin(segments_4326)

    # Flag segments near ports
    ports = gpd.read_file(RAW / "world_port_index.shp")
    ports = ports.to_crs("EPSG:4326")
    ports_carib = ports.clip(BBOX_GEOM)
    ports_carib = ports_carib[~ports_carib.is_empty]

    # Buffer ports by 30km (~0.27 degrees) and check intersection
    port_buffer = ports_carib.copy()
    port_buffer = port_buffer.to_crs(UTM_CRS)
    port_buffer["geometry"] = port_buffer.geometry.buffer(PORT_BUFFER_M)
    port_buffer = port_buffer.to_crs("EPSG:4326")

    # Count unique port matches per segment
    port_match = gpd.sjoin(segments_4326[["segment_id", "geometry"]],
                           port_buffer[["geometry"]],
                           how="inner", predicate="intersects")
    port_count = port_match.groupby("segment_id").size().reset_index(name="n_ports_matched")
    segments_4326 = segments_4326.merge(port_count, on="segment_id", how="left")
    segments_4326["n_ports"] = segments_4326["n_ports_matched"].fillna(0).astype(int)
    segments_4326["has_port"] = (segments_4326["n_ports"] > 0).astype(int)
    segments_4326 = segments_4326.drop(columns=["n_ports_matched"], errors="ignore")

    # Compute coastline length per segment (in km)
    seg_utm = segments_4326.to_crs(UTM_CRS)
    # Use the buffered polygon area / buffer width as proxy for coastline length
    # Or just store the segment_km as nominal
    segments_4326["coastline_km"] = SEGMENT_KM  # nominal

    # Save
    out_path = PROCESSED / "coastal_segments.gpkg"
    segments_4326.to_file(out_path, driver="GPKG")

    n_total = len(segments_4326)
    n_port = segments_4326["has_port"].sum()
    n_countries = segments_4326["iso3"].nunique()
    print(f"\n  Segments saved: {n_total}")
    print(f"  Countries: {n_countries}")
    print(f"  Segments with ports: {n_port} ({100*n_port/n_total:.0f}%)")
    print(f"  Segments without ports: {n_total - n_port} ({100*(n_total-n_port)/n_total:.0f}%)")
    print(f"  Country distribution:")
    print(segments_4326["iso3"].value_counts().head(15).to_string(header=False))

    return segments_4326


# ############################################################################
#  STEP 2 — ASSIGN IAS OCCURRENCES TO SEGMENTS
# ############################################################################

def assign_ias_to_segments(segments):
    """Spatial join IAS occurrences to coastal segments, aggregate."""
    print("\n" + "=" * 70)
    print("STEP 2: Assigning IAS occurrences to segments")
    print("=" * 70)

    # Load IS_region_total
    isr = pd.read_csv(PROCESSED / "IS_region_total.csv")
    isr = isr[(isr["date_year"] >= YEAR_MIN) & (isr["date_year"] <= YEAR_MAX)]
    isr = isr[(isr["decimalLatitude"] >= BBOX_LAT[0]) &
              (isr["decimalLatitude"] <= BBOX_LAT[1]) &
              (isr["decimalLongitude"] >= BBOX_LON[0]) &
              (isr["decimalLongitude"] <= BBOX_LON[1])]
    print(f"  IAS records in Caribbean ({YEAR_MIN}-{YEAR_MAX}): {len(isr):,}")

    # Filter deep-ocean observations: keep only coastal (bathymetry < 200m)
    # IS_region_total uses positive values = depth below surface
    n_before = len(isr)
    isr = isr[isr["mean_bathymetry"].abs() <= COASTAL_BATHY_M].copy()
    print(f"  After bathymetry filter (<={COASTAL_BATHY_M}m): {len(isr):,} "
          f"({n_before - len(isr):,} deep-ocean records removed)")

    # -----------------------------------------------------------------------
    # EXCLUDE US RECORDS — Strategy B: EEZ + 30km land buffer
    #
    # Two-step filter to remove records on US territory:
    #   Step 1: sjoin("within") with the US EEZ polygon (VLIZ v12) — catches
    #           records in US open-ocean jurisdiction (12-200 NM from coast).
    #   Step 2: sjoin("within") with the US land polygon (Natural Earth 10m)
    #           buffered 30km seaward — catches records in bays, estuaries,
    #           and near-shore areas that fall in gaps between the coastline
    #           and the EEZ inner boundary.
    #
    # WHY THE GAP EXISTS:
    # The VLIZ EEZ polygon starts at the 12 NM territorial sea baseline, not
    # at the coastline. Records in US bays (Tampa FL), estuaries (Cameron LA),
    # and near-shore waters fall INSIDE the 12 NM zone but OUTSIDE the EEZ
    # polygon. Without the buffer, ~27,000 US coastal records survive the
    # EEZ filter and contaminate transit-country segments — especially near
    # the US-Mexico border where the nearest Mexican segment is only ~58km
    # from Laguna Madre TX.
    #
    # WHY 30km BUFFER:
    # The 30km buffer covers the 12 NM (~22km) gap plus a safety margin.
    # It does NOT reach any transit-country territory (closest is Bahamas
    # at ~80km from Florida). The buffer is conservative: it may exclude
    # a few hundred legitimate transit-country records very close to US
    # waters, but this biases AGAINST finding an effect (conservative).
    #
    # *** REJECTED ALTERNATIVES — DO NOT IMPLEMENT ***
    #
    # 1. sjoin_nearest to the full EEZ layer, then exclude ISO_TER1=="USA":
    #    DESTROYED 96% of the sample. The US EEZ boundary is physically
    #    close to many transit-country records in the Gulf of Mexico and
    #    Straits of Florida, so sjoin_nearest assigned them all to the US.
    #    Tested April 2026 — reduced non-US sample from ~64k to ~10k,
    #    removing legitimate transit-country observations.
    #
    # 2. Keep only records inside transit-country EEZ+TS polygons
    #    (Strategy D): Too strict — drops records in open water near
    #    transit segments that are not inside any EEZ. Loses ~3,400 valid
    #    observations compared to Strategy B.
    #
    # 3. sjoin("within") with EEZ only (no buffer): Leaves ~27,000 US
    #    gap records in the sample. These are concentrated in 2007-2008
    #    (US survey campaigns) and cause massive pre-trend spikes in
    #    event studies, invalidating the parallel trends assumption.
    # -----------------------------------------------------------------------
    ias_gdf = gpd.GeoDataFrame(
        isr,
        geometry=gpd.points_from_xy(isr["decimalLongitude"], isr["decimalLatitude"]),
        crs="EPSG:4326",
    )
    # Step 1: Exclude records inside US EEZ polygon
    eez = gpd.read_file(EEZ_PATH)
    us_eez = eez[eez[EEZ_ISO_COL] == "USA"]
    in_us_eez = gpd.sjoin(ias_gdf, us_eez[["geometry"]], how="inner", predicate="within")
    eez_idx = set(in_us_eez.index)
    # Step 2: Exclude records within 30km of US land (catches bay/estuary gaps)
    # Natural Earth 10m has PRI and VIR as separate ISO_A3 entries,
    # so ISO_A3 == "USA" correctly excludes them from this buffer.
    # NOTE: EPSG:3857 distorts distances by ~1/cos(lat). At lat 25 (Florida),
    # the 30,000m buffer is effectively ~27km; at lat 30 (Louisiana), ~26km.
    # Both exceed the 22km (12 NM) territorial sea gap we need to cover.
    if not NE_COUNTRIES.exists():
        raise FileNotFoundError(
            f"Natural Earth 10m countries not found at {NE_COUNTRIES}. "
            f"Download from https://www.naturalearthdata.com/downloads/10m-cultural-vectors/"
        )
    us_land = gpd.read_file(NE_COUNTRIES)
    us_land = us_land[us_land["ISO_A3"] == "USA"]
    us_land_proj = us_land.to_crs("EPSG:3857")
    us_buf = unary_union(us_land_proj.geometry.buffer(US_LAND_BUFFER_M))
    us_buf_gdf = gpd.GeoDataFrame(geometry=[us_buf], crs="EPSG:3857").to_crs("EPSG:4326")
    in_us_buf = gpd.sjoin(ias_gdf, us_buf_gdf[["geometry"]], how="inner", predicate="within")
    buf_idx = set(in_us_buf.index)
    # Combined exclusion
    us_idx = eez_idx | buf_idx
    ias_gdf = ias_gdf[~ias_gdf.index.isin(us_idx)]
    print(f"  After excluding US (EEZ + 30km buffer): {len(ias_gdf):,} "
          f"({len(eez_idx):,} EEZ + {len(buf_idx - eez_idx):,} buffer-only = "
          f"{len(us_idx):,} total removed)")

    # Assign each IAS record to its nearest segment (one-to-one, no double-counting)
    joined = gpd.sjoin_nearest(ias_gdf, segments[["segment_id", "geometry"]],
                                how="inner", max_distance=SJOIN_MAX_DEG)  # ~111km max in degrees
    # Drop duplicates: if an IAS record matched multiple equidistant segments, keep first
    joined = joined[~joined.index.duplicated(keep="first")]
    print(f"  IAS records matched to segments: {len(joined):,} "
          f"({100*len(joined)/len(ias_gdf):.1f}%)")

    # Compute survey effort: distinct (lat,lon) per segment-year
    survey = (
        joined.groupby(["segment_id", "date_year"])
        .apply(lambda g: g[["decimalLatitude", "decimalLongitude"]].drop_duplicates().shape[0],
               include_groups=False)
        .reset_index(name="survey_effort")
    )

    # Aggregate to segment × species × year
    agg = (
        joined.groupby(["segment_id", "species", "date_year"])
        .agg(
            occurence=("occurence", "sum"),
            mean_sst=("mean_sst", "mean"),
            mean_bathymetry=("mean_bathymetry", "mean"),
            mean_sss=("mean_sss", "mean"),
        )
        .reset_index()
    )
    agg = agg.rename(columns={"date_year": "year"})
    survey = survey.rename(columns={"date_year": "year"})

    # Merge survey effort
    agg = agg.merge(survey, on=["segment_id", "year"], how="left")
    agg["survey_effort"] = agg["survey_effort"].fillna(0).astype(int)

    # First detect and new arrivals
    grp = agg.groupby(["segment_id", "species"])["year"]
    agg["first_detect"] = (agg["year"] == grp.transform("min")).astype(int)

    na_df = (
        agg[agg["first_detect"] == 1]
        .groupby(["segment_id", "year"])["species"]
        .nunique()
        .reset_index(name="new_arrivals")
    )
    agg = agg.merge(na_df, on=["segment_id", "year"], how="left")
    agg["new_arrivals"] = agg["new_arrivals"].fillna(0).astype(int)

    # Richness
    rich = (
        agg.groupby(["segment_id", "year"])["species"]
        .nunique()
        .reset_index(name="richness")
    )
    agg = agg.merge(rich, on=["segment_id", "year"], how="left")

    # Shannon diversity -- H' over all species detected at segment-year.
    def _shannon(g):
        n = g["occurence"].values.astype(float)
        N = n.sum()
        if N == 0:
            return np.nan
        p = n / N
        mask = p > 0
        return -(p[mask] * np.log(p[mask])).sum()

    shannon = (
        agg.groupby(["segment_id", "year"])
        .apply(_shannon, include_groups=False)
        .reset_index(name="shannon")
    )
    agg = agg.merge(shannon, on=["segment_id", "year"], how="left")

    # Save
    out_path = PROCESSED / "D1_segment_IAS.csv"
    agg.to_csv(out_path, index=False)

    n_seg = agg["segment_id"].nunique()
    n_sp = agg["species"].nunique()
    print(f"\n  Saved {out_path.name}: {len(agg):,} rows")
    print(f"  Segments with IAS data: {n_seg}")
    print(f"  Species: {n_sp}")
    print(f"  Years: {agg['year'].min()}-{agg['year'].max()}")
    print(f"  Occurrence mean: {agg['occurence'].mean():.1f}")

    return agg


# ############################################################################
#  STEP 2b — ASSIGN ALL OBIS RECORDS (monitoring denominator)
# ############################################################################

def assign_all_obis_to_segments(segments):
    """Assign ALL OBIS marine records to segments for monitoring effort denominator.

    Computes per segment-year:
      n_native:   count of non-WRiMS records (monitoring effort)
      n_wrims:    count of WRiMS records (IAS outcome)
      n_datasets: count of distinct OBIS datasets (survey campaigns)
    """
    print("\n" + "=" * 70)
    print("STEP 2b: Assigning ALL OBIS records to segments (monitoring denominator)")
    print("=" * 70)

    all_obis_path = PROCESSED / "obis_all_caribbean.csv"
    if not all_obis_path.exists():
        print(f"  ERROR: {all_obis_path.name} not found. Run 6c_download_obis_all.R first.")
        return None

    # Load ALL OBIS records (aggregated to location-species-year)
    obis = pd.read_csv(all_obis_path)
    print(f"  ALL OBIS records (location-species-year): {len(obis):,}")

    # Bathymetry filter (coastal only)
    obis = obis[obis["mean_bathymetry"].abs() <= COASTAL_BATHY_M].copy()
    print(f"  After bathymetry filter (<={COASTAL_BATHY_M}m): {len(obis):,}")

    # Exclude US records — same Strategy B (EEZ + 30km buffer) as IAS above.
    # See the IAS exclusion comment block for full rationale and rejected alternatives.
    obis_gdf = gpd.GeoDataFrame(
        obis,
        geometry=gpd.points_from_xy(obis["decimalLongitude"], obis["decimalLatitude"]),
        crs="EPSG:4326",
    )
    # Step 1: US EEZ
    eez = gpd.read_file(EEZ_PATH)
    us_eez = eez[eez[EEZ_ISO_COL] == "USA"]
    in_us_eez = gpd.sjoin(obis_gdf, us_eez[["geometry"]], how="inner", predicate="within")
    eez_idx = set(in_us_eez.index)
    # Step 2: 30km US land buffer (reloads EEZ + NE files — same as IAS block;
    # redundant but keeps each function self-contained)
    us_land = gpd.read_file(NE_COUNTRIES)
    us_land = us_land[us_land["ISO_A3"] == "USA"]
    us_land_proj = us_land.to_crs("EPSG:3857")
    us_buf = unary_union(us_land_proj.geometry.buffer(US_LAND_BUFFER_M))
    us_buf_gdf = gpd.GeoDataFrame(geometry=[us_buf], crs="EPSG:3857").to_crs("EPSG:4326")
    in_us_buf = gpd.sjoin(obis_gdf, us_buf_gdf[["geometry"]], how="inner", predicate="within")
    buf_idx = set(in_us_buf.index)
    # Combined
    us_idx = eez_idx | buf_idx
    obis_gdf = obis_gdf[~obis_gdf.index.isin(us_idx)]
    print(f"  After excluding US (EEZ + 30km buffer): {len(obis_gdf):,} "
          f"({len(eez_idx):,} EEZ + {len(buf_idx - eez_idx):,} buffer-only = "
          f"{len(us_idx):,} total removed)")

    # Assign to nearest segment (one-to-one)
    joined = gpd.sjoin_nearest(obis_gdf, segments[["segment_id", "geometry"]],
                                how="inner", max_distance=SJOIN_MAX_DEG)
    joined = joined[~joined.index.duplicated(keep="first")]
    print(f"  Records matched to segments: {len(joined):,}")

    # Aggregate to segment-year: n_native, n_wrims, n_datasets
    joined["is_wrims"] = joined["wrims"].fillna(0).astype(int)
    monitoring = (
        joined.groupby(["segment_id", "date_year"])
        .agg(
            n_all_obis=("n_records", "sum"),
            n_wrims=("is_wrims", lambda x: (x * joined.loc[x.index, "n_records"]).sum()),
            n_datasets=("n_datasets", "sum"),
            n_species_total=("species", "nunique"),
        )
        .reset_index()
        .rename(columns={"date_year": "year"})
    )
    monitoring["n_native"] = monitoring["n_all_obis"] - monitoring["n_wrims"]
    monitoring["n_native"] = monitoring["n_native"].clip(lower=0)

    out_path = PROCESSED / "D1_segment_monitoring.csv"
    monitoring.to_csv(out_path, index=False)

    n_seg = monitoring["segment_id"].nunique()
    n_monitored = (monitoring["n_all_obis"] > 0).sum()
    print(f"\n  Saved {out_path.name}: {len(monitoring):,} segment-years")
    print(f"  Segments with ANY OBIS data: {n_seg}")
    print(f"  Segment-years monitored: {n_monitored}")
    print(f"  Mean n_native: {monitoring['n_native'].mean():.1f}")
    print(f"  Mean n_wrims: {monitoring['n_wrims'].mean():.1f}")
    print(f"  Mean n_datasets: {monitoring['n_datasets'].mean():.1f}")

    return monitoring


# ############################################################################
#  STEP 3 — LAGRANGIAN PARTICLE SIMULATION
# ############################################################################

# load_current_field() and advect_particles() imported from lagrangian_utils.py


def filter_bwe_events():
    """Load and filter BWE events to the Caribbean bbox over [YEAR_MIN, YEAR_MAX]."""
    print(f"  Loading BWE events...")
    tank = pd.read_csv(
        RAW / "nbic_tank_level_ballast.csv",
        usecols=["Arrival_Country", "BWE_Lat", "BWE_Lon", "BWE_MT",
                 "BWE_Date", "Arrival_Date"],
    )
    tank["year"] = pd.to_datetime(tank["Arrival_Date"], errors="coerce").dt.year
    tank["bwe_date"] = pd.to_datetime(tank["BWE_Date"], errors="coerce")
    tank["bwe_month"] = tank["bwe_date"].dt.month

    bwe = tank[
        (tank["Arrival_Country"] == "US")
        & tank["BWE_Lat"].notna()
        & tank["BWE_Lon"].notna()
        & (tank["year"] >= YEAR_MIN)
        & (tank["year"] <= YEAR_MAX)
        & (tank["BWE_Lat"] >= BBOX_LAT[0])
        & (tank["BWE_Lat"] <= BBOX_LAT[1])
        & (tank["BWE_Lon"] >= BBOX_LON[0])
        & (tank["BWE_Lon"] <= BBOX_LON[1])
    ].copy()

    # Fill missing months with the arrival month
    arrival_month = pd.to_datetime(tank.loc[bwe.index, "Arrival_Date"],
                                    errors="coerce").dt.month
    bwe["bwe_month"] = bwe["bwe_month"].fillna(arrival_month).fillna(6).astype(int)
    bwe["BWE_MT"] = bwe["BWE_MT"].fillna(0)

    bwe = bwe[["BWE_Lat", "BWE_Lon", "BWE_MT", "year", "bwe_month"]].reset_index(drop=True)
    print(f"  BWE events in Caribbean ({YEAR_MIN}-{YEAR_MAX}): {len(bwe):,}")
    print(f"  Total BWE volume: {bwe['BWE_MT'].sum()/1e6:.1f} M MT")
    return bwe


def _bwe_event_signature(bwe_events):
    """Deterministic fingerprint of the BWE event set.

    Used to invalidate Lagrangian caches when upstream NBIC data changes
    (new events, edited coordinates, edited volumes). Sort + round before
    hashing so the order in which events arrive does not affect the hash.
    """
    import hashlib
    sig = (bwe_events[["BWE_Lat", "BWE_Lon", "year", "bwe_month", "BWE_MT"]]
           .copy()
           .sort_values(["year", "bwe_month", "BWE_Lat", "BWE_Lon", "BWE_MT"])
           .round(6))
    return hashlib.sha256(sig.to_csv(index=False).encode()).hexdigest()[:16]


def _segment_signature(segments):
    """Deterministic fingerprint of the segment set (id + centroid).

    Invalidates the drift_weights cache when SEGMENT_KM changes (which
    silently re-numbers segment_ids and shifts centroids).
    """
    import hashlib
    sig = (segments[["segment_id", "centroid_lat", "centroid_lon"]]
           .copy()
           .sort_values("segment_id")
           .round(6))
    return hashlib.sha256(sig.to_csv(index=False).encode()).hexdigest()[:16]


def advect_all_particles(bwe_events, current_field):
    """Phase 1: Advect particles for all BWE events, save final positions to disk.

    Saves to Data/Processed/particle_finals[_Xd_Ykh].npz.

    Cache validation: the cache stores `bwe_lats`/`bwe_lons` of the source
    event set. On load we compare against the current `bwe_events` — if they
    differ, the cache is REBUILT (no silent reuse). Legacy caches without
    this metadata are still trusted (rebuilding is ~3.5h) but a warning is
    printed; they will gain validation on the next regeneration.

    Cache key (filename suffix) covers DURATION_DAYS and K_H. Particles do
    NOT depend on SEGMENT_KM — that affects only the segment-assignment step
    in compute_drift_weights, which has its own validation.
    """
    suffix = ""
    if DURATION_DAYS != 60 or K_H != 50:
        suffix = f"_{DURATION_DAYS}d_{int(K_H)}kh"
    cache_path = PROCESSED / f"particle_finals{suffix}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if "bwe_lats" in data.files and len(data["bwe_lats"]) == len(bwe_events):
            cur_lats = bwe_events["BWE_Lat"].values
            cur_lons = bwe_events["BWE_Lon"].values
            if (np.allclose(data["bwe_lats"], cur_lats, atol=1e-6) and
                    np.allclose(data["bwe_lons"], cur_lons, atol=1e-6)):
                print(f"  Particle cache: {cache_path.name} validated against "
                      f"current BWE events — reusing")
                return data["final_lats"], data["final_lons"], data["event_indices"]
            print(f"  Particle cache: BWE event signature MISMATCH "
                  f"(cached {len(data['bwe_lats'])} vs current {len(bwe_events)} "
                  f"events, or coordinates differ) — REBUILDING")
        elif "bwe_lats" not in data.files:
            print(f"  Particle cache: {cache_path.name} has NO validation "
                  f"metadata (legacy) — TRUSTING but will re-validate on "
                  f"next rebuild")
            return data["final_lats"], data["final_lons"], data["event_indices"]
        else:
            print(f"  Particle cache: event-count mismatch "
                  f"(cached {len(data['bwe_lats'])} vs current {len(bwe_events)}) "
                  f"— REBUILDING")

    print("\n" + "=" * 70)
    print("STEP 3a: Lagrangian particle simulation (advection)")
    print("=" * 70)
    print(f"  Events: {len(bwe_events):,}, Particles/event: {N_PARTICLES}, "
          f"Duration: {DURATION_DAYS} days, dt: {DT_HOURS}h")

    rng = np.random.default_rng(42)
    n_total = len(bwe_events)

    # Pre-allocate arrays for all final positions
    total_particles = n_total * N_PARTICLES
    all_final_lats = np.zeros(total_particles)
    all_final_lons = np.zeros(total_particles)
    all_event_idx = np.zeros(total_particles, dtype=np.int32)

    t0 = time.time()
    pos = 0
    for idx, row in bwe_events.iterrows():
        finals = advect_particles(
            row["BWE_Lat"], row["BWE_Lon"], int(row["bwe_month"]),
            current_field, rng,
            n_particles=N_PARTICLES, duration_days=DURATION_DAYS,
            dt_hours=DT_HOURS, k_h=K_H,
            perturbation_deg=PERTURBATION_DEG,
            bbox_lat=BBOX_LAT, bbox_lon=BBOX_LON,
        )
        n = len(finals)
        all_final_lats[pos:pos+n] = finals[:, 0]
        all_final_lons[pos:pos+n] = finals[:, 1]
        all_event_idx[pos:pos+n] = idx
        pos += n

        if (idx + 1) % BATCH_SIZE == 0 or idx == n_total - 1:
            done = idx + 1
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n_total - done) / rate if rate > 0 else 0
            print(f"  Processed {done:,}/{n_total:,} events "
                  f"({100*done/n_total:.0f}%, "
                  f"{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
            gc.collect()

    # Trim to actual size (in case some events had fewer particles)
    all_final_lats = all_final_lats[:pos]
    all_final_lons = all_final_lons[:pos]
    all_event_idx = all_event_idx[:pos]

    # Save cache (include BWE event coordinates for cross-script validation)
    np.savez_compressed(cache_path,
                        final_lats=all_final_lats,
                        final_lons=all_final_lons,
                        event_indices=all_event_idx,
                        bwe_lats=bwe_events["BWE_Lat"].values,
                        bwe_lons=bwe_events["BWE_Lon"].values)
    print(f"  Saved particle cache: {cache_path.name} ({pos:,} particles, "
          f"{len(bwe_events):,} BWE events stored for validation)")

    return all_final_lats, all_final_lons, all_event_idx


def compute_drift_weights(bwe_events, segments, final_lats, final_lons, event_indices):
    """Phase 2: Spatial join cached particle positions to segments.

    Caches the segment-event drift weights to
    Data/Processed/drift_weights[_<segkm>km][_<dur>d_<kh>kh].parquet
    plus a sidecar `.meta.json` carrying (n_events, n_segments, segment_km,
    bwe_event_hash, segment_hash). The spatial join over ~60M particles takes
    ~2.5 hours; caching makes repeated pipeline runs fast.

    Cache validation (DO NOT WEAKEN — see Bug #3 in the 2026-04-16 review):
      - Filename suffix covers SEGMENT_KM, DURATION_DAYS, K_H so a CLI
        change cannot collide with a baseline cache.
      - The sidecar JSON encodes the BWE-event hash and segment hash; a
        mismatch on EITHER triggers a rebuild. The previous implementation
        used `cached_events.issubset(expected_events)` which silently
        accepted a cache that was MISSING new BWE events.
      - Legacy parquet files without a sidecar are trusted ONCE (full
        rebuild is ~2.5h) and a sidecar is written on next regeneration.
    """
    import json
    print("\n" + "=" * 70)
    print("STEP 3b: Assigning particles to segments")
    print("=" * 70)

    # Cache path (keyed to non-default segment AND particle parameters)
    suffix = ""
    if SEGMENT_KM != 25:
        suffix += f"_{SEGMENT_KM}km"
    if DURATION_DAYS != 60 or K_H != 50:
        suffix += f"_{DURATION_DAYS}d_{int(K_H)}kh"
    cache_path = PROCESSED / f"drift_weights{suffix}.parquet"
    meta_path = cache_path.with_suffix(".meta.json")

    bwe_hash = _bwe_event_signature(bwe_events)
    seg_hash = _segment_signature(segments)
    expected_meta = {
        "n_events": int(len(bwe_events)),
        "n_segments": int(len(segments)),
        "segment_km": int(SEGMENT_KM),
        "duration_days": int(DURATION_DAYS),
        "k_h": float(K_H),
        "bwe_event_hash": bwe_hash,
        "segment_hash": seg_hash,
    }

    if cache_path.exists():
        if meta_path.exists():
            cached_meta = json.loads(meta_path.read_text())
            keys = ["n_events", "n_segments", "segment_km",
                    "duration_days", "k_h",
                    "bwe_event_hash", "segment_hash"]
            mism = [k for k in keys if cached_meta.get(k) != expected_meta[k]]
            if not mism:
                drift_df = pd.read_parquet(cache_path)
                print(f"  Cache found: {cache_path.name} ({len(drift_df):,} rows), "
                      f"signature validated — skipping sjoin")
                return drift_df
            print(f"  Cache MISMATCH on {mism}: {cache_path.name} — REBUILDING")
        else:
            # Legacy cache: trust once, write sidecar so next run can validate
            drift_df = pd.read_parquet(cache_path)
            meta_path.write_text(json.dumps(expected_meta, indent=2))
            print(f"  Cache found: {cache_path.name} ({len(drift_df):,} rows), "
                  f"NO sidecar metadata (legacy) — TRUSTING and writing "
                  f"{meta_path.name} for future validation")
            return drift_df

    seg_gdf = segments[["segment_id", "geometry"]].copy()
    n_total = len(final_lats)

    # Process in batches (spatial join is memory-intensive)
    SJOIN_BATCH = 500_000
    all_results = []
    t0 = time.time()

    for batch_start in range(0, n_total, SJOIN_BATCH):
        batch_end = min(batch_start + SJOIN_BATCH, n_total)
        particles_gdf = gpd.GeoDataFrame(
            {"event_idx": event_indices[batch_start:batch_end]},
            geometry=gpd.points_from_xy(
                final_lons[batch_start:batch_end],
                final_lats[batch_start:batch_end]),
            crs="EPSG:4326",
        )

        matched = gpd.sjoin_nearest(particles_gdf, seg_gdf[["segment_id", "geometry"]],
                                     how="inner", max_distance=SJOIN_MAX_DEG)  # ~111km max in degrees

        if len(matched) > 0:
            counts = (
                matched.groupby(["event_idx", "segment_id"])
                .size()
                .reset_index(name="n_particles")
            )
            counts["drift_weight"] = counts["n_particles"] / N_PARTICLES
            all_results.append(counts)

        elapsed = time.time() - t0
        print(f"  Joined {batch_end:,}/{n_total:,} particles ({elapsed:.0f}s)")

    if all_results:
        drift_df = pd.concat(all_results, ignore_index=True)
        # Consolidate across batch boundaries (an event can span two batches)
        drift_df = (drift_df.groupby(["event_idx", "segment_id"])
                    .agg(n_particles=("n_particles", "sum"))
                    .reset_index())
        drift_df["drift_weight"] = drift_df["n_particles"] / N_PARTICLES
    else:
        drift_df = pd.DataFrame(columns=["event_idx", "segment_id", "n_particles",
                                          "drift_weight"])

    # Merge BWE volume and year
    drift_df = drift_df.merge(
        bwe_events[["BWE_MT", "year"]].reset_index().rename(columns={"index": "event_idx"}),
        on="event_idx", how="left",
    )

    n_events = len(bwe_events)
    n_matched = drift_df["event_idx"].nunique()
    n_segments_hit = drift_df["segment_id"].nunique()
    print(f"\n  Events with particles reaching segments: {n_matched:,} "
          f"({100*n_matched/n_events:.1f}%)")
    print(f"  Segments reached: {n_segments_hit}")

    # Save cache (parquet for efficiency; ~100 MB typical) + sidecar metadata
    # so the next run can validate signature without re-doing the sjoin.
    try:
        drift_df.to_parquet(cache_path, index=False)
        meta_path.write_text(json.dumps(expected_meta, indent=2))
        print(f"  Cached: {cache_path.name} ({len(drift_df):,} rows) + "
              f"{meta_path.name}")
    except Exception as e:
        print(f"  Cache save failed: {e}")

    return drift_df


# ############################################################################
#  STEP 4 — CONSTRUCT TREATMENT VARIABLES
# ############################################################################

def build_treatment_panel(drift_df, bwe_events, segments):
    """Aggregate drift weights to segment-year treatment variable."""
    print("\n" + "=" * 70)
    print("STEP 4: Constructing treatment variables")
    print("=" * 70)

    # --- Drift-weighted BWE ---
    # bwe_drift_it = sum_e(w_ei * Volume_e) / 1e3  (thousands of MT)
    treat_drift = (
        drift_df.groupby(["segment_id", "year"])
        .apply(lambda g: (g["drift_weight"] * g["BWE_MT"]).sum() / 1e3,
               include_groups=False)
        .reset_index(name="bwe_drift")
    )
    n_events = (
        drift_df[drift_df["drift_weight"] > 0]
        .groupby(["segment_id", "year"])["event_idx"]
        .nunique()
        .reset_index(name="n_bwe_events_drift")
    )
    treat_drift = treat_drift.merge(n_events, on=["segment_id", "year"], how="left")
    treat_drift["n_bwe_events_drift"] = treat_drift["n_bwe_events_drift"].fillna(0).astype(int)

    # --- Naive 300km buffer BWE (for comparison) ---
    print(f"  Building naive {NAIVE_BWE_KM}km buffer treatment for comparison...")
    seg_centroids = segments[["segment_id", "centroid_lat", "centroid_lon"]].copy()

    from numpy import radians as nr, sin as ns, cos as nc, arctan2 as na2, sqrt as nsq

    def haversine_vec(lat1, lon1, lat2, lon2):
        dlat = nr(lat2 - lat1)
        dlon = nr(lon2 - lon1)
        a = ns(dlat/2)**2 + nc(nr(lat1))*nc(nr(lat2))*ns(dlon/2)**2
        return 6371 * 2 * na2(nsq(a), nsq(1-a))

    naive_records = []
    for _, seg in seg_centroids.iterrows():
        dists = haversine_vec(
            seg["centroid_lat"], seg["centroid_lon"],
            bwe_events["BWE_Lat"].values, bwe_events["BWE_Lon"].values,
        )
        mask = dists <= 300
        if mask.any():
            by_year = bwe_events.loc[mask].groupby("year").agg(
                bwe_naive_300km=("BWE_MT", lambda x: x.sum() / 1e3),
                n_bwe_events_naive=("BWE_MT", "count"),
            ).reset_index()
            by_year["segment_id"] = seg["segment_id"]
            naive_records.append(by_year)

    if naive_records:
        treat_naive = pd.concat(naive_records, ignore_index=True)
    else:
        treat_naive = pd.DataFrame(columns=["segment_id", "year",
                                             "bwe_naive_300km", "n_bwe_events_naive"])

    # Merge drift and naive
    # Create full segment × year grid
    all_segs = segments["segment_id"].unique()
    all_years = list(range(YEAR_MIN, YEAR_MAX + 1))
    grid = pd.DataFrame(
        [(s, y) for s in all_segs for y in all_years],
        columns=["segment_id", "year"],
    )

    treat = grid.merge(treat_drift, on=["segment_id", "year"], how="left")
    treat = treat.merge(treat_naive[["segment_id", "year", "bwe_naive_300km",
                                      "n_bwe_events_naive"]],
                        on=["segment_id", "year"], how="left")
    treat = treat.fillna(0)

    out_path = PROCESSED / "D1_segment_BWE.csv"
    treat.to_csv(out_path, index=False)

    n_nonzero_drift = (treat["bwe_drift"] > 0).sum()
    n_nonzero_naive = (treat["bwe_naive_300km"] > 0).sum()
    print(f"\n  Saved {out_path.name}: {len(treat):,} segment-years")
    print(f"  Nonzero drift treatment: {n_nonzero_drift} ({100*n_nonzero_drift/len(treat):.1f}%)")
    print(f"  Nonzero naive treatment: {n_nonzero_naive} ({100*n_nonzero_naive/len(treat):.1f}%)")
    print(f"  Drift BWE mean: {treat['bwe_drift'].mean():.4f} M MT")
    print(f"  Naive BWE mean: {treat['bwe_naive_300km'].mean():.4f} M MT")

    return treat


# ############################################################################
#  STEP 5 — MERGE FINAL PANEL
# ############################################################################

def build_segment_panel(ias_path, bwe_path, segments):
    """Merge IAS and BWE into final estimation dataset (species-level, conditional)."""
    print("\n" + "=" * 70)
    print("STEP 5a: Merging species-level panel (conditional on detection)")
    print("=" * 70)

    ias = pd.read_csv(ias_path)
    bwe = pd.read_csv(bwe_path)
    df = ias.merge(bwe, on=["segment_id", "year"], how="left")

    seg_meta = segments[["segment_id", "iso3", "country_basin",
                          "has_port", "n_ports",
                          "centroid_lat", "centroid_lon"]].copy()
    if "geometry" in seg_meta.columns:
        seg_meta = seg_meta.drop(columns=["geometry"])
    df = df.merge(seg_meta, on="segment_id", how="left")

    for col in ["bwe_drift", "bwe_naive_300km", "n_bwe_events_drift", "n_bwe_events_naive"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Save unified 2007-2019 panel (only panel produced — no 2007-2015 subset)
    out = PROCESSED / "D1_unified_segment_data.csv"
    df.to_csv(out, index=False)
    print(f"  Saved {out.name}: {len(df):,} rows, "
          f"{df['segment_id'].nunique()} segments, {df['species'].nunique()} species")

    return df


def build_balanced_panel(bwe_path, monitoring_path, segments):
    """Build balanced segment-year panel with monitoring exposure (Approach A).

    Key idea: segments with ANY OBIS monitoring (n_native > 0) but no WRiMS
    detections get n_wrims=0 (genuine zero, not missing data).
    """
    print("\n" + "=" * 70)
    print("STEP 5b: Building balanced segment-year panel with monitoring exposure")
    print("=" * 70)

    bwe = pd.read_csv(bwe_path)
    mon = pd.read_csv(monitoring_path)

    seg_meta = segments[["segment_id", "iso3", "country_basin",
                          "has_port", "n_ports",
                          "centroid_lat", "centroid_lon"]].copy()
    if "geometry" in seg_meta.columns:
        seg_meta = seg_meta.drop(columns=["geometry"])

    # Start from monitoring data: only segment-years with n_native > 0
    # (non-WRiMS records, consistent across both panels)
    df = mon[mon["n_native"] > 0].copy()
    print(f"  Monitored segment-years (n_native > 0): {len(df):,}")
    print(f"  Segments with monitoring: {df['segment_id'].nunique()}")

    # Merge BWE treatment
    df = df.merge(bwe[["segment_id", "year", "bwe_drift", "bwe_naive_300km",
                        "n_bwe_events_drift"]],
                  on=["segment_id", "year"], how="left")

    # Merge segment metadata
    df = df.merge(seg_meta, on="segment_id", how="left")

    # Fill missing treatment with 0
    for col in ["bwe_drift", "bwe_naive_300km", "n_bwe_events_drift"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Policy and trend
    df["policy"] = (df["year"] > 2011).astype(int)
    df["year_c"] = df["year"] - 2009
    df["policy_x_bwe_drift"] = df["policy"] * df["bwe_drift"]
    df["trend_bwe"] = df["year_c"] * df["bwe_drift"]
    df["policy_x_bwe_naive"] = df["policy"] * df["bwe_naive_300km"]
    df["trend_bwe_naive"] = df["year_c"] * df["bwe_naive_300km"]

    # Log monitoring for offset/control
    df["log_n_native"] = np.log(df["n_native"].clip(lower=1))
    df["log_n_datasets"] = np.log(df["n_datasets"].clip(lower=1))

    out_path = PROCESSED / "D1_segment_balanced.csv"
    df.to_csv(out_path, index=False)

    n_seg = df["segment_id"].nunique()
    n_countries = df["iso3"].nunique()
    n_noport = df[df["has_port"] == 0]["segment_id"].nunique()
    n_zero_wrims = (df["n_wrims"] == 0).sum()
    n_pos_wrims = (df["n_wrims"] > 0).sum()
    print(f"\n  Saved {out_path.name}: {len(df):,} segment-years")
    print(f"  Segments: {n_seg} ({n_noport} without ports)")
    print(f"  Countries: {n_countries}")
    print(f"  With IAS (n_wrims > 0): {n_pos_wrims} ({100*n_pos_wrims/len(df):.1f}%)")
    print(f"  Genuine zeros (monitored, no IAS): {n_zero_wrims} ({100*n_zero_wrims/len(df):.1f}%)")
    print(f"  bwe_drift > 0: {(df['bwe_drift']>0).sum():,} ({100*(df['bwe_drift']>0).mean():.1f}%)")
    print(f"  Mean n_native: {df['n_native'].mean():.0f}")
    print(f"  Mean n_wrims: {df['n_wrims'].mean():.1f}")
    print(f"  Mean n_datasets: {df['n_datasets'].mean():.1f}")

    return df


# ############################################################################
#  MAIN
# ############################################################################

if __name__ == "__main__":
    t_start = time.time()
    print("=" * 70)
    print("  2_build_panels.py — Data Construction (2007-2019)")
    print(f"  Builds the unified Section 4/5 panel ({YEAR_MIN}-{YEAR_MAX})")
    print("  NO estimation — run 3_estimate.py for tables and figures")
    print("=" * 70)
    print(f"  ROOT: {ROOT}")

    # Step 0: Downloads
    print("\n--- Step 0: Downloads ---")
    ne_shp = download_natural_earth()
    nc_path = download_ocean_currents()

    # Step 1: Build segments
    segments = build_coastal_segments()

    # Step 2a: Assign WRiMS IAS to segments
    ias_df = assign_ias_to_segments(segments)

    # Step 2b: Assign ALL OBIS records to segments (monitoring denominator)
    monitoring = assign_all_obis_to_segments(segments)

    # Step 3a: Particle advection (cached — skips if particle_finals.npz exists)
    current_field = load_current_field(nc_path)
    bwe_events = filter_bwe_events()
    final_lats, final_lons, event_indices = advect_all_particles(
        bwe_events, current_field)

    # Step 3b: Spatial join particles to segments (fast, uses new segment polygons)
    drift_df = compute_drift_weights(bwe_events, segments,
                                      final_lats, final_lons, event_indices)

    # Step 4: Treatment variables
    treat = build_treatment_panel(drift_df, bwe_events, segments)

    # Step 5a: Species-level panel (conditional on detection)
    df = build_segment_panel(
        PROCESSED / "D1_segment_IAS.csv",
        PROCESSED / "D1_segment_BWE.csv",
        segments,
    )

    # Step 5b: Balanced segment-year panel with monitoring exposure (Approach A)
    df_balanced = build_balanced_panel(
        PROCESSED / "D1_segment_BWE.csv",
        PROCESSED / "D1_segment_monitoring.csv",
        segments,
    )

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"  Pipeline complete in {elapsed/60:.1f} minutes")
    print(f"{'=' * 70}")
