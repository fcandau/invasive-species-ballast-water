"""
8_us_lagrangian.py
==================
Lagrangian segment analysis for U.S. coastlines.

Applies the same Lagrangian method used for transit countries (script 4+5)
to U.S. coastal segments. Two analyses:

  D1: Where do organisms from mid-ocean BWE events drift along US coasts?
      Reuses existing particle cache (particle_finals.npz).
      Treatment: drift-weighted BWE at US segments.

  D2: Where do organisms discharged at US ports drift along US coasts?
      New particle simulation from US port coordinates (60-day advection).
      Treatment: drift-weighted share of treated ballast water.

Outputs:
  Data/Processed/D1_US_segment_data.csv     — D1 estimation panel
  Data/Processed/D2_US_segment_data.csv     — D2 estimation panel
  Data/Processed/particle_finals_D2_ports.npz — D2 particle cache
  Output/Tables/8_tab_D1_US_segments.tex    — D1 US segment results
  Output/Tables/8_tab_D2_US_segments.tex    — D2 US segment results

Usage:
  python Code/8_us_lagrangian.py
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, box
from shapely.ops import unary_union
from pathlib import Path
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
TAB = ROOT / "Output" / "Tables"
APPENDIX = ROOT / "Output" / "Appendix"
NE_DIR = RAW / "ne_coastline"

# Parameters
SEGMENT_KM = 25
BUFFER_KM = 100
UTM_CRS = "EPSG:32617"

# US bounding box (continental US coast: Gulf + Atlantic + Pacific)
US_BBOX_LAT = (24, 49)
US_BBOX_LON = (-130, -65)
US_BBOX_GEOM = box(US_BBOX_LON[0], US_BBOX_LAT[0], US_BBOX_LON[1], US_BBOX_LAT[1])

# D1 and D2 year ranges
D1_YEAR_MIN, D1_YEAR_MAX = 2007, 2015
D2_YEAR_MIN, D2_YEAR_MAX = 2015, 2019

# Particle parameters for D2
N_PARTICLES = 100
PERTURBATION_DEG = 0.1
DT_HOURS = 6
DURATION_DAYS_D2 = 60  # same as D1 for comparability
K_H = 50

# Import particle tracking functions from script 5
sys.path.insert(0, str(ROOT / "Code"))


def build_us_segments():
    """Build 25km coastal segments along US coastline."""
    from shapely.ops import split

    print("=" * 70)
    print("  Building US coastal segments")
    print("=" * 70)

    # Load coastline
    ne_shp = NE_DIR / "ne_10m_coastline.shp"
    coast = gpd.read_file(ne_shp)
    coast = coast.clip(US_BBOX_GEOM)
    coast = coast[~coast.is_empty]
    print(f"  Coastline features in US bbox: {len(coast)}")

    # Load EEZ
    eez = gpd.read_file(RAW / "marine_eez_world.gpkg")
    us_eez = eez[eez["ISO_Ter1"] == "USA"].copy()
    us_eez = us_eez.to_crs("EPSG:4326")
    us_eez["geometry"] = us_eez.geometry.make_valid()

    # Buffer US EEZ slightly to close coastal gaps
    us_eez_union = unary_union(us_eez.geometry.make_valid()).buffer(0.05)  # ~5km
    coast_us = coast.clip(us_eez_union)
    coast_us = coast_us[~coast_us.is_empty]
    print(f"  US coastline features: {len(coast_us)}")

    # Project to UTM for metric segmentation
    coast_utm = coast_us.to_crs(UTM_CRS)

    # Split into segments
    from shapely.geometry import LineString, MultiLineString

    seg_km_m = SEGMENT_KM * 1000
    segments = []
    seg_id = 0

    for _, row in coast_utm.iterrows():
        geom = row.geometry
        if geom.is_empty:
            continue
        lines = [geom] if isinstance(geom, LineString) else list(geom.geoms) if isinstance(geom, MultiLineString) else []
        for line in lines:
            length = line.length
            if length < seg_km_m * 0.5:
                segments.append({"segment_id": f"US_{seg_id:05d}", "geometry": line})
                seg_id += 1
            else:
                n_segs = max(1, int(round(length / seg_km_m)))
                for k in range(n_segs):
                    start_frac = k / n_segs
                    end_frac = (k + 1) / n_segs
                    sub = _substring(line, start_frac * length, end_frac * length)
                    if sub and not sub.is_empty:
                        segments.append({"segment_id": f"US_{seg_id:05d}", "geometry": sub})
                        seg_id += 1

    seg_gdf = gpd.GeoDataFrame(segments, crs=UTM_CRS)
    print(f"  Raw US segments: {len(seg_gdf)}")

    # Buffer seaward
    seg_gdf["geometry"] = seg_gdf.geometry.buffer(BUFFER_KM * 1000)

    # Back to WGS84
    seg_gdf = seg_gdf.to_crs("EPSG:4326")

    # Assign iso3 = USA
    seg_gdf["iso3"] = "USA"

    # Check for port presence (within 30km of a WPI port)
    wpi = gpd.read_file(RAW / "world_port_index.shp")
    wpi = wpi.to_crs("EPSG:4326")
    wpi_us = wpi[wpi["regionname"].str.contains("United States", case=False, na=False)]
    if len(wpi_us) > 0:
        wpi_buf = wpi_us.copy()
        wpi_buf["geometry"] = wpi_buf.to_crs(UTM_CRS).buffer(30000).to_crs("EPSG:4326")
        port_match = gpd.sjoin(seg_gdf[["segment_id", "geometry"]],
                               wpi_buf[["geometry"]], how="left", predicate="intersects")
        has_port = set(port_match.dropna(subset=["index_right"])["segment_id"])
        seg_gdf["has_port"] = seg_gdf["segment_id"].isin(has_port).astype(int)
    else:
        seg_gdf["has_port"] = 0

    print(f"  Final US segments: {len(seg_gdf)}")
    print(f"  With ports: {seg_gdf['has_port'].sum()}")

    return seg_gdf


def _substring(line, start_dist, end_dist):
    """Extract a substring of a LineString by distance."""
    from shapely.geometry import LineString
    from shapely.ops import substring
    try:
        return substring(line, start_dist, end_dist)
    except Exception:
        return None


def assign_ias_to_us_segments(segments):
    """Assign WRiMS IAS records to US segments."""
    print("\n" + "=" * 70)
    print("  Assigning IAS to US segments")
    print("=" * 70)

    isr = pd.read_csv(PROCESSED / "IS_region_total.csv")
    # Keep US records only (within US bbox)
    isr = isr[(isr["decimalLatitude"] >= US_BBOX_LAT[0]) &
              (isr["decimalLatitude"] <= US_BBOX_LAT[1]) &
              (isr["decimalLongitude"] >= US_BBOX_LON[0]) &
              (isr["decimalLongitude"] <= US_BBOX_LON[1])]
    # Coastal filter
    isr = isr[isr["mean_bathymetry"].abs() <= 200].copy()
    print(f"  US IAS records (coastal): {len(isr):,}")

    ias_gdf = gpd.GeoDataFrame(
        isr, geometry=gpd.points_from_xy(isr["decimalLongitude"], isr["decimalLatitude"]),
        crs="EPSG:4326")

    joined = gpd.sjoin_nearest(ias_gdf, segments[["segment_id", "geometry"]],
                                how="inner", max_distance=1.0)
    joined = joined[~joined.index.duplicated(keep="first")]
    print(f"  Assigned to segments: {len(joined):,}")
    print(f"  Segments with IAS: {joined['segment_id'].nunique()}")

    return joined


def assign_particles_to_us_segments(segments, year_range):
    """Assign existing D1 particles to US segments.

    The particle cache stores event_indices that correspond to the BWE events
    DataFrame used during the original simulation in 4_particle_tracking.py.
    We reload the same BWE events to get volumes and years.
    """
    print("\n" + "=" * 70)
    print("  Assigning D1 particles to US segments")
    print("=" * 70)

    cache = np.load(PROCESSED / "particle_finals.npz")
    lats = cache["final_lats"]
    lons = cache["final_lons"]
    event_idx = cache["event_indices"]

    # Reload BWE events using the SAME logic as 4_particle_tracking.py
    # so that event_indices align correctly
    tank = pd.read_csv(RAW / "nbic_tank_level_ballast.csv", low_memory=False,
                       usecols=["BWE_Lat", "BWE_Lon", "BWE_MT", "Arrival_Date"])
    tank = tank.rename(columns={"BWE_Lat": "lat", "BWE_Lon": "lon", "BWE_MT": "mt"})
    tank["year"] = pd.to_numeric(tank["Arrival_Date"].str[:4], errors="coerce")
    tank = tank.dropna(subset=["lat", "lon", "year", "mt"])
    tank = tank[(tank["lat"].abs() <= 90) & (tank["lon"].abs() <= 180)]
    # IMPORTANT: must match the same bbox and year filter as the original simulation
    tank = tank[(tank["lat"] >= 0) & (tank["lat"] <= 35) &
                (tank["lon"] >= -120) & (tank["lon"] <= -55)]
    tank = tank[(tank["year"] >= year_range[0]) & (tank["year"] <= year_range[1])]
    tank = tank.reset_index(drop=True)
    print(f"  BWE events (matching original simulation): {len(tank):,}")
    print(f"  Particles: {len(lats):,}")

    # Filter particles to US bbox
    us_mask = ((lats >= US_BBOX_LAT[0]) & (lats <= US_BBOX_LAT[1]) &
               (lons >= US_BBOX_LON[0]) & (lons <= US_BBOX_LON[1]))
    print(f"  Particles in US bbox: {us_mask.sum():,} ({100*us_mask.mean():.1f}%)")

    us_lats = lats[us_mask]
    us_lons = lons[us_mask]
    us_events = event_idx[us_mask]

    # Spatial join to US segments (in batches for memory)
    BATCH = 500_000
    all_joined = []
    for start in range(0, len(us_lats), BATCH):
        end = min(start + BATCH, len(us_lats))
        pts = gpd.GeoDataFrame(
            {"event_idx": us_events[start:end]},
            geometry=gpd.points_from_xy(us_lons[start:end], us_lats[start:end]),
            crs="EPSG:4326")
        joined = gpd.sjoin_nearest(pts, segments[["segment_id", "geometry"]],
                                    how="inner", max_distance=1.0)
        joined = joined[~joined.index.duplicated(keep="first")]
        # Count particles per event-segment
        counts = joined.groupby(["event_idx", "segment_id"]).size().reset_index(name="n_particles")
        all_joined.append(counts)
        print(f"    Batch {end:,}/{len(us_lats):,}")

    drift_df = pd.concat(all_joined, ignore_index=True)
    # Aggregate across batches (same event-segment may appear in multiple batches)
    drift_df = drift_df.groupby(["event_idx", "segment_id"])["n_particles"].sum().reset_index()

    # Compute drift weight = fraction of particles from this event reaching this segment
    drift_df["drift_weight"] = drift_df["n_particles"] / N_PARTICLES

    # Merge volume and year from BWE events
    drift_df["volume_mt"] = tank.loc[drift_df["event_idx"].values, "mt"].values
    drift_df["year"] = tank.loc[drift_df["event_idx"].values, "year"].values.astype(int)

    # Drift-weighted BWE per segment-year (thousands MT)
    drift_df["weighted_bwe"] = drift_df["drift_weight"] * drift_df["volume_mt"] / 1000

    treat = drift_df.groupby(["segment_id", "year"]).agg(
        bwe_drift=("weighted_bwe", "sum"),
        n_particles=("n_particles", "sum")
    ).reset_index()

    print(f"\n  Segment-years with treatment: {len(treat):,}")
    print(f"  Mean BWE_drift: {treat['bwe_drift'].mean():.4f} thousands MT")
    print(f"  Nonzero: {(treat['bwe_drift'] > 0).sum():,}")

    return treat


def build_d1_panel(segments, ias_joined, treat):
    """Build D1 estimation panel at US segments."""
    print("\n" + "=" * 70)
    print("  Building D1 US segment panel")
    print("=" * 70)

    # Aggregate IAS to segment-species-year
    ias_agg = ias_joined.groupby(["segment_id", "species", "date_year"]).agg(
        occurence=("species", "size"),
        mean_sst=("mean_sst", "mean"),
        mean_bathymetry=("mean_bathymetry", "mean"),
    ).reset_index().rename(columns={"date_year": "year"})

    # Filter to D1 period
    ias_agg = ias_agg[(ias_agg["year"] >= D1_YEAR_MIN) & (ias_agg["year"] <= D1_YEAR_MAX)]

    # Add segment info
    ias_agg = ias_agg.merge(segments[["segment_id", "iso3", "has_port"]], on="segment_id", how="left")

    # Merge treatment (segment-year level → broadcast to species level)
    panel = ias_agg.merge(treat, on=["segment_id", "year"], how="left")
    panel["bwe_drift"] = panel["bwe_drift"].fillna(0)
    panel["n_particles"] = panel["n_particles"].fillna(0)

    # Add policy interaction
    panel["policy"] = (panel["year"] >= 2012).astype(int)
    panel["policy_x_bwe_drift"] = panel["policy"] * panel["bwe_drift"]

    print(f"  Treatment nonzero: {(panel['bwe_drift'] > 0).sum():,} / {len(panel):,}")
    print(f"  policy_x_bwe_drift nonzero: {(panel['policy_x_bwe_drift'] > 0).sum():,}")

    # Shannon + new arrivals at segment-year level
    sy = panel.groupby(["segment_id", "year"]).agg(
        n_species=("species", "nunique"),
        total_occ=("occurence", "sum"),
    ).reset_index()

    # Compute Shannon
    def _shannon(group):
        counts = group["occurence"].values
        total = counts.sum()
        if total == 0 or len(counts) <= 1:
            return 0.0
        p = counts / total
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    sha = panel.groupby(["segment_id", "year"]).apply(_shannon).reset_index(name="shannon")

    # New arrivals
    first_yr = panel.groupby(["segment_id", "species"])["year"].min().reset_index(name="first_year")
    panel = panel.merge(first_yr, on=["segment_id", "species"], how="left")
    panel["is_new"] = (panel["year"] == panel["first_year"]).astype(int)
    new_arr = panel.groupby(["segment_id", "year"])["is_new"].sum().reset_index(name="new_arrivals")

    # Merge all segment-year vars
    sy = sy.merge(sha, on=["segment_id", "year"], how="left")
    sy = sy.merge(new_arr, on=["segment_id", "year"], how="left")

    # Add segment-year level treatment and controls
    sy_treat = panel.groupby(["segment_id", "year"]).agg(
        bwe_drift=("bwe_drift", "first"),
        policy_x_bwe_drift=("policy_x_bwe_drift", "first"),
        mean_sst=("mean_sst", "mean"),
        iso3=("iso3", "first"),
        has_port=("has_port", "first"),
        policy=("policy", "first"),
    ).reset_index()

    sy = sy.merge(sy_treat, on=["segment_id", "year"], how="left")

    # Save
    panel.to_csv(PROCESSED / "D1_US_segment_data.csv", index=False)
    print(f"  D1 US segment panel: {len(panel):,} obs (species-level)")
    print(f"  Segments: {panel['segment_id'].nunique()}")
    print(f"  Segment-years: {len(sy)}")

    return panel, sy


def estimate_d1_us_segments(panel, sy):
    """Estimate D1 PPML on US segments."""
    import pyfixest as pf

    print("\n" + "=" * 70)
    print("  D1 US Segment Estimation")
    print("=" * 70)

    treat_var = "policy_x_bwe_drift"

    # Occurrence (segment-species-year)
    xvars = f"{treat_var} + bwe_drift + mean_sst"

    print("\n--- Occurrence ---")
    try:
        m_occ = pf.fepois(f"occurence ~ {xvars} | segment_id + year + species",
                          data=panel, vcov={"CRV1": "segment_id"}, fixef_rm="singleton")
        c, s, p = m_occ.coef()[treat_var], m_occ.se()[treat_var], m_occ.pvalue()[treat_var]
        star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  coef={c:.4f} ({s:.4f}) {star}, N={m_occ._N}")
    except Exception as e:
        print(f"  FAILED: {e}")
        m_occ = None

    # Shannon (segment-year)
    print("\n--- Shannon ---")
    sha_data = sy.dropna(subset=["shannon", treat_var, "bwe_drift", "mean_sst"])
    sha_data = sha_data[sha_data["shannon"] > 0]
    try:
        m_sha = pf.fepois(f"shannon ~ {xvars} | segment_id + year",
                          data=sha_data, vcov={"CRV1": "segment_id"}, fixef_rm="singleton")
        c, s, p = m_sha.coef()[treat_var], m_sha.se()[treat_var], m_sha.pvalue()[treat_var]
        star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  coef={c:.4f} ({s:.4f}) {star}, N={m_sha._N}")
    except Exception as e:
        print(f"  FAILED: {e}")
        m_sha = None

    # New Arrivals (segment-year)
    print("\n--- New Arrivals ---")
    na_data = sy.dropna(subset=["new_arrivals", treat_var, "bwe_drift", "mean_sst"])
    try:
        m_na = pf.fepois(f"new_arrivals ~ {xvars} | segment_id + year",
                         data=na_data, vcov={"CRV1": "segment_id"}, fixef_rm="singleton")
        c, s, p = m_na.coef()[treat_var], m_na.se()[treat_var], m_na.pvalue()[treat_var]
        star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  coef={c:.4f} ({s:.4f}) {star}, N={m_na._N}")
    except Exception as e:
        print(f"  FAILED: {e}")
        m_na = None

    # Build 3-column table (same format as transit-country table)
    def _star(pval):
        if pval < 0.01: return r"\sym{***}"
        if pval < 0.05: return r"\sym{**}"
        if pval < 0.10: return r"\sym{*}"
        return ""

    def _cell(model, var):
        if model is None or var not in model._coefnames:
            return ("", "")
        c = model.coef()[var]
        s = model.se()[var]
        p = model.pvalue()[var]
        return (f"{c:15.4f}{_star(p)}", f"({s:.4f})")

    lines = []
    lines.append(r"\begin{tabular}{l*{3}{c}}")
    lines.append(r"\hline\hline")
    lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\")
    lines.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{New Arrivals}&\multicolumn{1}{c}{Shannon H$'$}\\")
    lines.append(r"\hline")

    for var, label in [(treat_var, r"Post2012 $\times$ BWE$^{drift}$"),
                        ("bwe_drift", r"BWE$^{drift}$ (levels)"),
                        ("mean_sst", "Sea surface temp.")]:
        c1, s1 = _cell(m_occ, var)
        c2, s2 = _cell(m_na, var)
        c3, s3 = _cell(m_sha, var)
        lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        lines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")

    lines.append("[0.5em]")
    n1 = f"{m_occ._N:,}" if m_occ else ""
    n2 = f"{m_na._N:,}" if m_na else ""
    n3 = f"{m_sha._N:,}" if m_sha else ""
    lines.append(f"Observations&{n1:>21s}&{n2:>21s}&{n3:>21s}\\\\")

    # Mean dep var
    mean1 = f"{panel['occurence'].mean():.3f}" if m_occ else ""
    mean2 = f"{na_data['new_arrivals'].mean():.3f}" if m_na else ""
    mean3 = f"{sha_data['shannon'].mean():.3f}" if m_sha else ""
    lines.append(f"Mean dep.\\ var.&{mean1:>21s}&{mean2:>21s}&{mean3:>21s}\\\\")

    # Clusters
    cl1 = f"{panel['segment_id'].nunique()}" if m_occ else ""
    cl2 = f"{na_data['segment_id'].nunique()}" if m_na else ""
    cl3 = f"{sha_data['segment_id'].nunique()}" if m_sha else ""
    lines.append(f"Clusters&{cl1:>21s}&{cl2:>21s}&{cl3:>21s}\\\\")

    lines.append(r"\hline")
    lines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Species FE            &    \cmark{}&            &            \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"% PPML. US coastal segments. Treatment: Post2012 x BWE_drift (thousands MT).")
    lines.append(r"% Controls: BWE_drift level, SST. SE clustered at segment level.")

    (TAB / "8_tab_D1_US_segments.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Saved: 8_tab_D1_US_segments.tex")

    return m_occ, m_sha, m_na


def simulate_d2_port_particles():
    """Simulate particle drift from US port discharge locations (D2).

    Uses the same HYCOM climatology and advection scheme as 4_particle_tracking.py
    but with a shorter duration (30 days) since discharge is coastal.
    """
    import importlib
    import xarray as xr
    from scipy.interpolate import RegularGridInterpolator

    print("\n" + "=" * 70)
    print("  D2: Simulating particle drift from US ports")
    print(f"  Duration: {DURATION_DAYS_D2} days, K_h={K_H}, {N_PARTICLES} particles/port-year")
    print("=" * 70)

    cache_path = PROCESSED / "particle_finals_D2_ports.npz"
    if cache_path.exists():
        print(f"  Cache found: {cache_path.name}")
        data = np.load(cache_path)
        return data["final_lats"], data["final_lons"], data["port_indices"]

    # Load HYCOM climatology (same file as script 5)
    hycom_path = RAW / "HYCOM" / "hycom_caribbean_clim.nc"
    if not hycom_path.exists():
        print(f"  ERROR: HYCOM file not found: {hycom_path}")
        return None, None, None

    ds = xr.open_dataset(hycom_path)
    u_var = "um" if "um" in ds else "u"
    v_var = "vm" if "vm" in ds else "v"
    lats_grid = ds["latitude"].values
    lons_grid = ds["longitude"].values
    if lons_grid.max() > 180:
        lons_grid = np.where(lons_grid > 180, lons_grid - 360, lons_grid)
        lon_sort = np.argsort(lons_grid)
        lons_grid = lons_grid[lon_sort]
    else:
        lon_sort = None

    # Build monthly interpolators
    u_interps, v_interps = {}, {}
    for m in range(1, 13):
        sel = ds.sel(month=m) if "month" in ds.dims else ds.isel(month=m - 1)
        u_d = sel[u_var].values.squeeze()
        v_d = sel[v_var].values.squeeze()
        if lon_sort is not None:
            u_d = u_d[:, lon_sort]
            v_d = v_d[:, lon_sort]
        u_d = np.nan_to_num(u_d, nan=0.0)
        v_d = np.nan_to_num(v_d, nan=0.0)
        u_interps[m] = RegularGridInterpolator((lats_grid, lons_grid), u_d,
                                                bounds_error=False, fill_value=0.0)
        v_interps[m] = RegularGridInterpolator((lats_grid, lons_grid), v_d,
                                                bounds_error=False, fill_value=0.0)
    ds.close()
    print(f"  Current field loaded: {len(lats_grid)} x {len(lons_grid)}, 12 months")

    # Load D2 US port-year data
    d2 = pd.read_csv(PROCESSED / "D2_US_data.csv")
    d2 = d2[(d2["year"] >= D2_YEAR_MIN) & (d2["year"] <= D2_YEAR_MAX)]
    ports = d2.groupby("unlocode").agg(
        lat=("port_lat", "first"), lon=("port_lon", "first")
    ).reset_index().dropna(subset=["lat", "lon"])
    py = d2.groupby(["unlocode", "year"]).agg(
        share_bw_treated=("share_bw_treated", "first"),
    ).reset_index().merge(ports, on="unlocode")
    print(f"  Port-years: {len(py):,}, Ports: {len(ports)}")

    # Simulate
    rng = np.random.default_rng(42)
    dt_s = DT_HOURS * 3600
    n_steps = int(DURATION_DAYS_D2 * 24 / DT_HOURS)

    all_lats, all_lons, all_idx = [], [], []

    for i, row in py.iterrows():
        cur_lat = row["lat"] + rng.uniform(-PERTURBATION_DEG, PERTURBATION_DEG, N_PARTICLES)
        cur_lon = row["lon"] + rng.uniform(-PERTURBATION_DEG, PERTURBATION_DEG, N_PARTICLES)
        month0 = 6  # mid-year default

        for step in range(n_steps):
            day = step * DT_HOURS / 24
            month = ((month0 - 1) + int(day // 30)) % 12 + 1
            pts = np.column_stack([cur_lat, cur_lon])
            u = u_interps[month](pts)
            v = v_interps[month](pts)
            cos_lat = np.maximum(np.cos(np.radians(cur_lat)), 0.01)
            cur_lon += u * dt_s / (111320.0 * cos_lat)
            cur_lat += v * dt_s / 110540.0
            cur_lon += np.sqrt(2 * K_H * dt_s) * rng.standard_normal(N_PARTICLES) / (111320.0 * cos_lat)
            cur_lat += np.sqrt(2 * K_H * dt_s) * rng.standard_normal(N_PARTICLES) / 110540.0
            cur_lat = np.clip(cur_lat, 10, 55)
            cur_lon = np.clip(cur_lon, -135, -55)

        all_lats.append(cur_lat)
        all_lons.append(cur_lon)
        all_idx.append(np.full(N_PARTICLES, i, dtype=np.int32))

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(py)} port-years simulated")

    final_lats = np.concatenate(all_lats)
    final_lons = np.concatenate(all_lons)
    port_indices = np.concatenate(all_idx)

    np.savez_compressed(cache_path, final_lats=final_lats, final_lons=final_lons,
                        port_indices=port_indices)
    print(f"  Saved cache: {cache_path.name} ({len(final_lats):,} particles)")

    return final_lats, final_lons, port_indices


if __name__ == "__main__":
    t0 = time.time()

    # Step 1: Build US segments
    segments = build_us_segments()

    # Step 2: Assign IAS to segments
    ias = assign_ias_to_us_segments(segments)

    # Step 3: D1 — assign existing particles to US segments
    treat_d1 = assign_particles_to_us_segments(segments, (D1_YEAR_MIN, D1_YEAR_MAX))

    # Step 4: Build D1 panel and estimate
    panel_d1, sy_d1 = build_d1_panel(segments, ias, treat_d1)
    m_occ, m_sha, m_na = estimate_d1_us_segments(panel_d1, sy_d1)

    # Step 5: D2 — simulate port particles (long, ~1-2 hours)
    print("\n" + "=" * 70)
    print("  Starting D2 particle simulation (this may take 1-2 hours)")
    print("=" * 70)
    d2_lats, d2_lons, d2_ports = simulate_d2_port_particles()

    if d2_lats is not None:
        print(f"\n  D2 particles simulated: {len(d2_lats):,}")

        # Step 6: Assign D2 particles to US segments
        print("\n" + "=" * 70)
        print("  Assigning D2 particles to US segments")
        print("=" * 70)

        # Load port-year data for treatment mapping
        d2 = pd.read_csv(PROCESSED / "D2_US_data.csv")
        d2 = d2[(d2["year"] >= D2_YEAR_MIN) & (d2["year"] <= D2_YEAR_MAX)]
        ports_d2 = d2.groupby("unlocode").agg(
            lat=("port_lat", "first"), lon=("port_lon", "first")
        ).reset_index().dropna(subset=["lat", "lon"])
        py_d2 = d2.groupby(["unlocode", "year"]).agg(
            share_bw_treated=("share_bw_treated", "first"),
        ).reset_index().merge(ports_d2, on="unlocode")
        py_d2 = py_d2.reset_index(drop=True)

        # Assign particles to segments
        pts_d2 = gpd.GeoDataFrame(
            {"port_idx": d2_ports},
            geometry=gpd.points_from_xy(d2_lons, d2_lats),
            crs="EPSG:4326")

        # Filter to US bbox
        us_mask_d2 = ((d2_lats >= US_BBOX_LAT[0]) & (d2_lats <= US_BBOX_LAT[1]) &
                      (d2_lons >= US_BBOX_LON[0]) & (d2_lons <= US_BBOX_LON[1]))
        pts_d2 = pts_d2[us_mask_d2].copy()
        print(f"  D2 particles in US bbox: {len(pts_d2):,}")

        joined_d2 = gpd.sjoin_nearest(pts_d2, segments[["segment_id", "geometry"]],
                                       how="inner", max_distance=1.0)
        joined_d2 = joined_d2[~joined_d2.index.duplicated(keep="first")]

        # Count particles per port_idx-segment pair
        counts_d2 = joined_d2.groupby(["port_idx", "segment_id"]).size().reset_index(name="n_particles")
        counts_d2["drift_weight"] = counts_d2["n_particles"] / N_PARTICLES

        # Merge port-year info (share_bw_treated, year)
        counts_d2["share_bw_treated"] = py_d2.loc[counts_d2["port_idx"].values, "share_bw_treated"].values
        counts_d2["year"] = py_d2.loc[counts_d2["port_idx"].values, "year"].values.astype(int)

        # Drift-weighted treatment: sum of (drift_weight × share_bw_treated) per segment-year
        counts_d2["weighted_treat"] = counts_d2["drift_weight"] * counts_d2["share_bw_treated"]

        treat_d2 = counts_d2.groupby(["segment_id", "year"]).agg(
            share_drift=("weighted_treat", "sum"),
            bwe_drift=("drift_weight", "sum"),  # total drift weight (for control)
        ).reset_index()
        print(f"  D2 segment-years with treatment: {len(treat_d2):,}")
        print(f"  Mean share_drift: {treat_d2['share_drift'].mean():.4f}")
        print(f"  Nonzero: {(treat_d2['share_drift'] > 0).sum():,}")

        # Step 7: Build D2 panel and estimate
        print("\n" + "=" * 70)
        print("  D2 US Segment Estimation")
        print("=" * 70)

        # IAS for D2 period
        isr_d2 = pd.read_csv(PROCESSED / "IS_region_total.csv")
        isr_d2 = isr_d2[(isr_d2["decimalLatitude"] >= US_BBOX_LAT[0]) &
                         (isr_d2["decimalLatitude"] <= US_BBOX_LAT[1]) &
                         (isr_d2["decimalLongitude"] >= US_BBOX_LON[0]) &
                         (isr_d2["decimalLongitude"] <= US_BBOX_LON[1])]
        isr_d2 = isr_d2[isr_d2["mean_bathymetry"].abs() <= 200]
        isr_d2 = isr_d2[(isr_d2["date_year"] >= D2_YEAR_MIN) & (isr_d2["date_year"] <= D2_YEAR_MAX)]

        ias_d2_gdf = gpd.GeoDataFrame(
            isr_d2, geometry=gpd.points_from_xy(isr_d2["decimalLongitude"], isr_d2["decimalLatitude"]),
            crs="EPSG:4326")
        ias_d2_joined = gpd.sjoin_nearest(ias_d2_gdf, segments[["segment_id", "geometry"]],
                                           how="inner", max_distance=1.0)
        ias_d2_joined = ias_d2_joined[~ias_d2_joined.index.duplicated(keep="first")]

        ias_d2_agg = ias_d2_joined.groupby(["segment_id", "species", "date_year"]).agg(
            occurence=("species", "size"),
            mean_sst=("mean_sst", "mean"),
        ).reset_index().rename(columns={"date_year": "year"})

        # Merge treatment
        panel_d2 = ias_d2_agg.merge(treat_d2, on=["segment_id", "year"], how="left")
        panel_d2["share_drift"] = panel_d2["share_drift"].fillna(0)
        panel_d2["bwe_drift"] = panel_d2["bwe_drift"].fillna(0)
        panel_d2 = panel_d2.merge(segments[["segment_id", "iso3"]], on="segment_id", how="left")

        # Save D2 panel
        panel_d2.to_csv(PROCESSED / "D2_US_segment_data.csv", index=False)
        print(f"  D2 panel: {len(panel_d2):,} obs")
        print(f"  Treatment nonzero: {(panel_d2['share_drift'] > 0).sum():,}")
        print(f"  Saved: D2_US_segment_data.csv")

        # Estimate
        import pyfixest as pf

        treat_d2_var = "share_drift"
        xvars_d2 = f"{treat_d2_var} + bwe_drift + mean_sst"

        print("\n--- D2 Occurrence ---")
        m_d2_occ = None
        try:
            m_d2_occ = pf.fepois(f"occurence ~ {xvars_d2} | segment_id + year + species",
                                  data=panel_d2, vcov={"CRV1": "segment_id"}, fixef_rm="singleton")
            c, s, p = m_d2_occ.coef()[treat_d2_var], m_d2_occ.se()[treat_d2_var], m_d2_occ.pvalue()[treat_d2_var]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  coef={c:.4f} ({s:.4f}) {star}, N={m_d2_occ._N}")
        except Exception as e:
            print(f"  FAILED: {e}")

        # Shannon (segment-year)
        sy_d2 = panel_d2.groupby(["segment_id", "year"]).agg(
            share_drift=("share_drift", "first"), bwe_drift=("bwe_drift", "first"),
            mean_sst=("mean_sst", "mean"),
        ).reset_index()
        def _sha(g):
            c = g["occurence"].values
            t = c.sum()
            if t == 0 or len(c) <= 1: return 0.0
            p = c / t; p = p[p > 0]
            return -np.sum(p * np.log(p))
        sha_d2 = panel_d2.groupby(["segment_id", "year"]).apply(_sha).reset_index(name="shannon")
        sy_d2 = sy_d2.merge(sha_d2, on=["segment_id", "year"], how="left")
        sha_est = sy_d2[sy_d2["shannon"] > 0].dropna(subset=["share_drift", "mean_sst"])

        print("\n--- D2 Shannon ---")
        m_d2_sha = None
        try:
            m_d2_sha = pf.fepois(f"shannon ~ {xvars_d2} | segment_id + year",
                                  data=sha_est, vcov={"CRV1": "segment_id"}, fixef_rm="singleton")
            c, s, p = m_d2_sha.coef()[treat_d2_var], m_d2_sha.se()[treat_d2_var], m_d2_sha.pvalue()[treat_d2_var]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"  coef={c:.4f} ({s:.4f}) {star}, N={m_d2_sha._N}")
        except Exception as e:
            print(f"  FAILED: {e}")

        # Build D2 table (same format as D1)
        def _star_d2(pval):
            if pval < 0.01: return r"\sym{***}"
            if pval < 0.05: return r"\sym{**}"
            if pval < 0.10: return r"\sym{*}"
            return ""

        def _cell_d2(model, var):
            if model is None or var not in model._coefnames:
                return ("", "")
            c = model.coef()[var]
            s = model.se()[var]
            p = model.pvalue()[var]
            return (f"{c:15.4f}{_star_d2(p)}", f"({s:.4f})")

        lines_d2 = []
        lines_d2.append(r"\begin{tabular}{l*{2}{c}}")
        lines_d2.append(r"\hline\hline")
        lines_d2.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}\\")
        lines_d2.append(r"            &\multicolumn{1}{c}{Occurrence}&\multicolumn{1}{c}{Shannon H$'$}\\")
        lines_d2.append(r"\hline")

        for var, label in [(treat_d2_var, r"Share BW treated$^{drift}$"),
                            ("bwe_drift", r"BWE$^{drift}$ (levels)"),
                            ("mean_sst", "Sea surface temp.")]:
            c1, s1 = _cell_d2(m_d2_occ, var)
            c2, s2 = _cell_d2(m_d2_sha, var)
            lines_d2.append(f"{label}&{c1:>21s}&{c2:>21s}\\\\")
            lines_d2.append(f"            &{s1:>21s}&{s2:>21s}\\\\")

        lines_d2.append("[0.5em]")
        n1 = f"{m_d2_occ._N:,}" if m_d2_occ else ""
        n2 = f"{m_d2_sha._N:,}" if m_d2_sha else ""
        lines_d2.append(f"Observations&{n1:>21s}&{n2:>21s}\\\\")

        mean1 = f"{panel_d2['occurence'].mean():.3f}" if m_d2_occ else ""
        mean2 = f"{sha_est['shannon'].mean():.3f}" if m_d2_sha else ""
        lines_d2.append(f"Mean dep.\\ var.&{mean1:>21s}&{mean2:>21s}\\\\")

        cl1 = f"{panel_d2['segment_id'].nunique()}" if m_d2_occ else ""
        cl2 = f"{sha_est['segment_id'].nunique()}" if m_d2_sha else ""
        lines_d2.append(f"Clusters&{cl1:>21s}&{cl2:>21s}\\\\")

        lines_d2.append(r"\hline")
        lines_d2.append(r"Segment FE            &    \cmark{}&    \cmark{}\\")
        lines_d2.append(r"Year FE               &    \cmark{}&    \cmark{}\\")
        lines_d2.append(r"Species FE            &    \cmark{}&            \\")
        lines_d2.append(r"\hline\hline")
        lines_d2.append(r"\end{tabular}")
        lines_d2.append(r"% PPML. US coastal segments (D2). Treatment: drift-weighted share BW treated.")
        lines_d2.append(r"% Controls: BWE_drift level, SST. SE clustered at segment level.")

        (TAB / "8_tab_D2_US_segments.tex").write_text("\n".join(lines_d2), encoding="utf-8")
        print(f"\n  Saved: 8_tab_D2_US_segments.tex")

    elapsed = (time.time() - t0) / 60
    print(f"\n{'=' * 70}")
    print(f"  8_us_lagrangian.py complete in {elapsed:.1f} minutes")
    print(f"{'=' * 70}")
