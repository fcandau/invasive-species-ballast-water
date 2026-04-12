"""
9_unified_lagrangian.py
=======================
Unified Lagrangian analysis: D1 + D2 at transit-country segments, 2007-2019.

NEW ANALYSIS started 2026-04-11.
Extends the D1 segment analysis (2007-2015) to 2007-2019 to capture both
the exchange regulation (2012) and the BWTS adoption transition (2015+).
The decline in BWE volume after 2015 (as vessels switch to BWTS) provides
a natural "reversal test" within the same Lagrangian framework.

Does NOT modify any existing scripts or output files:
- Uses its own particle cache: particle_finals_2007_2019.npz
- Uses extended OBIS data: obis_all_caribbean_2019.csv (from 9_extended_obis_download.R)
- Uses existing coastal segments: coastal_segments.gpkg (25km, unchanged)
- Produces its own output files: 9_tab_*, 9_fig_*

Inputs:
  Data/Raw/nbic_tank_level_ballast.csv    — BWE events (2007-2019)
  Data/Processed/IS_region_total.csv      — WRiMS IAS occurrences (covers 2007-2019)
  Data/Processed/obis_all_caribbean_2019.csv — ALL OBIS monitoring (2007-2019)
  Data/Processed/coastal_segments.gpkg    — 25km segments (from step 5)
  Data/Raw/HYCOM/hycom_caribbean_clim.nc  — Ocean currents

Outputs:
  Data/Processed/particle_finals_2007_2019.npz  — Extended particle cache
  Data/Processed/D1_unified_segment_data.csv    — Estimation panel (2007-2019)
  Output/Tables/9_tab_unified_D1.tex            — Main table (3 columns)
  Output/Figures/9_es_unified.png               — Event study (2007-2019)

Usage:
  python Code/9_unified_lagrangian.py
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
TAB = ROOT / "Output" / "Tables"
FIG = ROOT / "Output" / "Figures"
APPENDIX = ROOT / "Output" / "Appendix"
NE_DIR = RAW / "ne_coastline"

# Parameters (same as 4_particle_tracking.py — DO NOT CHANGE)
SEGMENT_KM = 25
BUFFER_KM = 100
N_PARTICLES = 100
PERTURBATION_DEG = 0.1
DT_HOURS = 6
DURATION_DAYS = 60
K_H = 50
BATCH_SIZE = 5000

# Extended year range
YEAR_MIN = 2007
YEAR_MAX = 2019  # Extended from 2015

# Reference year for event study
REF_YEAR = 2011

# Bounding box (same as 4_particle_tracking.py)
BBOX_LAT = (0, 35)
BBOX_LON = (-120, -55)

# Transit countries (same 39 as 4_particle_tracking.py)
NEIGHBOR_ISO3 = {
    "ATG", "ABW", "BHS", "BRB", "BLZ", "VGB", "CYM", "COL", "CRI",
    "CUB", "DMA", "DOM", "GRD", "HTI", "HND", "JAM", "MEX", "MSR",
    "NIC", "PAN", "PRI", "LCA", "SXM", "KNA", "TTO", "TCA", "VIR", "VEN",
    "AIA", "BES", "BLM", "CUW", "GLP", "GTM", "MAF", "MTQ", "VCT",
    "SLV", "ECU",
}

# Event study years
ES_YEARS = [yr for yr in range(YEAR_MIN, YEAR_MAX + 1) if yr != REF_YEAR]


def load_bwe_events():
    """Load BWE events from NBIC for 2007-2019."""
    print("Loading BWE events (2007-2019)...")
    tank = pd.read_csv(RAW / "nbic_tank_level_ballast.csv", low_memory=False,
                       usecols=["BWE_Lat", "BWE_Lon", "BWE_MT", "Arrival_Date", "Arrival_Country"])
    tank = tank[tank["Arrival_Country"] == "US"]  # US-bound vessels only (matches 4_particle_tracking.py)
    tank = tank.rename(columns={"BWE_Lat": "lat", "BWE_Lon": "lon", "BWE_MT": "mt"})
    tank["year"] = pd.to_numeric(tank["Arrival_Date"].str[:4], errors="coerce")
    tank = tank.dropna(subset=["lat", "lon", "year", "mt"])
    tank = tank[(tank["lat"].abs() <= 90) & (tank["lon"].abs() <= 180)]
    tank = tank[(tank["lat"] >= BBOX_LAT[0]) & (tank["lat"] <= BBOX_LAT[1]) &
                (tank["lon"] >= BBOX_LON[0]) & (tank["lon"] <= BBOX_LON[1])]
    tank = tank[(tank["year"] >= YEAR_MIN) & (tank["year"] <= YEAR_MAX)]
    tank = tank.reset_index(drop=True)
    print(f"  BWE events: {len(tank):,} (2007-2019)")
    print(f"  By period: 2007-2015: {(tank['year'] <= 2015).sum():,}, "
          f"2016-2019: {(tank['year'] > 2015).sum():,}")
    return tank


def load_current_field():
    """Load HYCOM monthly climatology (same as 4_particle_tracking.py)."""
    hycom_path = RAW / "HYCOM" / "hycom_caribbean_clim.nc"
    print(f"  Loading HYCOM currents from {hycom_path.name}...")
    ds = xr.open_dataset(hycom_path)
    u_var = "um" if "um" in ds else "u"
    v_var = "vm" if "vm" in ds else "v"
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    if lons.max() > 180:
        lons = np.where(lons > 180, lons - 360, lons)
        lon_sort = np.argsort(lons)
        lons = lons[lon_sort]
    else:
        lon_sort = None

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
        u_interps[m] = RegularGridInterpolator((lats, lons), u_d,
                                                bounds_error=False, fill_value=0.0)
        v_interps[m] = RegularGridInterpolator((lats, lons), v_d,
                                                bounds_error=False, fill_value=0.0)
    ds.close()
    print(f"  Current field: {len(lats)} x {len(lons)}, 12 months")
    return {"u": u_interps, "v": v_interps, "lats": lats, "lons": lons}


def simulate_particles(bwe_events, current_field):
    """Simulate particle drift for all BWE events. Cache results.

    Smart caching: reuses existing 2007-2015 particles from particle_finals.npz
    and only simulates new 2016-2019 events, then concatenates.
    """
    cache_path = PROCESSED / "particle_finals_2007_2019.npz"
    if cache_path.exists():
        print(f"  Particle cache found: {cache_path.name}")
        data = np.load(cache_path)
        return data["final_lats"], data["final_lons"], data["event_indices"]

    # Check for existing 2007-2015 cache
    old_cache = PROCESSED / "particle_finals.npz"
    old_events = bwe_events[bwe_events["year"] <= 2015]
    new_events = bwe_events[bwe_events["year"] > 2015]

    if old_cache.exists() and len(old_events) > 0:
        print(f"  Reusing 2007-2015 particle cache ({old_cache.name})")
        old_data = np.load(old_cache)
        old_lats = old_data["final_lats"]
        old_lons = old_data["final_lons"]
        old_idx = old_data["event_indices"]
        print(f"  Existing particles: {len(old_lats):,} (2007-2015)")

        if len(new_events) == 0:
            np.savez_compressed(cache_path,
                                final_lats=old_lats, final_lons=old_lons,
                                event_indices=old_idx)
            return old_lats, old_lons, old_idx

        print(f"  Simulating {len(new_events):,} NEW events (2016-2019) × {N_PARTICLES} particles...")
        print(f"  Duration: {DURATION_DAYS} days, K_h={K_H}, dt={DT_HOURS}h")
        events_to_simulate = new_events
    else:
        print(f"  No existing cache — simulating ALL {len(bwe_events):,} events...")
        print(f"  Duration: {DURATION_DAYS} days, K_h={K_H}, dt={DT_HOURS}h")
        print(f"  This will take several hours...")
        old_lats, old_lons, old_idx = None, None, None
        events_to_simulate = bwe_events

    rng = np.random.default_rng(42)
    dt_s = DT_HOURS * 3600
    n_steps = int(DURATION_DAYS * 24 / DT_HOURS)

    all_lats, all_lons, all_idx = [], [], []
    t0 = time.time()

    for i, row in events_to_simulate.iterrows():
        lat0 = row["lat"]
        lon0 = row["lon"]
        month0 = int(row.get("month", 6))

        cur_lat = lat0 + rng.uniform(-PERTURBATION_DEG, PERTURBATION_DEG, N_PARTICLES)
        cur_lon = lon0 + rng.uniform(-PERTURBATION_DEG, PERTURBATION_DEG, N_PARTICLES)

        for step in range(n_steps):
            day = step * DT_HOURS / 24
            month = ((month0 - 1) + int(day // 30)) % 12 + 1
            pts = np.column_stack([cur_lat, cur_lon])
            u = current_field["u"][month](pts)
            v = current_field["v"][month](pts)
            cos_lat = np.maximum(np.cos(np.radians(cur_lat)), 0.01)
            cur_lon += u * dt_s / (111320.0 * cos_lat)
            cur_lat += v * dt_s / 110540.0
            noise = np.sqrt(2 * K_H * dt_s)
            cur_lon += noise * rng.standard_normal(N_PARTICLES) / (111320.0 * cos_lat)
            cur_lat += noise * rng.standard_normal(N_PARTICLES) / 110540.0
            cur_lat = np.clip(cur_lat, BBOX_LAT[0] - 5, BBOX_LAT[1] + 5)
            cur_lon = np.clip(cur_lon, BBOX_LON[0] - 10, BBOX_LON[1] + 10)

        all_lats.append(cur_lat)
        all_lons.append(cur_lon)
        all_idx.append(np.full(N_PARTICLES, i, dtype=np.int32))

        if (i + 1) % 10000 == 0:
            elapsed = time.time() - t0
            pct = 100 * (i + 1) / len(bwe_events)
            eta = elapsed / pct * (100 - pct) / 60
            print(f"    {i+1:,}/{len(bwe_events):,} ({pct:.1f}%), "
                  f"elapsed {elapsed/60:.0f}min, ETA {eta:.0f}min")

    new_lats = np.concatenate(all_lats)
    new_lons = np.concatenate(all_lons)
    new_idx = np.concatenate(all_idx)
    elapsed = (time.time() - t0) / 60
    print(f"  New particles: {len(new_lats):,} ({elapsed:.0f}min)")

    # Concatenate with old if applicable
    if old_lats is not None:
        final_lats = np.concatenate([old_lats, new_lats])
        final_lons = np.concatenate([old_lons, new_lons])
        final_idx = np.concatenate([old_idx, new_idx])
        print(f"  Combined: {len(final_lats):,} particles (2007-2019)")
    else:
        final_lats, final_lons, final_idx = new_lats, new_lons, new_idx

    np.savez_compressed(cache_path,
                        final_lats=final_lats,
                        final_lons=final_lons,
                        event_indices=final_idx)
    print(f"  Saved: {cache_path.name} ({len(final_lats):,} particles)")

    return final_lats, final_lons, final_idx


def assign_particles_to_segments(segments, final_lats, final_lons, event_indices, bwe_events):
    """Assign particles to transit-country segments and compute drift-weighted BWE."""
    print("\n  Assigning particles to segments...")

    SJOIN_BATCH = 500_000
    all_results = []
    n_total = len(final_lats)

    for start in range(0, n_total, SJOIN_BATCH):
        end = min(start + SJOIN_BATCH, n_total)
        pts = gpd.GeoDataFrame(
            {"event_idx": event_indices[start:end]},
            geometry=gpd.points_from_xy(final_lons[start:end], final_lats[start:end]),
            crs="EPSG:4326")
        joined = gpd.sjoin_nearest(pts, segments[["segment_id", "geometry"]],
                                    how="inner", max_distance=1.0)
        joined = joined[~joined.index.duplicated(keep="first")]
        counts = joined.groupby(["event_idx", "segment_id"]).size().reset_index(name="n_particles")
        all_results.append(counts)
        print(f"    Batch {end:,}/{n_total:,}")

    drift_df = pd.concat(all_results, ignore_index=True)
    drift_df = drift_df.groupby(["event_idx", "segment_id"])["n_particles"].sum().reset_index()
    drift_df["drift_weight"] = drift_df["n_particles"] / N_PARTICLES

    # Merge volume and year
    drift_df["volume_mt"] = bwe_events.loc[drift_df["event_idx"].values, "mt"].values
    drift_df["year"] = bwe_events.loc[drift_df["event_idx"].values, "year"].values.astype(int)

    # Drift-weighted BWE per segment-year (thousands MT)
    drift_df["weighted_bwe"] = drift_df["drift_weight"] * drift_df["volume_mt"] / 1000

    treat = drift_df.groupby(["segment_id", "year"]).agg(
        bwe_drift=("weighted_bwe", "sum"),
    ).reset_index()

    print(f"  Segment-years with treatment: {len(treat):,}")
    print(f"  Mean BWE_drift: {treat['bwe_drift'].mean():.4f}")
    return treat


def assign_ias_to_segments(segments):
    """Assign WRiMS IAS to transit-country segments (2007-2019)."""
    print("\n  Assigning IAS to segments (2007-2019)...")

    isr = pd.read_csv(PROCESSED / "IS_region_total.csv")
    isr = isr[(isr["date_year"] >= YEAR_MIN) & (isr["date_year"] <= YEAR_MAX)]
    isr = isr[(isr["decimalLatitude"] >= BBOX_LAT[0]) &
              (isr["decimalLatitude"] <= BBOX_LAT[1]) &
              (isr["decimalLongitude"] >= BBOX_LON[0]) &
              (isr["decimalLongitude"] <= BBOX_LON[1])]
    isr = isr[isr["mean_bathymetry"].abs() <= 200].copy()
    print(f"  IAS records (coastal, 2007-2019): {len(isr):,}")

    # Exclude US EEZ
    ias_gdf = gpd.GeoDataFrame(
        isr, geometry=gpd.points_from_xy(isr["decimalLongitude"], isr["decimalLatitude"]),
        crs="EPSG:4326")
    eez = gpd.read_file(RAW / "marine_eez_world.gpkg")
    us_eez = eez[eez["ISO_Ter1"] == "USA"]
    in_us = gpd.sjoin(ias_gdf, us_eez[["geometry"]], how="inner", predicate="within")
    ias_gdf = ias_gdf[~ias_gdf.index.isin(set(in_us.index))]
    print(f"  After excluding US EEZ: {len(ias_gdf):,}")

    # Assign to segments
    joined = gpd.sjoin_nearest(ias_gdf, segments[["segment_id", "geometry"]],
                                how="inner", max_distance=1.0)
    joined = joined[~joined.index.duplicated(keep="first")]
    print(f"  Assigned to segments: {len(joined):,}")
    return joined


def assign_monitoring_to_segments(segments):
    """Assign ALL OBIS records (marine + brackish, 2007-2019) to segments.

    Builds the monitoring denominator: n_native (non-WRiMS records) per segment-year.
    Segments with n_native=0 are considered unmonitored and excluded.
    """
    print("\n  Assigning ALL OBIS monitoring records to segments (2007-2019)...")

    obis_path = PROCESSED / "obis_all_caribbean_2019.csv"
    if not obis_path.exists():
        print(f"  WARNING: {obis_path.name} not found — skipping monitoring filter")
        return None

    obis = pd.read_csv(obis_path)
    obis = obis[(obis["date_year"] >= YEAR_MIN) & (obis["date_year"] <= YEAR_MAX)]
    # Coastal filter
    obis = obis[obis["mean_bathymetry"].abs() <= 200].copy()
    print(f"  OBIS records (coastal, 2007-2019): {len(obis):,}")

    obis_gdf = gpd.GeoDataFrame(
        obis, geometry=gpd.points_from_xy(obis["decimalLongitude"], obis["decimalLatitude"]),
        crs="EPSG:4326")

    # Exclude US EEZ
    eez = gpd.read_file(RAW / "marine_eez_world.gpkg")
    us_eez = eez[eez["ISO_Ter1"] == "USA"]
    in_us = gpd.sjoin(obis_gdf, us_eez[["geometry"]], how="inner", predicate="within")
    obis_gdf = obis_gdf[~obis_gdf.index.isin(set(in_us.index))]
    print(f"  After excluding US EEZ: {len(obis_gdf):,}")

    # Assign to segments (batched for memory)
    BATCH = 500_000
    all_joined = []
    for start in range(0, len(obis_gdf), BATCH):
        end = min(start + BATCH, len(obis_gdf))
        batch = obis_gdf.iloc[start:end]
        joined = gpd.sjoin_nearest(batch, segments[["segment_id", "geometry"]],
                                    how="inner", max_distance=1.0)
        joined = joined[~joined.index.duplicated(keep="first")]
        all_joined.append(joined[["segment_id", "date_year", "wrims", "n_records"]])
        print(f"    Batch {end:,}/{len(obis_gdf):,}")

    monitoring = pd.concat(all_joined, ignore_index=True)

    # Compute n_native (non-WRiMS) per segment-year
    monitoring["wrims"] = monitoring["wrims"].fillna(0).astype(int)
    native = monitoring[monitoring["wrims"] == 0].groupby(
        ["segment_id", "date_year"])["n_records"].sum().reset_index(name="n_native")
    native = native.rename(columns={"date_year": "year"})
    native["log_n_native"] = np.log(native["n_native"].clip(lower=1))

    print(f"  Monitored segment-years (n_native > 0): {(native['n_native'] > 0).sum():,}")
    print(f"  Total segment-years: {len(native):,}")

    return native


def build_panel(ias_joined, treat, segments, monitoring=None):
    """Build estimation panel at segment-species-year level."""
    print("\n  Building unified panel (2007-2019)...")

    ias_agg = ias_joined.groupby(["segment_id", "species", "date_year"]).agg(
        occurence=("species", "size"),
        mean_sst=("mean_sst", "mean"),
    ).reset_index().rename(columns={"date_year": "year"})

    panel = ias_agg.merge(segments[["segment_id", "iso3", "has_port"]], on="segment_id", how="left")
    panel = panel.merge(treat, on=["segment_id", "year"], how="left")
    panel["bwe_drift"] = panel["bwe_drift"].fillna(0)
    panel["policy"] = (panel["year"] >= 2012).astype(int)
    panel["policy_x_bwe_drift"] = panel["policy"] * panel["bwe_drift"]

    # Apply monitoring filter: keep only segment-years where monitoring detected native species
    if monitoring is not None:
        monitored = set(zip(monitoring[monitoring["n_native"] > 0]["segment_id"],
                            monitoring[monitoring["n_native"] > 0]["year"]))
        before = len(panel)
        panel = panel[panel.apply(lambda r: (r["segment_id"], r["year"]) in monitored, axis=1)]
        print(f"  Monitoring filter: {before:,} -> {len(panel):,} obs "
              f"({before - len(panel):,} unmonitored dropped)")
        # Merge log_n_native for robustness control
        panel = panel.merge(monitoring[["segment_id", "year", "log_n_native"]],
                            on=["segment_id", "year"], how="left")
    else:
        print(f"  No monitoring filter applied")

    # Shannon at segment-year (with persistence filter: species must appear in >= 2 years)
    def _shannon(group):
        counts = group["occurence"].values
        total = counts.sum()
        if total == 0 or len(counts) <= 1:
            return 0.0
        p = counts / total
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    # Persistence filter: only species observed at a segment in >= 2 distinct years
    n_years = panel.groupby(["segment_id", "species"])["year"].transform("nunique")
    persistent = panel[n_years >= 2].copy()
    print(f"  Persistence filter: {len(panel):,} -> {len(persistent):,} obs "
          f"({len(panel) - len(persistent):,} transient species-obs dropped)")
    sy_sha = persistent.groupby(["segment_id", "year"]).apply(_shannon).reset_index(name="shannon")

    # New arrivals
    first_yr = panel.groupby(["segment_id", "species"])["year"].min().reset_index(name="first_year")
    panel = panel.merge(first_yr, on=["segment_id", "species"], how="left")
    panel["is_new"] = (panel["year"] == panel["first_year"]).astype(int)
    sy_na = panel.groupby(["segment_id", "year"])["is_new"].sum().reset_index(name="new_arrivals")

    # Segment-year aggregation
    sy = panel.groupby(["segment_id", "year"]).agg(
        bwe_drift=("bwe_drift", "first"),
        policy_x_bwe_drift=("policy_x_bwe_drift", "first"),
        mean_sst=("mean_sst", "mean"),
        iso3=("iso3", "first"),
        policy=("policy", "first"),
    ).reset_index()
    sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_na, on=["segment_id", "year"], how="left")

    # Save
    panel.to_csv(PROCESSED / "D1_unified_segment_data.csv", index=False)
    print(f"  Panel: {len(panel):,} obs (species-level)")
    print(f"  Segments: {panel['segment_id'].nunique()}")
    print(f"  Countries: {panel['iso3'].nunique()}")
    print(f"  Years: {sorted(panel['year'].unique())}")
    return panel, sy


def estimate_and_output(panel, sy):
    """Estimate PPML and produce table + event study."""
    import pyfixest as pf

    print("\n" + "=" * 70)
    print("  ESTIMATION: Unified D1 (2007-2019)")
    print("=" * 70)

    treat_var = "policy_x_bwe_drift"
    xvars = [treat_var, "bwe_drift", "mean_sst"]
    fe_occ = "segment_id + year + species"
    fe_py = "segment_id + year"

    # --- Main table ---
    print("\n--- Occurrence ---")
    res_occ = pf.fepois(f"occurence ~ {' + '.join(xvars)} | {fe_occ}",
                         data=panel, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
    c, s, p = res_occ.coef()[treat_var], res_occ.se()[treat_var], res_occ.pvalue()[treat_var]
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  coef={c:.4f} ({s:.4f}) {star}, N={res_occ._N}")

    sha_data = sy.dropna(subset=["shannon"] + xvars)
    sha_data = sha_data[sha_data["shannon"] > 0]
    print("\n--- Shannon ---")
    res_sha = pf.fepois(f"shannon ~ {' + '.join(xvars)} | {fe_py}",
                         data=sha_data, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
    c, s, p = res_sha.coef()[treat_var], res_sha.se()[treat_var], res_sha.pvalue()[treat_var]
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  coef={c:.4f} ({s:.4f}) {star}, N={res_sha._N}")

    na_data = sy.dropna(subset=["new_arrivals"] + xvars)
    print("\n--- New Arrivals ---")
    res_na = pf.fepois(f"new_arrivals ~ {' + '.join(xvars)} | {fe_py}",
                        data=na_data, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
    c, s, p = res_na.coef()[treat_var], res_na.se()[treat_var], res_na.pvalue()[treat_var]
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    print(f"  coef={c:.4f} ({s:.4f}) {star}, N={res_na._N}")

    # --- Build table ---
    def _star(pval):
        if pval < 0.01: return r"\sym{***}"
        if pval < 0.05: return r"\sym{**}"
        if pval < 0.10: return r"\sym{*}"
        return ""

    def _cell(model, var):
        if var not in model._coefnames: return ("", "")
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
        c1, s1 = _cell(res_occ, var)
        c2, s2 = _cell(res_na, var)
        c3, s3 = _cell(res_sha, var)
        lines.append(f"{label}&{c1:>21s}&{c2:>21s}&{c3:>21s}\\\\")
        lines.append(f"            &{s1:>21s}&{s2:>21s}&{s3:>21s}\\\\")

    lines.append("[0.5em]")
    lines.append(f"Observations&{res_occ._N:>21,}&{res_na._N:>21,}&{res_sha._N:>21,}\\\\")
    lines.append(f"Mean dep.\\ var.&{panel['occurence'].mean():>21.3f}"
                 f"&{na_data['new_arrivals'].mean():>21.3f}"
                 f"&{sha_data['shannon'].mean():>21.3f}\\\\")
    lines.append(f"Clusters&{panel['iso3'].nunique():>21d}"
                 f"&{na_data['iso3'].nunique():>21d}"
                 f"&{sha_data['iso3'].nunique():>21d}\\\\")
    lines.append(r"\hline")
    lines.append(r"Segment FE            &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Year FE               &    \cmark{}&    \cmark{}&    \cmark{}\\")
    lines.append(r"Species FE            &    \cmark{}&            &            \\")
    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"% Unified D1 analysis 2007-2019. Same Lagrangian method as baseline.")
    lines.append(r"% Treatment: Post2012 x BWE_drift. Controls: BWE_drift level, SST.")

    (TAB / "9_tab_unified_D1.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Saved: 9_tab_unified_D1.tex")

    # --- Event studies (all 3 outcomes) ---
    print("\n--- Event studies (2007-2019) ---")

    # Create year interactions for species-level data (occurrence)
    for yr in ES_YEARS:
        panel[f"bwe_x_{yr}"] = (panel["year"] == yr).astype(float) * panel["bwe_drift"]

    # Create year interactions for segment-year data (Shannon, New Arrivals)
    for yr in ES_YEARS:
        sy[f"bwe_x_{yr}"] = (sy["year"] == yr).astype(float) * sy["bwe_drift"]

    year_vars = [f"bwe_x_{yr}" for yr in ES_YEARS]
    xvars_es = ["bwe_drift", "mean_sst"] + year_vars

    def extract_es(model):
        rows = []
        for yr in ES_YEARS:
            key = f"bwe_x_{yr}"
            if key in model._coefnames:
                b = model.coef()[key]
                s = model.se()[key]
                rows.append({"year": yr, "coef": b, "ci_lo": b - 1.96*s, "ci_hi": b + 1.96*s})
        rows.append({"year": REF_YEAR, "coef": 0, "ci_lo": 0, "ci_hi": 0})
        return pd.DataFrame(rows).sort_values("year")

    # Occurrence ES (segment-species-year, segment + year + species FE)
    try:
        print("  Occurrence ES...")
        m_es_occ = pf.fepois(f"occurence ~ {' + '.join(xvars_es)} | {fe_occ}",
                              data=panel, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        es_occ = extract_es(m_es_occ)
        print(f"    Done (N={m_es_occ._N})")
    except Exception as e:
        print(f"    Occurrence ES failed: {e}")
        es_occ = None

    # New Arrivals ES (segment-year, segment + year FE, NO persistence filter)
    try:
        print("  New Arrivals ES...")
        na_es = sy.dropna(subset=["new_arrivals", "bwe_drift", "mean_sst"])
        m_es_na = pf.fepois(f"new_arrivals ~ {' + '.join(xvars_es)} | {fe_py}",
                             data=na_es, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        es_na = extract_es(m_es_na)
        print(f"    Done (N={m_es_na._N})")
    except Exception as e:
        print(f"    New Arrivals ES failed: {e}")
        es_na = None

    # Shannon ES (segment-year, segment + year FE, persistence-filtered)
    try:
        print("  Shannon ES...")
        sha_es = sy.dropna(subset=["shannon", "bwe_drift", "mean_sst"])
        sha_es = sha_es[sha_es["shannon"] > 0]
        m_es_sha = pf.fepois(f"shannon ~ {' + '.join(xvars_es)} | {fe_py}",
                              data=sha_es, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        es_sha = extract_es(m_es_sha)
        print(f"    Done (N={m_es_sha._N})")
    except Exception as e:
        print(f"    Shannon ES failed: {e}")
        es_sha = None

    # 2-panel figure: New Arrivals + Shannon
    es_2panel = [("New Arrivals", es_na), ("Shannon H'", es_sha)]
    valid_2 = [(title, es) for title, es in es_2panel if es is not None]

    if len(valid_2) == 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        for ax, (title, es) in zip([ax1, ax2], valid_2):
            ax.errorbar(es["year"], es["coef"],
                         yerr=[es["coef"] - es["ci_lo"], es["ci_hi"] - es["coef"]],
                         fmt="o-", color="steelblue", markersize=5, capsize=3, linewidth=1.5)
            ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
            ax.axvline(2011.5, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
            ax.axvline(2015, color="#4d9221", linewidth=1.0, linestyle="--", alpha=0.7,
                       label="BWTS adoption")
            ax.set_xlabel("Year")
            ax.set_title(title)
            ax.set_xticks(range(YEAR_MIN, YEAR_MAX + 1))
            ax.tick_params(axis="x", rotation=45)

        ax1.set_ylabel(r"Coefficient on BWE$^{drift}$ $\times$ Year")
        ax2.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        plt.savefig(FIG / "9_es_unified.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"\n  Saved: 9_es_unified.png")

    # Print all ES coefficients
    all_es = [("Occurrence", es_occ), ("New Arrivals", es_na), ("Shannon H'", es_sha)]
    for title, es in all_es:
        if es is not None:
            print(f"\n  {title} event study:")
            for _, row in es.iterrows():
                yr = int(row["year"])
                if yr == REF_YEAR:
                    print(f"    {yr}: (reference)")
                else:
                    star = " *" if (row["ci_lo"] > 0 or row["ci_hi"] < 0) else ""
                    print(f"    {yr}: {row['coef']:.4f} [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]{star}")

    return res_occ, res_sha, res_na


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 70)
    print("  9_unified_lagrangian.py — Unified D1 Analysis (2007-2019)")
    print("  NEW ANALYSIS — does not modify existing outputs")
    print("=" * 70)

    # Step 1: Load segments (existing, unchanged)
    seg_path = PROCESSED / "coastal_segments.gpkg"
    segments = gpd.read_file(seg_path)
    segments = segments[segments["iso3"].isin(NEIGHBOR_ISO3)].copy()
    print(f"  Segments: {len(segments)}, Countries: {segments['iso3'].nunique()}")

    # Step 2: Load BWE events (2007-2019)
    bwe = load_bwe_events()

    # Add month for particle advection
    bwe["month"] = pd.to_datetime(bwe["Arrival_Date"], errors="coerce").dt.month
    bwe["month"] = bwe["month"].fillna(6).astype(int)

    # Step 3: Particle simulation (or load cache)
    current_field = load_current_field()
    final_lats, final_lons, event_indices = simulate_particles(bwe, current_field)
    del current_field  # free memory

    # Step 4: Assign particles to segments
    treat = assign_particles_to_segments(segments, final_lats, final_lons, event_indices, bwe)
    del final_lats, final_lons, event_indices  # free memory

    # Step 5: Assign IAS to segments (2007-2019)
    ias = assign_ias_to_segments(segments)

    # Step 5b: Assign monitoring data to segments (2007-2019)
    monitoring = assign_monitoring_to_segments(segments)

    # Step 6: Build panel (with monitoring filter)
    panel, sy = build_panel(ias, treat, segments, monitoring=monitoring)

    # Step 7: Estimate
    res_occ, res_sha, res_na = estimate_and_output(panel, sy)

    elapsed = (time.time() - t0) / 60
    print(f"\n{'=' * 70}")
    print(f"  9_unified_lagrangian.py complete in {elapsed:.1f} minutes")
    print(f"{'=' * 70}")
