"""
placebo_rotate.py
=================
Current-field rotation placebo (Ellison-Glaeser-style dartboard for physics).

Rotates the HYCOM monthly climatology by 180 degrees (negates u and v
components) and re-runs the full Lagrangian pipeline on the same BWE events.
This breaks the physical linkage between exchange locations and coastal
segments while preserving event counts, yearly totals, segment geography,
and particle-advection machinery.

What this tests: whether the specific HYCOM current field — the thing that
makes the Lagrangian construction a genuine treatment rather than a
distance-weighted proximity index — is load-bearing for the main result.
If the post-2012 coefficient collapses under rotated currents, the drift
channel is what the paper is identifying. If it survives, the coefficient
is driven by something other than the physical drift pathway.

Standalone: this script reuses only low-level primitives from
lagrangian_utils.py and re-implements the minimal advection loop and
segment-assignment needed. It writes to SEPARATE cache paths
(particle_finals_rotated.npz, drift_weights_rotated.parquet) so the
baseline pipeline caches are never touched.

Reads : Data/Raw/nbic_tank_level_ballast.csv
        Data/Raw/HYCOM/hycom_caribbean_clim.nc
        Data/Processed/coastal_segments.gpkg
        Data/Processed/D1_segment_IAS.csv
Writes: Data/Processed/particle_finals_rotated.npz
        Data/Processed/drift_weights_rotated.parquet
        Output/Appendix/placebo_rotate_macros.tex

Runtime: ~3-4 hours cold (particle advection dominates). Cached after
the first full run.

Usage:
    python Code/placebo_rotate.py

IMPORTANT: does NOT overwrite the baseline particle_finals.npz or
drift_weights.parquet. Julie's verification run remains unaffected.
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import pyfixest as pf

from lagrangian_utils import (
    load_current_field, advect_particles,
    N_PARTICLES, DURATION_DAYS, DT_HOURS, K_H, PERTURBATION_DEG,
    BBOX_LAT, BBOX_LON,
)

warnings.filterwarnings("ignore", message=".*singleton.*")
warnings.filterwarnings("ignore", message=".*SettingWithCopy.*")

ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX  = ROOT / "Output" / "Appendix"
APPENDIX.mkdir(parents=True, exist_ok=True)

YEAR_MIN = 2007
YEAR_MAX = 2019
SEED = 42
CLUSTER = "country_basin"
SJOIN_MAX_DEG = 1.0  # pinned to 2_build_panels.py's value (~111 km @ equator)
SJOIN_BATCH   = 500_000  # matches 2_build_panels.py — prevents OOM on 63M particles

# Dedicated cache paths for the rotation placebo — never collide with baseline.
PART_CACHE = PROCESSED / "particle_finals_rotated.npz"
DW_CACHE   = PROCESSED / "drift_weights_rotated.parquet"

print("=" * 70)
print("  placebo_rotate.py — rotated-currents placebo (180 degree rotation)")
print("=" * 70)


# ==============================================================================
# 1. Load and filter BWE events (replicated from 2_build_panels.py)
# ==============================================================================
def filter_bwe_events():
    print("\n[1] Loading BWE events...")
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
        & tank["BWE_Lat"].notna() & tank["BWE_Lon"].notna()
        & (tank["year"] >= YEAR_MIN) & (tank["year"] <= YEAR_MAX)
        & (tank["BWE_Lat"] >= BBOX_LAT[0]) & (tank["BWE_Lat"] <= BBOX_LAT[1])
        & (tank["BWE_Lon"] >= BBOX_LON[0]) & (tank["BWE_Lon"] <= BBOX_LON[1])
    ].copy()
    arrival_month = pd.to_datetime(tank.loc[bwe.index, "Arrival_Date"],
                                    errors="coerce").dt.month
    bwe["bwe_month"] = bwe["bwe_month"].fillna(arrival_month).fillna(6).astype(int)
    bwe["BWE_MT"] = bwe["BWE_MT"].fillna(0)
    bwe = bwe[["BWE_Lat", "BWE_Lon", "BWE_MT", "year", "bwe_month"]].reset_index(drop=True)
    print(f"    BWE events: {len(bwe):,}, total volume {bwe['BWE_MT'].sum()/1e6:.1f} M MT")
    return bwe


# ==============================================================================
# 2. Rotate HYCOM currents 180 degrees
# ==============================================================================
def load_rotated_current_field(nc_path):
    """Load HYCOM and negate u,v so every current vector points in the
    opposite direction. Magnitudes preserved; physical causation broken."""
    cf = load_current_field(nc_path)
    print("    Rotating currents 180 degrees (negating u and v)...")
    for m in range(1, 13):
        # RegularGridInterpolator stores data in `.values`; negate in place.
        # scipy >= 0.14 reads self.values at call time, so this works, but
        # the pre-flight check below verifies the rotation actually took.
        cf["u"][m].values = -cf["u"][m].values
        cf["v"][m].values = -cf["v"][m].values
    # Pre-flight rotation sanity check: probe three (lat, lon) points in
    # three months and verify that the rotated interpolator returns -1x
    # the raw interpolator. Catches silent scipy-API-change failures in
    # seconds instead of wasting 3+ hours on advection through un-rotated
    # currents.
    raw_cf = load_current_field(nc_path)
    _probe_pts = np.array([[15.0, -80.0], [20.0, -75.0], [25.0, -90.0]])
    for m in (1, 6, 12):
        u_raw = raw_cf["u"][m](_probe_pts)
        u_rot = cf["u"][m](_probe_pts)
        v_raw = raw_cf["v"][m](_probe_pts)
        v_rot = cf["v"][m](_probe_pts)
        assert np.allclose(u_rot, -u_raw, atol=1e-9), \
            f"Rotation failed (u, month {m}): {u_raw} vs {u_rot}"
        assert np.allclose(v_rot, -v_raw, atol=1e-9), \
            f"Rotation failed (v, month {m}): {v_raw} vs {v_rot}"
    del raw_cf
    print("    Rotation verified at 3 probe points x 3 months.")
    return cf


# ==============================================================================
# 3. Particle advection with cache (replicated from 2_build_panels.py)
# ==============================================================================
def advect_all(bwe_events, current_field):
    if PART_CACHE.exists():
        data = np.load(PART_CACHE)
        if (len(data["bwe_lats"]) == len(bwe_events)
                and np.allclose(data["bwe_lats"], bwe_events["BWE_Lat"].values, atol=1e-6)
                and np.allclose(data["bwe_lons"], bwe_events["BWE_Lon"].values, atol=1e-6)):
            print(f"    Cache validated: {PART_CACHE.name}")
            return data["final_lats"], data["final_lons"], data["event_indices"]
        print(f"    Cache signature mismatch: rebuilding {PART_CACHE.name}")

    print(f"\n[2] Advecting {len(bwe_events):,} events * {N_PARTICLES} particles "
          f"for {DURATION_DAYS} days (rotated field)")
    rng = np.random.default_rng(SEED)
    total = len(bwe_events) * N_PARTICLES
    final_lats = np.zeros(total)
    final_lons = np.zeros(total)
    event_idx = np.zeros(total, dtype=np.int32)

    t0 = time.time()
    pos = 0
    # enumerate guarantees pos_i is the POSITION in the loop (not the DataFrame
    # index label), so event_idx stays 0..N-1 even if bwe_events' index is
    # non-canonical due to upstream filtering.
    for pos_i, (_, row) in enumerate(bwe_events.iterrows()):
        finals = advect_particles(
            row["BWE_Lat"], row["BWE_Lon"], int(row["bwe_month"]),
            current_field, rng,
            n_particles=N_PARTICLES, duration_days=DURATION_DAYS,
            dt_hours=DT_HOURS, k_h=K_H,
            perturbation_deg=PERTURBATION_DEG,
            bbox_lat=BBOX_LAT, bbox_lon=BBOX_LON,
        )
        final_lats[pos:pos + N_PARTICLES] = finals[:, 0]
        final_lons[pos:pos + N_PARTICLES] = finals[:, 1]
        event_idx[pos:pos + N_PARTICLES] = pos_i
        pos += N_PARTICLES
        if (pos_i + 1) % 1000 == 0:
            el = (time.time() - t0) / 60
            eta = el * (len(bwe_events) - pos_i - 1) / (pos_i + 1)
            print(f"    {pos_i+1:>6}/{len(bwe_events)}  "
                  f"elapsed {el:.1f} min, ETA {eta:.1f} min")

    np.savez(PART_CACHE,
             final_lats=final_lats, final_lons=final_lons,
             event_indices=event_idx,
             bwe_lats=bwe_events["BWE_Lat"].values,
             bwe_lons=bwe_events["BWE_Lon"].values)
    print(f"    Saved {PART_CACHE.name}")
    return final_lats, final_lons, event_idx


# ==============================================================================
# 4. Spatial join particles → segments, aggregate to segment-year drift
# ==============================================================================
def compute_drift(bwe_events, segments, final_lats, final_lons, event_idx):
    """Batched sjoin + aggregation. Output is segment-year bwe_drift in
    THOUSANDS OF MT (matches 2_build_panels.py's D1_segment_BWE scaling)."""
    if DW_CACHE.exists():
        df = pd.read_parquet(DW_CACHE)
        print(f"    Cache validated: {DW_CACHE.name} ({len(df):,} rows)")
        # Paranoid check: bwe_drift should be in 1000s of MT (post-rescaling)
        if df["bwe_drift"].max() > 1e6:
            print(f"    WARNING: cached bwe_drift max={df['bwe_drift'].max():.0f} "
                  f"looks unrescaled. Deleting and rebuilding.")
            DW_CACHE.unlink()
        else:
            return df

    print(f"\n[3] Spatial join {len(final_lats):,} particles to "
          f"{len(segments):,} segments (batched, batch={SJOIN_BATCH:,})")
    t0 = time.time()
    seg_geo = segments[["segment_id", "geometry"]].copy()
    n_total = len(final_lats)
    all_counts = []
    for batch_start in range(0, n_total, SJOIN_BATCH):
        batch_end = min(batch_start + SJOIN_BATCH, n_total)
        particles_gdf = gpd.GeoDataFrame(
            {"event_idx": event_idx[batch_start:batch_end]},
            geometry=gpd.points_from_xy(
                final_lons[batch_start:batch_end],
                final_lats[batch_start:batch_end]),
            crs="EPSG:4326",
        )
        matched = gpd.sjoin_nearest(particles_gdf, seg_geo,
                                     how="inner",
                                     max_distance=SJOIN_MAX_DEG)
        if len(matched) > 0:
            bc = (matched.groupby(["event_idx", "segment_id"]).size()
                  .reset_index(name="n_particles"))
            all_counts.append(bc)
        el = time.time() - t0
        print(f"    joined {batch_end:,}/{n_total:,} particles ({el:.0f}s)")

    if not all_counts:
        print("    WARNING: no particles assigned to any segment.")
        drift_df = pd.DataFrame(columns=["segment_id", "year",
                                          "bwe_drift", "n_bwe_events_drift"])
        drift_df.to_parquet(DW_CACHE, index=False)
        return drift_df

    counts = pd.concat(all_counts, ignore_index=True)
    # Consolidate across batch boundaries (a single event can span two batches)
    counts = (counts.groupby(["event_idx", "segment_id"])
              .agg(n_particles=("n_particles", "sum"))
              .reset_index())
    counts["weight"] = counts["n_particles"] / N_PARTICLES

    bwe_ref = bwe_events.reset_index().rename(columns={"index": "event_idx"})
    counts = counts.merge(bwe_ref[["event_idx", "BWE_MT", "year"]],
                          on="event_idx", how="left")
    counts["drift_volume_MT"] = counts["weight"] * counts["BWE_MT"]

    # Segment-year aggregation; bwe_drift in thousands of MT (matches baseline).
    drift_df = (counts.groupby(["segment_id", "year"])
                .agg(drift_MT=("drift_volume_MT", "sum"),
                     n_bwe_events_drift=("event_idx", "nunique"))
                .reset_index())
    drift_df["bwe_drift"] = drift_df["drift_MT"] / 1e3
    drift_df = drift_df.drop(columns=["drift_MT"])
    drift_df.to_parquet(DW_CACHE, index=False)
    print(f"    Saved {DW_CACHE.name} ({len(drift_df):,} segment-years, "
          f"bwe_drift max={drift_df['bwe_drift'].max():.1f} [thousand MT])")
    return drift_df


# ==============================================================================
# 5. Build the rotated-placebo panel and estimate Equation 1
# ==============================================================================
def estimate_placebo(drift_df, segments):
    print("\n[4] Building the placebo estimation panel")
    # bwe_drift is ALREADY in thousands of MT (rescaled inside compute_drift).
    # Do NOT divide again here.
    nonzero_share = (drift_df["bwe_drift"] > 0).mean()
    print(f"    drift nonzero share: {nonzero_share:.3f}")
    if not globals().get("_SKIP_NONZERO_ASSERT", False):
        assert nonzero_share > 0.01, (
            "Rotated drift is nearly all zero — advection likely failed or "
            "the rotated currents sent all particles out of the bbox. "
            "Pass --no-assert-nonzero to bypass (smoke tests only).")

    # Build a balanced (segment, year, species) panel using the IAS outcomes
    ias = pd.read_csv(PROCESSED / "D1_segment_IAS.csv")
    seg_meta = segments[["segment_id", "iso3", "country_basin",
                          "has_port", "centroid_lat", "centroid_lon"]].copy()
    if "geometry" in seg_meta.columns:
        seg_meta = seg_meta.drop(columns=["geometry"])

    panel = ias.merge(drift_df, on=["segment_id", "year"], how="left")
    panel["bwe_drift"] = panel["bwe_drift"].fillna(0)
    panel = panel.merge(seg_meta, on="segment_id", how="left")
    panel["segment_id"] = panel["segment_id"].astype(str)
    panel["species"]    = panel["species"].astype(str)
    panel["occurence"]  = pd.to_numeric(panel["occurence"], errors="coerce")
    panel["mean_sst"]   = pd.to_numeric(panel["mean_sst"], errors="coerce")

    panel["sqrt_bwe"]         = np.sqrt(panel["bwe_drift"].clip(lower=0))
    panel["exchange_x_sqrt"]  = ((panel["year"] >= 2012) & (panel["year"] <= 2015)).astype(int) * panel["sqrt_bwe"]
    panel["treatment_x_sqrt"] = (panel["year"] >= 2016).astype(int) * panel["sqrt_bwe"]

    sy = panel.groupby(["segment_id", "year"]).agg(
        sqrt_bwe=("sqrt_bwe", "first"),
        mean_sst=("mean_sst", "mean"),
        country_basin=(CLUSTER, "first"),
        exchange_x_sqrt=("exchange_x_sqrt", "first"),
        treatment_x_sqrt=("treatment_x_sqrt", "first"),
        total_abundance=("occurence", "sum"),
    ).reset_index()

    def _sh(g):
        n = g["occurence"].values.astype(float); t = n.sum()
        if t == 0: return np.nan
        p = n / t; p = p[p > 0]
        return -(p * np.log(p)).sum()
    sy_sha = panel.groupby(["segment_id", "year"]).apply(
        _sh, include_groups=False).reset_index(name="shannon")
    sy = sy.merge(sy_sha, on=["segment_id", "year"], how="left")

    print(f"    species-level panel: {len(panel):,}  segment-years: {len(sy):,}")

    print("\n[5] Estimation (placebo treatment via rotated currents)")

    def _safe_extract(m, var):
        try:
            return {"coef": float(m.coef()[var]),
                    "se":   float(m.se()[var]),
                    "pval": float(m.pvalue()[var])}
        except (KeyError, IndexError):
            return {"coef": np.nan, "se": np.nan, "pval": np.nan}

    res = {}
    specs = [
        ("Occ",     "occurence",       panel, "segment_id + species + year"),
        ("Abund",   "total_abundance", sy,    "segment_id + year"),
        ("Shannon", "shannon",         sy,    "segment_id + year"),
    ]
    for label, outcome, data, fe in specs:
        d = data.dropna(subset=[outcome, "sqrt_bwe", "mean_sst", "country_basin"])
        try:
            m = pf.fepois(
                f"{outcome} ~ exchange_x_sqrt + treatment_x_sqrt + sqrt_bwe + mean_sst | {fe}",
                data=d, vcov={"CRV1": CLUSTER}, fixef_rm="singleton",
            )
            res[label] = {v: _safe_extract(m, v)
                          for v in ["exchange_x_sqrt", "treatment_x_sqrt"]}
        except Exception as e:
            print(f"    {label} fit FAILED: {type(e).__name__}: {e}")
            res[label] = {v: {"coef": np.nan, "se": np.nan, "pval": np.nan}
                          for v in ["exchange_x_sqrt", "treatment_x_sqrt"]}
    return res


# ==============================================================================
# Main
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", type=int, default=0, metavar="N",
                        help="Use only the first N BWE events (0 = full "
                             "run). Writes to _smoke caches so the baseline "
                             "rotation caches are untouched.")
    parser.add_argument("--no-assert-nonzero", action="store_true",
                        help="Disable the post-rotation assertion that "
                             "nonzero-drift share exceeds 1%% (useful for "
                             "tiny smoke samples).")
    cli = parser.parse_args()

    if cli.smoke_test > 0:
        globals()["PART_CACHE"] = PROCESSED / "particle_finals_rotated_smoke.npz"
        globals()["DW_CACHE"]   = PROCESSED / "drift_weights_rotated_smoke.parquet"
        print(f"  [SMOKE-TEST MODE] first {cli.smoke_test} BWE events only.")
    if cli.no_assert_nonzero:
        globals()["_SKIP_NONZERO_ASSERT"] = True

    bwe = filter_bwe_events()
    if cli.smoke_test > 0:
        bwe = bwe.head(cli.smoke_test).reset_index(drop=True)
    cf = load_rotated_current_field(RAW / "HYCOM" / "hycom_caribbean_clim.nc")
    fl, fln, ei = advect_all(bwe, cf)

    segments = gpd.read_file(PROCESSED / "coastal_segments.gpkg")
    drift = compute_drift(bwe, segments, fl, fln, ei)

    results = estimate_placebo(drift, segments)

    print("\n" + "=" * 70)
    print("  Placebo results — rotated currents (180 degrees)")
    print("  Expected if drift channel is load-bearing: near-zero coefficients.")
    print("=" * 70)

    def stars(p):
        return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

    def fmt(c, s, p):
        return f"{c:+.4f}{stars(p)} (SE {s:.4f}, p={p:.3f})"

    lines = ["% Auto-generated by Code/placebo_rotate.py",
             "% Rotated-currents placebo (180 deg): Equation 1 on placebo treatment."]
    for outcome, r in results.items():
        e = r["exchange_x_sqrt"]; t = r["treatment_x_sqrt"]
        print(f"  {outcome:8s}  Exch {fmt(e['coef'], e['se'], e['pval'])}  |  "
              f"Treat {fmt(t['coef'], t['se'], t['pval'])}")
        lines.append(f"\\renewcommand{{\\rotC{outcome}Exch}}{{{e['coef']:+.4f}}}")
        lines.append(f"\\renewcommand{{\\rotC{outcome}ExchP}}{{{e['pval']:.3f}}}")
        lines.append(f"\\renewcommand{{\\rotC{outcome}Treat}}{{{t['coef']:+.4f}}}")
        lines.append(f"\\renewcommand{{\\rotC{outcome}TreatP}}{{{t['pval']:.3f}}}")

    (APPENDIX / "placebo_rotate_macros.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n  Saved {APPENDIX / 'placebo_rotate_macros.tex'}")
