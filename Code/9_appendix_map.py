"""
9_appendix_map.py
=================
Appendix figure: Maritime routes passing through EEZs of transit countries,
generated using the Searoute algorithm. Projection: EPSG:5070
(NAD83/Albers Equal Area Conic).

Follows the same procedure as Code/fastest_path.ipynb (exploratory notebook),
but uses the project's data paths and the 39-country transit-country list
(Caribbean + Pacific Central America), matching the production pipeline.

Pipeline:
  1. Load Lloyd's vessel movements, filter to bulk/general cargo/container
  2. Build searoute LineString for each unique origin-destination port pair
  3. Intersect routes with transit-country EEZs
  4. Reproject to EPSG:5070 and plot

Output:
  Output/Appendix/9_fig_searoute_eez.png
"""

import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from pathlib import Path
import searoute as sr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX  = ROOT / "Output" / "Appendix"
APPENDIX.mkdir(parents=True, exist_ok=True)

# Transit countries (39 — same as scripts 5/6/8)
TRANSIT_ISO3 = {
    "ATG", "ABW", "BHS", "BRB", "BLZ", "VGB", "CYM", "COL", "CRI",
    "CUB", "DMA", "DOM", "GRD", "HTI", "HND", "JAM", "MEX", "MSR",
    "NIC", "PAN", "PRI", "LCA", "SXM", "KNA", "TTO", "TCA", "VIR", "VEN",
    "AIA", "BES", "BLM", "CUW", "GLP", "GTM", "MAF", "MTQ", "VCT",
    "SLV", "ECU",
}

VESSEL_TYPES_KEEP = ["Bulk ship", "General Cargo Ship", "Container"]

DISPLAY_CRS = "EPSG:5070"  # NAD83 / Albers Equal Area Conic (North America)


# ============================================================================
# STEP 1 — Load Lloyd's, filter, build unique route table
# ============================================================================

print("=" * 70)
print("  9_appendix_map.py — Searoute × EEZ map (transit countries)")
print("=" * 70)

print("\n[1/4] Loading Lloyd's vessel movements...")
lloyds = pd.read_csv(RAW / "lloyds_vessel_movements.csv", low_memory=False)
print(f"  Rows: {len(lloyds):,}")

# Drop rows with missing port coordinates or IMO, keep only valid dates
in_progress = lloyds.dropna(subset=["latitude_i", "latitude_j", "imo"])
in_progress = in_progress[in_progress["error_date"] != 1]

# Filter to relevant vessel types (same as fastest_path.ipynb)
in_progress = in_progress[in_progress["type_vessel"].isin(VESSEL_TYPES_KEEP)]
print(f"  After dropna + vessel filter: {len(in_progress):,}")

# Unique route pairs (origin-destination port)
in_progress["routes_ij"] = in_progress.groupby(["porti", "portj"]).ngroup()
routes = in_progress.drop_duplicates(subset=["routes_ij"], keep="first")
routes = routes[["porti", "portj", "latitude_i", "latitude_j",
                 "longitude_i", "longitude_j", "routes_ij",
                 "iso3_i", "iso3_j"]].copy()
print(f"  Unique routes: {len(routes):,}")


# ============================================================================
# STEP 2 — Build searoute LineString for each route
# ============================================================================

print("\n[2/4] Computing searoute lines...")
routes_cache = PROCESSED / "9_searoute_lines.gpkg"
if routes_cache.exists():
    gdf_routes = gpd.read_file(routes_cache)
    print(f"  Cache found: {routes_cache.name} ({len(gdf_routes):,} routes)")
else:
    gdf_list = []
    n_ok = 0
    n_err = 0
    for idx, row in routes.iterrows():
        # searoute expects (lon, lat)
        origin      = [row["longitude_i"], row["latitude_i"]]
        destination = [row["longitude_j"], row["latitude_j"]]
        try:
            route = sr.searoute(origin, destination, speed_knot=12.5, units="naut")
            coords = route["geometry"]["coordinates"]
            line = LineString(coords)
            gdf_list.append({"routes_ij": row["routes_ij"],
                             "iso3_i":    row["iso3_i"],
                             "iso3_j":    row["iso3_j"],
                             "geometry":  line})
            n_ok += 1
        except Exception:
            n_err += 1
        if (n_ok + n_err) % 500 == 0:
            print(f"  Processed {n_ok + n_err:,}/{len(routes):,} "
                  f"({n_ok:,} ok, {n_err:,} failed)")

    gdf_routes = gpd.GeoDataFrame(gdf_list, crs="EPSG:4326")
    print(f"  Routes built: {len(gdf_routes):,}")
    gdf_routes.to_file(routes_cache, driver="GPKG")
    print(f"  Saved cache: {routes_cache.name}")


# ============================================================================
# STEP 3 — Intersect routes with transit-country EEZs
# ============================================================================

print("\n[3/4] Loading EEZ and intersecting...")
eez = gpd.read_file(RAW / "marine_eez_world.gpkg")
eez_transit = eez[eez["ISO_Ter1"].isin(TRANSIT_ISO3)].copy()
eez_transit = eez_transit.to_crs("EPSG:4326")
eez_transit["geometry"] = eez_transit.geometry.make_valid()
print(f"  Transit EEZ polygons: {len(eez_transit)}")

# Intersection: keep only the route segments that cross a transit EEZ
crossings_cache = PROCESSED / "9_searoute_eez_crossings.gpkg"
if crossings_cache.exists():
    crossings = gpd.read_file(crossings_cache)
    print(f"  Crossings cache found: {crossings_cache.name} "
          f"({len(crossings):,} segments)")
else:
    crossings = gpd.overlay(gdf_routes, eez_transit[["ISO_Ter1", "geometry"]],
                             how="intersection")
    print(f"  Route × EEZ crossings: {len(crossings):,}")
    crossings.to_file(crossings_cache, driver="GPKG")
    print(f"  Saved cache: {crossings_cache.name}")

# Routes that cross at least one transit EEZ (for plotting full lines)
crossing_route_ids = set(crossings["routes_ij"])
gdf_crossing_routes = gdf_routes[gdf_routes["routes_ij"].isin(crossing_route_ids)].copy()
print(f"  Unique routes crossing transit EEZs: {len(gdf_crossing_routes):,}")


# ============================================================================
# STEP 4 — Reproject to EPSG:5070 and plot
# ============================================================================

print(f"\n[4/4] Reprojecting to {DISPLAY_CRS} and plotting...")
gdf_crossing_routes_5070 = gdf_crossing_routes.to_crs(DISPLAY_CRS)
eez_transit_5070         = eez_transit.to_crs(DISPLAY_CRS)
crossings_5070           = crossings.to_crs(DISPLAY_CRS)

# Background world country polygons (Natural Earth via S3, same source as
# fastest_path.ipynb). Cached locally after first download.
NE_URL = "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_0_countries.zip"
ne_cache = RAW / "ne_50m_admin_0_countries.zip"
if not ne_cache.exists():
    print(f"  Downloading Natural Earth countries to {ne_cache.name}...")
    import urllib.request
    urllib.request.urlretrieve(NE_URL, ne_cache)

world = gpd.read_file(ne_cache).to_crs(DISPLAY_CRS)

fig, ax = plt.subplots(figsize=(12, 8))

# Country backdrop (filled land + thin borders)
world.plot(ax=ax, facecolor="#f5f5f0", edgecolor="#888888", linewidth=0.3)

# Transit EEZs (filled)
eez_transit_5070.plot(ax=ax, facecolor="#fff5b8", edgecolor="#cc8800",
                       linewidth=0.5, alpha=0.6)

# All routes that cross at least one transit EEZ (full route line)
gdf_crossing_routes_5070.plot(ax=ax, color="#3b6ea5", linewidth=0.4, alpha=0.4)

# Highlight the segment that actually intersects the EEZ
crossings_5070.plot(ax=ax, color="#cc2222", linewidth=0.6, alpha=0.7)

# Restrict view to the Caribbean / Central America area in EPSG:5070
# Bounds derived from transit EEZ extent + a small margin
xmin, ymin, xmax, ymax = eez_transit_5070.total_bounds
margin_x = (xmax - xmin) * 0.10
margin_y = (ymax - ymin) * 0.10
ax.set_xlim(xmin - margin_x, xmax + margin_x)
ax.set_ylim(ymin - margin_y, ymax + margin_y)

ax.set_title("Maritime routes passing through EEZs of transit countries\n"
             "(Searoute algorithm; projection: EPSG:5070)", fontsize=12)
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.set_aspect("equal")

# Manual legend
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elems = [
    Patch(facecolor="#fff5b8", edgecolor="#cc8800", label="Transit EEZ"),
    Line2D([0], [0], color="#3b6ea5", linewidth=1.5, label="Searoute (full)"),
    Line2D([0], [0], color="#cc2222", linewidth=1.5, label="Crossing in EEZ"),
]
ax.legend(handles=legend_elems, loc="lower left", fontsize=9)

plt.tight_layout()
out_path = APPENDIX / "9_fig_searoute_eez.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"\n  Saved: {out_path}")
print(f"  Done.")
