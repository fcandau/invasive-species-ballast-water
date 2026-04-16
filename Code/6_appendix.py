"""
6_appendix.py

Appendix script. Two parts:

PART 1 — Descriptive statistics + overdispersion figure
  Reads:  Data/Processed/D1_unified_segment_data.csv (2007-2019 segment panel)
  Writes: Output/Appendix/tab_stat_desc.tex   (segment-level panel only)
          Output/Figures/fig_overdispersion.png

PART 2 — Searoute × EEZ map (transit countries)
  Writes: Output/Appendix/9_fig_searoute_eez.png (optional — only if searoute installed)

Runs LAST in master.py because it reads the segment panel produced by
3_build_panels.py.
"""

import warnings
warnings.filterwarnings("ignore", message=".*singleton.*")

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import LineString
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
try:
    import searoute as sr
    HAS_SEAROUTE = True
except ImportError:
    HAS_SEAROUTE = False

# =============================================================================
#   Paths
# =============================================================================
ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "Data" / "Raw"
PROCESSED = ROOT / "Data" / "Processed"
OUTPUT    = ROOT / "Output"
APPENDIX  = OUTPUT / "Appendix"
FIG       = OUTPUT / "Figures"
APPENDIX.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# Transit-country ISO3 set (39 countries, matching Lagrangian segment analysis)
neighbor_iso3 = {
    "ATG", "ABW", "BHS", "BRB", "BLZ", "VGB", "CYM", "COL", "CRI",
    "CUB", "DMA", "DOM", "GRD", "HTI", "HND", "JAM", "MEX", "MSR",
    "NIC", "PAN", "PRI", "LCA", "SXM", "KNA", "TTO", "TCA", "VIR", "VEN",
    "AIA", "BES", "BLM", "CUW", "GLP", "GTM", "MAF", "MTQ", "VCT",
    "SLV", "ECU",
}


# =============================================================================
#   Load segment panel (2007-2019, merged spec)
# =============================================================================
seg_path = PROCESSED / "D1_unified_segment_data.csv"
if not seg_path.exists():
    raise FileNotFoundError(
        f"{seg_path.name} not found. Run 3_build_panels.py first."
    )

d1_seg = pd.read_csv(seg_path)
for col in ["occurence", "bwe_drift", "mean_sst"]:
    d1_seg[col] = pd.to_numeric(d1_seg[col], errors="coerce")
d1_seg["segment_id"] = d1_seg["segment_id"].astype(str)
d1_seg["species"] = d1_seg["species"].astype(str)
d1_seg = d1_seg[(d1_seg["year"] >= 2007) & (d1_seg["year"] <= 2019)].copy()

# Build sqrt(BWE) era interactions for descriptive stats on the merged spec
d1_seg["sqrt_bwe"] = np.sqrt(d1_seg["bwe_drift"].clip(lower=0))
d1_seg["exchange_era"] = ((d1_seg["year"] >= 2012) & (d1_seg["year"] <= 2015)).astype(int)
d1_seg["treatment_era"] = (d1_seg["year"] >= 2016).astype(int)
d1_seg["exchange_x_sqrt"] = d1_seg["exchange_era"] * d1_seg["sqrt_bwe"]
d1_seg["treatment_x_sqrt"] = d1_seg["treatment_era"] * d1_seg["sqrt_bwe"]


# ##############################################################################
#   PART 1 — Descriptive statistics, distribution plots, diagnostics
# ##############################################################################

# =============================================================================
#   Helpers
# =============================================================================
def collapse_segment_year(df):
    """Collapse species-level panel to segment-year, aggregating appropriately."""
    agg = {
        "mean_sst": "mean",
        "bwe_drift": "first",
        "sqrt_bwe": "first",
        "exchange_x_sqrt": "first",
        "treatment_x_sqrt": "first",
    }
    # Richness = species count
    sy = df.groupby(["segment_id", "year"], as_index=False).agg(agg)
    # Shannon (persistence-filtered) computed from species panel
    n_yrs = df.groupby(["segment_id", "species"])["year"].transform("nunique")
    pers = df[n_yrs >= 2].copy()
    def _sha(g):
        c = g["occurence"].values.astype(float)
        t = c.sum()
        if t == 0:
            return np.nan
        p = c / t
        p = p[p > 0]
        return -(p * np.log(p)).sum()
    sy_sha = pers.groupby(["segment_id", "year"]).apply(
        _sha, include_groups=False).reset_index(name="shannon")
    sy_rich = df.groupby(["segment_id", "year"])["species"].nunique().reset_index(name="richness")
    sy_abund = df.groupby(["segment_id", "year"])["occurence"].sum().reset_index(name="total_abundance")
    def _ncom(g):
        c = g["occurence"].values.astype(float)
        t = c.sum()
        if t == 0:
            return np.nan
        p = c / t
        return int((p >= 0.05).sum())
    sy_ncom = df.groupby(["segment_id", "year"]).apply(
        _ncom, include_groups=False).reset_index(name="n_common")
    def _bp(g):
        c = g["occurence"].values.astype(float)
        t = c.sum()
        if t == 0:
            return np.nan
        return c.max() / t
    sy_bp = df.groupby(["segment_id", "year"]).apply(
        _bp, include_groups=False).reset_index(name="berger_parker")
    sy = sy.merge(sy_sha,   on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_rich,  on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_abund, on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_ncom,  on=["segment_id", "year"], how="left")
    sy = sy.merge(sy_bp,    on=["segment_id", "year"], how="left")
    return sy


def desc_stats(series, name):
    s = series.dropna()
    n_total = len(series)
    n_miss = n_total - len(s)
    return {
        "Variable": name,
        "N": int(len(s)),
        "Mean": s.mean(),
        "SD": s.std(),
        "Min": s.min(),
        "Median": s.median(),
        "Max": s.max(),
        "Zeros (\\%)": 100 * (s == 0).mean() if len(s) > 0 else np.nan,
        "Miss. (\\%)": 100 * n_miss / n_total if n_total > 0 else np.nan,
    }


# =============================================================================
#   1.1 Descriptive statistics table (segment-level only)
# =============================================================================
print("\n" + "=" * 70)
print("  Part 1: Descriptive statistics (segment-level, 2007-2019)")
print("=" * 70)

seg_year = collapse_segment_year(d1_seg)

# Outcome rows: occurrence is species-level, others are segment-year
rows = [
    desc_stats(d1_seg["occurence"],        "Occurrence (species-year)"),
    desc_stats(seg_year["total_abundance"], "Total Abundance"),
    desc_stats(seg_year["shannon"],         "Shannon H$'$"),
    desc_stats(seg_year["richness"],        "Richness"),
    desc_stats(seg_year["n_common"],        "N common species (share $\\geq$ 5\\%)"),
    desc_stats(seg_year["berger_parker"],   "Berger-Parker"),
]
# Treatment rows
rows += [
    desc_stats(seg_year["bwe_drift"],        "BWE$^{drift}$ (000s MT)"),
    desc_stats(seg_year["sqrt_bwe"],         "$\\sqrt{BWE^{drift}}$"),
    desc_stats(seg_year["exchange_x_sqrt"],  "Exchange era $\\times$ $\\sqrt{BWE^{drift}}$"),
    desc_stats(seg_year["treatment_x_sqrt"], "Treatment era $\\times$ $\\sqrt{BWE^{drift}}$"),
]
# Control
rows += [desc_stats(seg_year["mean_sst"], "Sea surface temp. ($^\\circ$C)")]

df_panel = pd.DataFrame(rows)


def fmt_num(x, col):
    if pd.isna(x):
        return ""
    if col == "N":
        return f"{int(x):,}"
    if col in ("Zeros (\\%)", "Miss. (\\%)"):
        return f"{x:.1f}"
    if abs(x) >= 1000:
        return f"{x:,.1f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    formatted = f"{x:.4f}"
    if formatted == "-0.0000":
        return "0.0000"
    return formatted


def write_stat_desc_tex(panel_df, filepath):
    cols = ["N", "Mean", "SD", "Min", "Median", "Max", "Zeros (\\%)", "Miss. (\\%)"]
    cols_top = ["N", "Mean", "SD", "Min", "Median", "Max", "Zeros", "Miss."]
    cols_bot = ["", "", "", "", "", "", "(\\%)", "(\\%)"]
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l" + "r" * len(cols) + "}\n")
        f.write("\\hline\\hline\n")
        f.write(" & ".join([""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols_top]) + " \\\\\n")
        f.write(" & ".join([""] + [f"\\multicolumn{{1}}{{c}}{{{c}}}" for c in cols_bot]) + " \\\\\n")
        f.write("\\hline\n")
        for _, row in panel_df.iterrows():
            cells = [row["Variable"]]
            for c in cols:
                cells.append(fmt_num(row[c], c))
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\hline\\hline\n")
        f.write("\\end{tabular}\n")
    print(f"  Written: {filepath}")


write_stat_desc_tex(df_panel, APPENDIX / "tab_stat_desc.tex")


# =============================================================================
#   1.2 Overdispersion figure — PPML motivation (segment-level)
# =============================================================================
print("\n" + "=" * 70)
print("  Part 1b: Overdispersion figure (segment-species-year occurrence)")
print("=" * 70)

plt.rcParams.update({
    "font.size": 10, "font.family": "serif",
    "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 150,
})

fig, (ax_hist, ax_mv) = plt.subplots(1, 2, figsize=(11, 4.5))

# ---- Panel A: histogram of raw occurrence at segment-species-year level -----
occ = d1_seg["occurence"].dropna()
disp = occ.var() / occ.mean() if occ.mean() > 0 else np.nan

log_vals = np.log1p(occ)
ax_hist.hist(log_vals, bins=60, density=True, alpha=0.70,
             color="#b2182b", edgecolor="none",
             label=f"Segment-species-year  (var/mean = {disp:,.0f})")
ax_hist.axvline(np.log1p(occ.median()), color="#b2182b",
                linestyle="--", linewidth=1.2, alpha=0.8)

raw_ticks = [0, 1, 5, 20, 100, 500, 2000, int(occ.max())]
log_ticks = [np.log1p(v) for v in raw_ticks]
ax_hist.set_xticks(log_ticks)
ax_hist.set_xticklabels([str(v) for v in raw_ticks], rotation=35,
                         ha="right", fontsize=8)
ax_hist.set_xlabel("Occurrence (raw count)", fontsize=10)
ax_hist.set_ylabel("Density", fontsize=10)
ax_hist.set_title("(A) Distribution of occurrence", fontsize=11)
ax_hist.legend(fontsize=9, loc="upper right")

# ---- Panel B: log(variance) vs log(mean) across segment-year cells ----------
# Compute mean and variance of occurrence across species within each segment-year
mv = (d1_seg.groupby(["segment_id", "year"])["occurence"]
             .agg(cell_mean="mean", cell_var="var")
             .dropna()
             .query("cell_mean > 0 and cell_var > 0"))
lm = np.log(mv["cell_mean"].values)
lv = np.log(mv["cell_var"].values)

ax_mv.scatter(lm, lv, alpha=0.35, s=14, color="#b2182b",
              label="Segment-year cells")

slope, intercept = np.polyfit(lm, lv, 1)
x_line = np.linspace(lm.min(), lm.max(), 200)
ax_mv.plot(x_line, intercept + slope * x_line, "k-", linewidth=2,
           label=f"Fitted (slope = {slope:.2f})", zorder=5)

x_mid = x_line.mean()
y_mid = intercept + slope * x_mid
ax_mv.plot(x_line, y_mid + 1.0 * (x_line - x_mid), "g--",
           linewidth=1.4, alpha=0.8, label="Slope = 1 (Poisson)")
ax_mv.plot(x_line, y_mid + 2.0 * (x_line - x_mid), "m--",
           linewidth=1.4, alpha=0.8, label="Slope = 2 (NegBin)")

ax_mv.set_xlabel("log(conditional mean)", fontsize=10)
ax_mv.set_ylabel("log(conditional variance)", fontsize=10)
ax_mv.set_title("(B) Variance-mean relationship (segment-year cells)", fontsize=11)
ax_mv.legend(fontsize=8, loc="upper left")

plt.tight_layout()
fig.savefig(FIG / "fig_overdispersion.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"  Written: {FIG / 'fig_overdispersion.png'}")
print(f"  Overdispersion stats: var/mean = {disp:,.0f}, slope = {slope:.2f}")

# Write overdispersion macros for main2.tex
# Use \renewcommand to override placeholders declared in main2.tex preamble
macros = "\n".join([
    r"% Auto-generated by 6_appendix.py - do not edit by hand",
    r"\renewcommand{\occVarMean}{" + f"{disp:,.0f}" + "}",
    r"\renewcommand{\occMax}{"     + f"{int(occ.max()):,}" + "}",
    r"\renewcommand{\occMedian}{"  + f"{int(occ.median())}" + "}",
    r"\renewcommand{\vmSlope}{"    + f"{slope:.2f}" + "}",
    "",
])
(APPENDIX / "overdispersion_macros.tex").write_text(macros, encoding="utf-8")
print(f"  Written: {APPENDIX / 'overdispersion_macros.tex'}")

print("\n=== Part 1 (descriptive stats) complete ===")


# ##############################################################################
#   PART 2 — Searoute × EEZ map (transit countries)
# ##############################################################################

if not HAS_SEAROUTE:
    print("\n  Skipping Part 2 (searoute map): 'searoute' package not installed.")
    print("\n=== 6_appendix.py complete ===")
    import sys
    sys.exit(0)

print("\n" + "=" * 70)
print("  Part 2: Searoute × EEZ map (transit countries)")
print("=" * 70)

VESSEL_TYPES_KEEP = ["Bulk ship", "General Cargo Ship", "Container"]
DISPLAY_CRS = "EPSG:5070"  # NAD83 / Albers Equal Area Conic (North America)

# --- Step 1: Load Lloyd's, filter, build unique route table ---
print("\n[1/4] Loading Lloyd's vessel movements...")
lloyds_map = pd.read_csv(RAW / "lloyds_vessel_movements.csv", low_memory=False)
print(f"  Rows: {len(lloyds_map):,}")

in_progress = lloyds_map.dropna(subset=["latitude_i", "latitude_j", "imo"])
in_progress = in_progress[in_progress["error_date"] != 1]
in_progress = in_progress[in_progress["type_vessel"].isin(VESSEL_TYPES_KEEP)]
print(f"  After dropna + vessel filter: {len(in_progress):,}")

in_progress["routes_ij"] = in_progress.groupby(["porti", "portj"]).ngroup()
routes = in_progress.drop_duplicates(subset=["routes_ij"], keep="first")
routes = routes[["porti", "portj", "latitude_i", "latitude_j",
                 "longitude_i", "longitude_j", "routes_ij",
                 "iso3_i", "iso3_j"]].copy()
print(f"  Unique routes: {len(routes):,}")

# --- Step 2: Build searoute LineString for each route ---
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
        origin = [row["longitude_i"], row["latitude_i"]]
        destination = [row["longitude_j"], row["latitude_j"]]
        try:
            route = sr.searoute(origin, destination, speed_knot=12.5, units="naut")
            coords = route["geometry"]["coordinates"]
            line = LineString(coords)
            gdf_list.append({"routes_ij": row["routes_ij"],
                             "iso3_i": row["iso3_i"],
                             "iso3_j": row["iso3_j"],
                             "geometry": line})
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

# --- Step 3: Intersect routes with transit-country EEZs ---
print("\n[3/4] Loading EEZ and intersecting...")
eez_map = gpd.read_file(RAW / "World_EEZ_v12_20231025_gpkg" / "eez_v12.gpkg")
eez_transit = eez_map[eez_map["ISO_TER1"].isin(neighbor_iso3)].copy()
eez_transit = eez_transit.to_crs("EPSG:4326")
eez_transit["geometry"] = eez_transit.geometry.make_valid()
print(f"  Transit EEZ polygons: {len(eez_transit)}")

crossings_cache = PROCESSED / "9_searoute_eez_crossings.gpkg"
if crossings_cache.exists():
    crossings = gpd.read_file(crossings_cache)
    print(f"  Crossings cache found: {crossings_cache.name} "
          f"({len(crossings):,} segments)")
else:
    crossings = gpd.overlay(gdf_routes, eez_transit[["ISO_TER1", "geometry"]],
                             how="intersection")
    print(f"  Route × EEZ crossings: {len(crossings):,}")
    crossings.to_file(crossings_cache, driver="GPKG")
    print(f"  Saved cache: {crossings_cache.name}")

crossing_route_ids = set(crossings["routes_ij"])
gdf_crossing_routes = gdf_routes[gdf_routes["routes_ij"].isin(crossing_route_ids)].copy()
print(f"  Unique routes crossing transit EEZs: {len(gdf_crossing_routes):,}")

# --- Step 4: Reproject and plot ---
print(f"\n[4/4] Reprojecting to {DISPLAY_CRS} and plotting...")
gdf_crossing_routes_5070 = gdf_crossing_routes.to_crs(DISPLAY_CRS)
eez_transit_5070 = eez_transit.to_crs(DISPLAY_CRS)
crossings_5070 = crossings.to_crs(DISPLAY_CRS)

ne_cache = RAW / "ne_10m_admin_0_countries"
if not ne_cache.exists():
    print(f"  ERROR: Natural Earth 10m countries not found at {ne_cache}")
    print(f"  Download from: https://www.naturalearthdata.com/downloads/10m-cultural-vectors/")
    import sys
    sys.exit(1)

world = gpd.read_file(ne_cache).to_crs(DISPLAY_CRS)

fig, ax = plt.subplots(figsize=(12, 8))
world.plot(ax=ax, facecolor="#f5f5f0", edgecolor="#888888", linewidth=0.3)
eez_transit_5070.plot(ax=ax, facecolor="#fff5b8", edgecolor="#cc8800",
                       linewidth=0.5, alpha=0.6)
gdf_crossing_routes_5070.plot(ax=ax, color="#3b6ea5", linewidth=0.4, alpha=0.4)
crossings_5070.plot(ax=ax, color="#cc2222", linewidth=0.6, alpha=0.7)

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

legend_elems = [
    Patch(facecolor="#fff5b8", edgecolor="#cc8800", label="Transit EEZ"),
    Line2D([0], [0], color="#3b6ea5", linewidth=1.5, label="Searoute (full)"),
    Line2D([0], [0], color="#cc2222", linewidth=1.5, label="Crossing in EEZ"),
]
ax.legend(handles=legend_elems, loc="lower left", fontsize=9)

plt.tight_layout()
# Figure not exported to Output/ — not currently used in main2.tex.
# Uncomment to save: plt.savefig(APPENDIX / "9_fig_searoute_eez.png", dpi=200, bbox_inches="tight")
plt.close()
print("=== Part 2 (Searoute × EEZ map) complete ===")
