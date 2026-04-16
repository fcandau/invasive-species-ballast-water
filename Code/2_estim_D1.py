"""
2_estim_D1.py
=============
Descriptive figures for main2.tex.

Produces:
  Output/Appendix/fig_bwe_eez.png — BWE by EEZ territory

NOTE: fig_bwts_adoption.png (transit vs non-transit BWTS adoption) and
fig_bwe_volumes.png (Caribbean BWE totals) are produced by 4_estimate.py
Part 3b because they share the same NBIC load and route classification.

Raw data sources:
  Data/Raw/nbic_tank_level_ballast.csv — NBIC tank-level BWE records
  Data/Raw/World_EEZ_v12_20231025_gpkg/eez_v12.gpkg — EEZ boundaries (VLIZ v12)

Usage:
  python 2_estim_D1.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import time

ROOT      = Path(__file__).resolve().parent.parent
RAW_DIR   = ROOT / "Data" / "Raw"
OUTPUT    = ROOT / "Output"
FIG       = OUTPUT / "Figures"
APPENDIX  = OUTPUT / "Appendix"
for d in [FIG, APPENDIX]:
    d.mkdir(parents=True, exist_ok=True)


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


print("=" * 70)
print("  2_estim_D1.py — Descriptive figures for main2.tex")
print("=" * 70)
t0 = time.time()


# ==============================================================================
# Figure 2: BWE by EEZ territory
# ==============================================================================

print("\n--- BWE by EEZ figure ---")

tank = pd.read_csv(RAW_DIR / "nbic_tank_level_ballast.csv", low_memory=False,
                   usecols=["BWE_Lat", "BWE_Lon", "BWE_MT", "Arrival_Date"])
tank = tank.rename(columns={"BWE_Lat": "bwe_lat", "BWE_Lon": "bwe_lon",
                             "BWE_MT": "bwe_mt"})
tank["year"] = pd.to_numeric(tank["Arrival_Date"].str[:4], errors="coerce")
tank = tank.dropna(subset=["bwe_lat", "bwe_lon", "year", "bwe_mt"])
tank = tank[(tank["bwe_lat"].abs() <= 90) & (tank["bwe_lon"].abs() <= 180)]

tank_gdf = gpd.GeoDataFrame(
    tank, geometry=gpd.points_from_xy(tank["bwe_lon"], tank["bwe_lat"]),
    crs="EPSG:4326"
)
eez = gpd.read_file(RAW_DIR / "World_EEZ_v12_20231025_gpkg" / "eez_v12.gpkg")
bw_raw = gpd.sjoin(tank_gdf, eez[["TERRITORY1", "geometry"]], how="inner",
                   predicate="within")
bw_raw = bw_raw[~bw_raw.index.duplicated(keep="first")]

bw_zone = (
    bw_raw.groupby(["TERRITORY1", "year"], as_index=False)
    .agg(bwe_mt=("bwe_mt", "sum"))
)

territories_to_keep = ["Mexico", "Cayman Islands", "United States", "Cuba"]
bw_zone = bw_zone[
    bw_zone["TERRITORY1"].isin(territories_to_keep)
    & bw_zone["year"].between(2008, 2016)
]
bw_zone["log_bwe"] = np.log(bw_zone["bwe_mt"])

plt.figure(figsize=(10, 6))
sns.lineplot(data=bw_zone, x="year", y="log_bwe", hue="TERRITORY1")
plt.axvspan(2012 - 0.03, 2012 + 0.03, color="black", alpha=0.8)
plt.title("Ballast Water Exchange in Mid-Ocean (D1)")
plt.xlabel("Year")
plt.ylabel("Log Ballast Water Exchange (MT)")
plt.legend(title="Marine Exclusive economic zone")
plt.tight_layout()
plt.savefig(APPENDIX / "fig_bwe_eez.png",
            dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: fig_bwe_eez.png")

elapsed = time.time() - t0
print(f"\n{'=' * 70}")
print(f"  Descriptive figures complete in {elapsed/60:.1f} minutes")
print(f"{'=' * 70}")
