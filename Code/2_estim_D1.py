"""
2_estim_D1.py
=============
Descriptive figures for main2.tex (BWTS adoption, BWE by EEZ).

Produces:
  Output/Figures/fig_bwts_adoption.png                       — BWTS adoption share by vessel type
  Output/Appendix/fig_bwe_eez.png — BWE by EEZ territory

Raw data sources:
  Data/Raw/nbic_vessel_arrivals.csv   — NBIC vessel arrival records
  Data/Raw/nbic_tank_level_ballast.csv — NBIC tank-level BWE records
  Data/Raw/marine_eez_world.gpkg      — EEZ boundaries

Usage:
  python 2_estim_D1.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import time

ROOT      = Path(__file__).resolve().parent.parent
RAW_DIR   = ROOT / "Data" / "Raw"
OUTPUT    = ROOT / "Output"
FIG       = OUTPUT / "Figures"
APPENDIX  = OUTPUT / "Appendix"
for d in [FIG, APPENDIX]:
    d.mkdir(parents=True, exist_ok=True)

VESSEL_TYPES = ["Tanker", "Bulker", "Container", "General Cargo", "RoRo", "Reefer"]


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ==============================================================================
# Figure 1: Share of vessels with BWTS (%) by type
# ==============================================================================

print("=" * 70)
print("  2_estim_D1.py — Descriptive figures for main2.tex")
print("=" * 70)
t0 = time.time()

print("\n--- BWTS adoption figure ---")

ballast = pd.read_csv(RAW_DIR / "nbic_vessel_arrivals.csv", low_memory=False)
ballast = ballast[ballast["Transit_Type"] == "Overseas"]
ballast["IMO_Number"] = pd.to_numeric(ballast["IMO_Number"], errors="coerce")
ballast = ballast.dropna(subset=["IMO_Number"])
ballast["Arrival_Date"] = pd.to_datetime(ballast["Arrival_Date"], errors="coerce")
ballast["year"] = ballast["Arrival_Date"].dt.year
ballast = ballast[ballast["Vessel_Type"].isin(VESSEL_TYPES)]
ballast["connection"] = 1

bwt_list = (
    ballast[ballast["sum_Treatment_MT"] > 0]
    .drop_duplicates(subset=["Treatment_System"])
    [["Treatment_System"]]
    .assign(has_bwts=1)
)
df_fig = pd.merge(ballast, bwt_list, on="Treatment_System", how="left")
df_fig["has_bwts"] = df_fig["has_bwts"].fillna(0)

ship_year = (
    df_fig.groupby(["year", "Vessel_Type"])[["connection"]]
    .sum().reset_index()
    .rename(columns={"connection": "connection_all"})
)
bwts_year = (
    df_fig[df_fig["has_bwts"] == 1]
    .groupby(["year", "Vessel_Type"])[["connection"]]
    .sum().reset_index()
    .rename(columns={"connection": "connection_bwts"})
)
fig3 = pd.merge(bwts_year, ship_year, on=["year", "Vessel_Type"], how="inner")
fig3["diff"] = (fig3["connection_bwts"] / fig3["connection_all"]) * 100

fig_stat, ax_stat = plt.subplots(figsize=(10, 6))
sns.lineplot(data=fig3, x="year", y="diff", hue="Vessel_Type", ax=ax_stat)
ax_stat.set_xticks(fig3["year"].unique())
ax_stat.set_title("")
ax_stat.set_xlabel("Year")
ax_stat.set_ylabel("Percent of ships with BWTS")
legend = ax_stat.get_legend()
if legend is not None:
    legend.set_title("Vessel Type")
_style_ax(ax_stat)
plt.tight_layout()
fig_stat.savefig(FIG / "fig_bwts_adoption.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: fig_bwts_adoption.png")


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
eez = gpd.read_file(RAW_DIR / "marine_eez_world.gpkg")
bw_raw = gpd.sjoin(tank_gdf, eez[["Territory1", "geometry"]], how="inner",
                   predicate="within")

bw_zone = (
    bw_raw.groupby(["Territory1", "year"], as_index=False)
    .agg(bwe_mt=("bwe_mt", "sum"))
)

territories_to_keep = ["Mexico", "Cayman Islands", "United States", "Cuba"]
bw_zone = bw_zone[
    bw_zone["Territory1"].isin(territories_to_keep)
    & bw_zone["year"].between(2008, 2016)
]
bw_zone["log_bwe"] = np.log(bw_zone["bwe_mt"])

plt.figure(figsize=(10, 6))
sns.lineplot(data=bw_zone, x="year", y="log_bwe", hue="Territory1")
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
