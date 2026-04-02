"""
Ballast Water Management in the US and Consequences for its Trading Partners on Invasive Species
================================================================================================
Authors : Florian Lafferrere, Julie Schlick, Fabien Candau
Date    : 26/10/2023

Methodology: Staggered Difference-in-Differences (DiD)

Outputs
-------
Figures:
    Figures/2_stat_desc.png
    Appendix/2_D1_ballast_water_exchange_by_zone.png
Intermediate CSVs (consumed by 3_b_staggered.do):
    Data/Processed/eviction_data_all.csv
    Data/Processed/eviction_data_full.csv
    Data/Processed/final_data_official_port_tech_2.csv
    Data/Processed/final_data_official_port_cylindre_tech_2.csv
"""

# =============================================================================
# IMPORTS & CONFIGURATION
# =============================================================================
import re
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

pd.set_option("display.max_columns", 500)
pd.set_option("display.max_rows", 200)

# =============================================================================
# PATHS
# =============================================================================
ROOT             = Path(__file__).resolve().parent.parent
RAW_DIR          = ROOT / "Data" / "Raw"
PROCESSED_DIR    = ROOT / "Data" / "Processed"
FIG_DIR          = ROOT / "Output" / "Figures"
APPENDIX_DIR     = ROOT / "Output" / "Appendix"

for d in (PROCESSED_DIR, FIG_DIR, APPENDIX_DIR):
    d.mkdir(parents=True, exist_ok=True)

VESSEL_TYPES = ["Bulker", "Container", "General Cargo", "Tanker"]

# =============================================================================
# HELPERS
# =============================================================================

def _style_ax(ax):
    """Apply consistent grid/background style to a matplotlib Axes."""
    ax.grid(True, which="both", linestyle="--", linewidth=0.3)
    ax.set_facecolor("white")


def clean_text(s):
    """Lowercase and remove non-alphanumeric characters."""
    if pd.isnull(s):
        return s
    return re.sub(r"[^\w]", "", s.lower())


def add_suffix(df, columns, suffix):
    """Rename a subset of columns by appending a suffix."""
    return df.rename(columns={c: c + suffix for c in columns if c in df.columns})


def load_ballast(path):
    """Load and pre-process the NBIC ship arrivals CSV."""
    df = pd.read_csv(path)
    df = df[df["Transit_Type"] == "Overseas"]
    df["IMO_Number"] = pd.to_numeric(df["IMO_Number"], errors="coerce")
    df = df.dropna(subset=["IMO_Number"])
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce")
    df["year"] = df["Arrival_Date"].dt.year
    df = df[df["Vessel_Type"].isin(VESSEL_TYPES)]
    return df


def sequential_merge(base, *frames_keys):
    """
    Chain multiple pd.merge(outer) calls.
    frames_keys: iterable of (dataframe, join_keys_list) tuples.
    """
    result = base
    for frame, keys in frames_keys:
        result = pd.merge(result, frame, on=keys, how="outer")
    return result


# =============================================================================
# PART 0 – LOAD RAW DATA
# =============================================================================
ballast  = load_ballast(RAW_DIR /"nbic_vessel_arrivals.csv")
lloyds   = pd.read_csv(RAW_DIR /"lloyds_vessel_movements.csv")
overseas = lloyds.copy()

# =============================================================================
# PART 1 – BWTS SWITCH DETECTION (Technique 2)
# =============================================================================
ballast["connection"] = 1
ballast = ballast.sort_values(["IMO_Number", "Arrival_Date"])

# First positive treatment date per ship
results = []
for imo, gdf in ballast.sort_values(["IMO_Number", "Arrival_Date"]).groupby("IMO_Number"):
    gdf = gdf.copy()
    treated = gdf["sum_Treatment_MT"] > 0
    if treated.any():
        switch_date = gdf.loc[treated.idxmax(), "Arrival_Date"]
        gdf["treatment_implementation"] = (gdf["Arrival_Date"] >= switch_date).astype(int)
        gdf["date_switch"] = switch_date
    else:
        gdf["treatment_implementation"] = 0
        gdf["date_switch"] = pd.NaT
    results.append(gdf)

df = pd.concat(results, ignore_index=True)
df["date_switch_year"] = df["date_switch"].dt.year
df["group"] = df["date_switch"].notna().map({True: "switchers", False: "control"})

df_no_dup_2 = (
    df[["IMO_Number", "date_switch", "date_switch_year", "group", "Vessel_Type", "Flag", "Owner"]]
    .drop_duplicates(subset=["IMO_Number"], keep="first")
)


# =============================================================================
# FIGURE: Share of vessels with BWTS (%) → stat_desc.png
# =============================================================================
# Uses Technique 1 (Treatment_System matching) for the figure: a trip counts as
# "with BWTS" when its Treatment_System is a recognised BWTS name, even if
# sum_Treatment_MT = 0 on that trip (ship has BWTS installed but did not
# discharge treated water).  This matches the co-author's original stat_desc.png.
df["connection"] = 1

bwt_list = (
    ballast[ballast["sum_Treatment_MT"] > 0]
    .drop_duplicates(subset=["Treatment_System"])
    [["Treatment_System"]]
    .assign(has_bwts=1)
)
df_fig = pd.merge(df, bwt_list, on="Treatment_System", how="left")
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
fig_stat.savefig(FIG_DIR / "2_stat_desc.png", dpi=300, bbox_inches="tight")
plt.close()

# =============================================================================
# PART 2 – DIVERSION EFFECT
# =============================================================================

# --- 2a. Identify "evicted" ships (last US trip, never returned) ------------
usa_trips    = ballast[ballast["Arrival_Country"] == "US"].copy()
last_us_trip = usa_trips.groupby("IMO_Number")["Arrival_Date"].max().rename("date_last_US_trip")

# Vectorised eviction check
last_dates = ballast.groupby("IMO_Number")["Arrival_Date"].max().rename("max_date")
eviction_check = last_us_trip.to_frame().join(last_dates)
eviction_check["evicted"] = eviction_check["date_last_US_trip"] >= eviction_check["max_date"]

eviction_suspicion = (
    usa_trips
    .sort_values("Arrival_Date")
    .drop_duplicates(subset=["IMO_Number"], keep="last")
    .merge(eviction_check[["evicted", "date_last_US_trip"]], on="IMO_Number")
    .query("evicted")
    [["IMO_Number", "Flag", "Owner", "Vessel_Type", "Next_Country", "date_last_US_trip"]]
    .drop_duplicates(subset=["IMO_Number"])
    .rename(columns={
        "IMO_Number": "imo",
        "Flag": "flag",
        "Owner": "owner",
        "Vessel_Type": "vessel_type",
        "Next_Country": "next_country",
    })
)
eviction_suspicion["date_last_US_trip"] = pd.to_datetime(eviction_suspicion["date_last_US_trip"])
eviction_suspicion["date_last_us_trip_year"] = eviction_suspicion["date_last_US_trip"].dt.year

# --- 2b. Top / Bottom 30 origins + CSV exports -----------------------------
usa_conn = overseas[(overseas["iso3_j"] == "USA") & (overseas["iso3_i"] != "USA")]
# Exclude GIB (British Overseas Territory) before ranking sovereign states
usa_conn_sov = usa_conn[usa_conn["iso3_i"] != "GIB"]
top30    = usa_conn_sov["iso3_i"].value_counts().nlargest(30).index
bottom30 = usa_conn_sov["iso3_i"].value_counts().nsmallest(30).index

overseas["top_30"]    = overseas["iso3_i"].isin(top30).astype(int)
overseas["bottom_30"] = overseas["iso3_i"].isin(bottom30).astype(int)

merged_ev = pd.merge(overseas, eviction_suspicion, on="imo", how="inner")
merged_ev["connection"]     = 1
merged_ev["year_relative"]  = merged_ev["year"] - merged_ev["date_last_us_trip_year"]

# Total connections per (imo, year) across all destinations — needed by 7_b eviction regressions
_conn_total = overseas.groupby(["imo", "year"]).size().reset_index(name="connection_totale")
merged_ev = merged_ev.merge(_conn_total, on=["imo", "year"], how="left")

merged_ev[merged_ev["top_30"] == 0].to_csv(PROCESSED_DIR /"eviction_data_all.csv")
merged_ev.to_csv(PROCESSED_DIR /"eviction_data_full.csv")  # unfiltered — used for neighbor eviction

# =============================================================================
# PART 3 – SWITCHERS MOVEMENT IN THE WORLD (Lloyd's)
# =============================================================================
df_no_dup_2["imo"] = df_no_dup_2["IMO_Number"]

merge_prov_1 = pd.merge(overseas, df_no_dup_2, on="imo", how="inner")
merge_prov_1["switchers"] = (
    (merge_prov_1["arrivaldate_j"] >= merge_prov_1["date_switch"])
    .astype(int)
)
merge_prov_1["connection"] = 1

# =============================================================================
# PART 4 – IMO SIGNATURE DATABASE
# =============================================================================
world_url = "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_0_countries.zip"
world_geo = gpd.read_file(world_url)[
    ["ISO_A2_EH", "INCOME_GRP", "REGION_UN", "SUBREGION", "REGION_WB", "ECONOMY", "ADMIN", "CONTINENT"]
].rename(columns={"ISO_A2_EH": "iso2"})

bw_convention = pd.read_stata(RAW_DIR /"imo_convention_dates.dta").drop(columns=["country", "iso3"])
bw_convention["implemntation_date"] = pd.to_datetime(bw_convention["implemntation_date"])
bw_convention["year"] = bw_convention["implemntation_date"].dt.year

cols_suffix = ["action", "notification_date", "implemntation_date", "iso2"]
bw_conv_i = add_suffix(bw_convention, cols_suffix, "_i").assign(IMO_convention_i=1)
bw_conv_j = add_suffix(bw_convention, cols_suffix, "_j").assign(IMO_convention_j=1)

bw_convention_i_official = bw_conv_i[
    ["iso2_i", "IMO_convention_i", "implemntation_date_i", "notification_date_i"]
]
bw_convention_j_official = bw_conv_j[
    ["iso2_j", "IMO_convention_j", "implemntation_date_j", "notification_date_j"]
]

# =============================================================================
# PART 5 – COUNTRY CONNECTION COUNT
# =============================================================================
overseas["connection"] = 1
country_connection = (
    overseas[overseas["iso2_j"] != "-"]
    .groupby(["iso2_j", "year"])[["connection"]]
    .sum().reset_index()
)
country_connection_j = country_connection.rename(columns={"connection": "connection_number_j"})
country_connection_i = (
    country_connection_j
    .rename(columns={"connection_number_j": "connection_number_i", "iso2_j": "iso2_i"})
)

# =============================================================================
# PART 6 – WORLD MERGE (Lloyd's + BWTS + country data)
# =============================================================================
world_i = world_geo.add_suffix("_i")
world_j = world_geo.add_suffix("_j")

with_country = (
    merge_prov_1
    .merge(world_j, on="iso2_j", how="inner")
    .merge(world_i, on="iso2_i", how="inner")
)

# --- Port-level aggregation -------------------------------------------------
# Top 20 origin ports
usa_port_conn = with_country[(with_country["iso3_j"] == "USA") & (with_country["iso3_i"] != "USA")]
top20_ports   = usa_port_conn["porti"].value_counts().nlargest(20).index
with_country["top_15"] = with_country["porti"].isin(top20_ports).astype(int)

aggregated_port = (
    with_country
    .groupby(["imo", "iso2_i", "iso3_i", "iso2_j", "iso3_j", "porti", "portj", "year"])
    .agg(
        connection=("connection", "sum"),
        date_switch_year=("date_switch_year", "max"),
        date_switch=("date_switch", "min"),
        type_vessel=("Vessel_Type", "first"),
        owner=("Owner", "first"),
        flag=("Flag", "first"),
        group=("group", "first"),
        switchers=("switchers", "max"),
        income_level_j=("INCOME_GRP_j", "first"),
        region_un_j=("REGION_UN_j", "first"),
        subregion_j=("SUBREGION_j", "first"),
        economy_j=("ECONOMY_j", "first"),
        income_level_i=("INCOME_GRP_i", "first"),
        region_un_i=("REGION_UN_i", "first"),
        subregion_i=("SUBREGION_i", "first"),
        economy_i=("ECONOMY_i", "first"),
        deadweight=("Deadweight", "first"),
        longueur=("longueur", "first"),
        largeur=("largeur", "first"),
        top_15=("top_15", "first"),
    )
    .reset_index()
    .pipe(lambda d: d[d["type_vessel"] != ""])
)
aggregated_port["connection_totale"] = aggregated_port.groupby(["imo", "year"])["connection"].transform("sum")
aggregated_port["deadweight_totale"] = aggregated_port.groupby(["imo", "year"])["deadweight"].transform("sum")

# Merge auxiliary data (port level)
final_port = sequential_merge(
    aggregated_port,
    (bw_convention_i_official, ["iso2_i"]),
    (bw_convention_j_official, ["iso2_j"]),
    (country_connection_j,    ["iso2_j", "year"]),
    (country_connection_i,    ["iso2_i", "year"]),
)
final_port[["IMO_convention_i", "IMO_convention_j"]] = (
    final_port[["IMO_convention_i", "IMO_convention_j"]].fillna(0)
)

# Cylindré panel (only ships present for all 5 years 2015–2019)
imo_full = (
    final_port[final_port["year"].between(2015, 2019)]
    .groupby("imo")["year"].nunique()
)
valid_imo = imo_full[imo_full == 5].index
final_port_cyl = final_port[final_port["imo"].isin(valid_imo)].copy()
final_port_cyl["owner"] = final_port_cyl["owner"].apply(clean_text)

aggregated_port.to_csv(PROCESSED_DIR /"final_data_official_port_tech_2.csv")
final_port_cyl.to_csv(PROCESSED_DIR /"final_data_official_port_cylindre_tech_2.csv")

# --- Country-level aggregation ----------------------------------------------
aggregated_country = (
    with_country
    .groupby(["imo", "iso2_i", "iso3_i", "iso2_j", "iso3_j", "year"])
    .agg(
        connection=("connection", "sum"),
        date_switch_year=("date_switch_year", "max"),
        date_switch=("date_switch", "min"),
        type_vessel=("Vessel_Type", "first"),
        owner=("Owner", "first"),
        flag=("Flag", "first"),
        group=("group", "first"),
        switchers=("switchers", "max"),
        income_level_j=("INCOME_GRP_j", "first"),
        region_un_j=("REGION_UN_j", "first"),
        subregion_j=("SUBREGION_j", "first"),
        economy_j=("ECONOMY_j", "first"),
        income_level_i=("INCOME_GRP_i", "first"),
        region_un_i=("REGION_UN_i", "first"),
        subregion_i=("SUBREGION_i", "first"),
        economy_i=("ECONOMY_i", "first"),
        deadweight=("Deadweight", "first"),
        longueur=("longueur", "first"),
        largeur=("largeur", "first"),
    )
    .reset_index()
    .pipe(lambda d: d[d["type_vessel"] != ""])
)

final_country = sequential_merge(
    aggregated_country,
    (bw_convention_i_official, ["iso2_i"]),
    (bw_convention_j_official, ["iso2_j"]),
    (country_connection_j,    ["iso2_j", "year"]),
    (country_connection_i,    ["iso2_i", "year"]),
)
final_country[["IMO_convention_i", "IMO_convention_j"]] = (
    final_country[["IMO_convention_i", "IMO_convention_j"]].fillna(0)
)

final_data = (
    final_country[final_country["imo"].notna()]
    .query("iso2_i != '-' and iso2_j != '-'")
    .copy()
)
final_data["flag"]  = final_data["flag"].str.replace(",", "", regex=False)
final_data["owner"] = final_data["owner"].str.replace(r"[^\w\s]", "", regex=True)
final_data["connection_totale"] = final_data.groupby(["imo", "year"])["connection"].transform("sum")

# Top-40 origin countries for US routes
top40 = (
    final_data[final_data["iso3_j"] == "USA"]["iso3_i"]
    .value_counts().nlargest(40).index
)
final_data["top_15"] = final_data["iso3_i"].isin(top40).astype(int)



# =============================================================================
# FIGURE: Ballast Water Exchange by Zone (D1) → D1_ballast_water_exchange_by_zone.png
# =============================================================================
# Build territory-assigned BWE from tank-level data + EEZ shapefile
import geopandas as gpd

tank = pd.read_csv(RAW_DIR / "nbic_tank_level_ballast.csv", low_memory=False,
                   usecols=["BWE_Lat", "BWE_Lon", "BWE_MT", "Arrival_Date"])
tank = tank.rename(columns={"BWE_Lat": "bwe_lat", "BWE_Lon": "bwe_lon",
                             "BWE_MT": "bwe_mt"})
tank["year"] = pd.to_numeric(tank["Arrival_Date"].str[:4], errors="coerce")
tank = tank.dropna(subset=["bwe_lat", "bwe_lon", "year", "bwe_mt"])
tank = tank[(tank["bwe_lat"].abs() <= 90) & (tank["bwe_lon"].abs() <= 180)]

# Spatial join with marine EEZ to get Territory1
tank_gdf = gpd.GeoDataFrame(
    tank, geometry=gpd.points_from_xy(tank["bwe_lon"], tank["bwe_lat"]),
    crs="EPSG:4326"
)
eez = gpd.read_file(RAW_DIR / "marine_eez_world.gpkg")
bw_raw = gpd.sjoin(tank_gdf, eez[["Territory1", "geometry"]], how="inner",
                   predicate="within")
bw_raw = bw_raw.drop(columns=["geometry", "index_right"], errors="ignore")

# Aggregate BWE by territory and year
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
plt.ylabel("Sum of Ballast Water exchange (Millions of tons)")
plt.legend(title="Marine Exclusive economic zone")
plt.tight_layout()
plt.savefig(APPENDIX_DIR / "2_D1_ballast_water_exchange_by_zone.png",
            dpi=300, bbox_inches="tight")
plt.close()
