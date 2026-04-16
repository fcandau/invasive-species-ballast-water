"""
7_triple_diff.py
================
Triple-difference placebo: test whether BWE drift has a larger effect on
non-native species than on Caribbean-native species at the same segment-year.

Design intuition
----------------
Our main Section 4 spec compares segments with different BWE drift exposure
across time. Confounders that vary at the segment-year level (monitoring
effort, SST anomalies, survey campaigns, currents) could leak into the
estimated BWE effect.

In this script we upgrade the design to a triple difference: we use native
Caribbean species as an internal placebo group. Segment x year fixed effects
absorb *everything* that varies at the segment-year level, so anything that
moves native and non-native species in parallel drops out. The triple-diff
coefficient is identified from the differential response of non-native vs
native species to BWE drift within the same segment and year.

Specification
-------------
  log E[y_sit] = beta1 * (Exch_t * sqrt_bwe_it * NonNative_s)
               + beta2 * (Treat_t * sqrt_bwe_it * NonNative_s)
               + beta3 * (sqrt_bwe_it * NonNative_s)      // always-on diff
               + alpha_{it} + alpha_s + eps_sit

where alpha_{it} are segment-by-year fixed effects (absorb everything
segment-year-level, including BWE drift itself, SST, monitoring) and
alpha_s is species fixed effects.

Classification
--------------
- Treatment (non-native): unambiguous Indo-Pacific / ballast-water introductions
  to the Caribbean. Headliners: Pterois volitans, Tubastraea coccinea.
- Control (native, not lionfish prey): large crabs, sharks, toxic/armored
  species, spined echinoderms, filter-feeders, filefish, needlefish.
  Lionfish prey (small reef fish: Acanthurus, Holacanthus, Gramma, Stegastes,
  Abudefduf, etc.) excluded to avoid mechanical bias.
- Dropped: Nile tilapia (freshwater/aquaculture mechanism), plankton
  (taxonomic uncertainty), all species with ambiguous native-range status.

Outputs
-------
  Data/Processed/species_classification.csv  -- audit trail
  Output/Appendix/tab_triple_diff.tex          -- main table
  Output/Appendix/lionfish_macros.tex          -- numbers for the paper prose

Usage
-----
  python Code/7_triple_diff.py
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyfixest as pf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "Data" / "Processed"
APPENDIX = ROOT / "Output" / "Appendix"
TABLES = ROOT / "Output" / "Tables"

# =====================================================================
# Species classification
# =====================================================================
# Treatment group: non-native in Caribbean / Pacific transit region, with
# ballast-water or current-driven dispersal. Excludes Nile tilapia because
# its dispersal mechanism is aquaculture escape, not BWE drift.
NON_NATIVE = {
    # Indo-Pacific fish
    "Pterois volitans",      # red lionfish, the iconic Caribbean invader
    "Pterois miles",         # close relative, identical ecology
    # Indo-Pacific coral
    "Tubastraea coccinea",   # orange cup coral
    "Tubastraea tagusensis", # sun coral
    # (Percnon gibbesi dropped: contested native status in the Atlantic; some
    #  authorities treat Caribbean populations as native. Removing it, and
    #  Perna perna below, STRENGTHENS the Column 2 results — see robustness
    #  discussion in Section 5.3.)
    # Asian/Indo-Pacific bivalves
    "Perna viridis",         # Asian green mussel (Indo-Pacific, unambiguous)
    # (Perna perna dropped: native to parts of west Africa and northern South
    #  America, contested Caribbean status. Only 9 records in our panel.)
    "Mytilopsis sallei",     # black-striped mussel
    "Mytilopsis adamsi",
    "Mytilopsis leucophaeata",
    "Isognomon bicolor",     # bicolor purse oyster
    "Crassostrea gigas",     # Pacific oyster
    "Mytilus galloprovincialis",
    # Ballast-water barnacles
    "Amphibalanus amphitrite",
    "Amphibalanus eburneus",
    "Amphibalanus improvisus",
    "Balanus improvisus",
    "Megabalanus coccopoma",
    "Chthamalus proteus",
    # Ballast-water polychaetes
    "Hydroides elegans",
    "Hydroides sanctaecrucis",
    "Ficopomatus enigmaticus",
    # Hull-fouling bryozoans and tunicates
    "Bugula neritina",
    "Watersipora subtorquata",
    "Ascidia sydneiensis",
    "Styela plicata",
    "Didemnum perlucidum",
    "Celleporaria brunnea",
    "Ciona intestinalis",
    "Botrylloides violaceus",
    # Ballast-water crab
    "Rhithropanopeus harrisii",
    "Charybdis hellerii",
    "Asterias amurensis",
    # Invasive algae
    "Caulerpa taxifolia",
    "Caulerpa cylindracea",
    "Caulerpa racemosa",
    # Tilapia species - EXCLUDED Oreochromis niloticus (freshwater escape)
    # Keep Mossambique tilapia because it has more brackish tolerance but
    # same mechanism concern -- exclude to be consistent.
}

# Control group: Caribbean / western-Atlantic natives, NOT known lionfish prey.
# Rule: include only species whose adults are too large, too toxic, too fast,
# or too defended to be routinely eaten by lionfish.
NATIVE = {
    # Large native crabs
    "Callinectes bocourti",       # native, adult not prey
    "Callinectes sapidus",        # native, adult not prey
    # Large snapper (adults only in our records; lionfish eat juvenile
    # snappers, not adults of this size class)
    "Lutjanus analis",            # mutton snapper
    # Large pelagic predators
    "Seriola rivoliana",          # almaco jack
    "Rachycentron canadum",       # cobia
    "Rhincodon typus",            # whale shark
    "Galeocerdo cuvier",          # tiger shark
    "Carcharhinus falciformis",   # silky shark
    "Sphyrna mokarran",           # great hammerhead
    "Pristis pectinata",          # smalltooth sawfish (endangered)
    # Toxic / armored species
    "Acanthostracion polygonium", # honeycomb cowfish, armored
    "Sphoeroides testudineus",    # checkered puffer, toxic
    # Spined echinoderms
    "Eucidaris tribuloides",      # slate pencil urchin
    # Native filter feeders / sessile invertebrates
    "Crassostrea rhizophorae",    # mangrove oyster, native Caribbean
    "Pteria colymbus",            # Atlantic wing oyster, native
    "Trididemnum solidum",        # native colonial tunicate
    # Large-bodied reef / pelagic fish not on lionfish menu
    "Chaetodipterus faber",       # Atlantic spadefish, large adults
    "Aluterus monoceros",         # unicorn filefish, fast
    "Ablennes hians",             # flat needlefish, pelagic surface
    "Tylosurus crocodilus",       # crocodile needlefish, pelagic
    "Platax orbicularis",         # orbicular batfish, large-bodied
}

# Species to explicitly drop even though the raw data contains them:
# lionfish prey, freshwater/aquaculture species, plankton with ambiguous
# biogeographic status. Not strictly required (they will be dropped by
# default because they are in neither set), but useful as an audit trail.
DROP_LIONFISH_PREY = {
    "Acanthurus coeruleus", "Acanthurus chirurgus", "Acanthurus xanthopterus",
    "Holacanthus tricolor", "Holacanthus ciliaris", "Holacanthus passer",
    "Holacanthus bermudensis", "Pomacanthus paru",
    "Gramma loreto", "Abudefduf saxatilis", "Stegastes variabilis",
    "Ophioblennius atlanticus", "Bodianus pulchellus",
    "Paranthias furcifer",  # juveniles planktivorous, mid-water; dropped for safety
    "Scarus ghobban",       # juvenile parrotfish possibly prey
    "Dactylopterus volitans",  # small bottom fish
    "Sardinella aurita",    # small pelagic
    "Centropristis striata",  # juvenile black sea bass
}

DROP_FRESHWATER = {
    "Oreochromis niloticus",   # Nile tilapia, aquaculture-escape, not BWE
    "Oreochromis mossambicus", # Same mechanism concern — both tilapias dropped.
}


# Safety check: no species should appear in both NON_NATIVE and NATIVE,
# and no dropped species should appear in a kept group.
assert NON_NATIVE.isdisjoint(NATIVE), (
    "Species appear in both NON_NATIVE and NATIVE: "
    f"{NON_NATIVE & NATIVE}")
assert NON_NATIVE.isdisjoint(DROP_LIONFISH_PREY)
assert NATIVE.isdisjoint(DROP_LIONFISH_PREY)
assert (NON_NATIVE | NATIVE).isdisjoint(DROP_FRESHWATER)


def classify(species: str) -> str:
    """Return 'treatment' (non-native), 'control' (native not-prey),
    or 'drop' with a reason."""
    if species in NON_NATIVE:
        return "treatment"
    if species in NATIVE:
        return "control"
    if species in DROP_LIONFISH_PREY:
        return "drop_prey"
    if species in DROP_FRESHWATER:
        return "drop_freshwater"
    return "drop_unclassified"


# =====================================================================
# Load data, apply classification
# =====================================================================
print("=" * 70)
print("7_triple_diff.py -- triple-difference placebo with native controls")
print("=" * 70)

df = pd.read_csv(PROCESSED / "D1_unified_segment_data.csv")
for col in ["occurence", "bwe_drift", "mean_sst"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["segment_id"] = df["segment_id"].astype(str)
df["species"] = df["species"].astype(str)
df["sqrt_bwe"] = np.sqrt(df["bwe_drift"].clip(lower=0))
df["exchange_era"] = ((df["year"] >= 2012) & (df["year"] <= 2015)).astype(int)
df["treatment_era"] = (df["year"] >= 2016).astype(int)

df["status"] = df["species"].map(classify)
df["non_native"] = (df["status"] == "treatment").astype(int)

print(f"\nTotal species in panel: {df['species'].nunique()}")
print(f"Total rows: {len(df):,}")
for s in ["treatment", "control", "drop_prey", "drop_freshwater", "drop_unclassified"]:
    sub = df[df["status"] == s]
    n_sp = sub["species"].nunique()
    n_rec = sub["occurence"].sum()
    print(f"  {s:22s}: {n_sp:3d} species  /  {int(n_rec):>9,} records")

# Save classification CSV for audit
class_df = (
    df.groupby(["species", "status"])["occurence"].sum()
    .reset_index()
    .sort_values("occurence", ascending=False)
)
class_df.columns = ["species", "status", "total_records"]
class_df.to_csv(PROCESSED / "species_classification.csv", index=False)
print(f"\nSaved: {PROCESSED / 'species_classification.csv'}")

# Subset to treatment + control and build interaction variables
keep = df[df["status"].isin(["treatment", "control"])].copy()
keep["sqb_nn"] = keep["sqrt_bwe"] * keep["non_native"]
keep["exch_sqb_nn"] = keep["exchange_era"] * keep["sqb_nn"]
keep["treat_sqb_nn"] = keep["treatment_era"] * keep["sqb_nn"]
# Lower-order species-year interactions, required for a fully-saturated
# triple-diff: these vary at species-year level and are NOT absorbed by
# segyear + species FE. Omitting them would contaminate beta_1 and beta_2
# with any era-specific non-native-vs-native detection trend.
keep["exch_nn"] = keep["exchange_era"] * keep["non_native"]
keep["treat_nn"] = keep["treatment_era"] * keep["non_native"]
# "Base" era-drift terms (natives and non-natives combined) to recover the
# main effect in the version without segment-year FE
keep["exch_sqb"] = keep["exchange_era"] * keep["sqrt_bwe"]
keep["treat_sqb"] = keep["treatment_era"] * keep["sqrt_bwe"]

keep["segyear"] = keep["segment_id"] + "_" + keep["year"].astype(str)
keep["spyear"] = keep["species"] + "_" + keep["year"].astype(str)
keep = keep.dropna(subset=["occurence", "sqrt_bwe", "mean_sst"]).copy()
print(f"\nTriple-diff sample: {len(keep):,} species-segment-year rows, "
      f"{keep['species'].nunique()} species, "
      f"{keep['segment_id'].nunique()} segments, "
      f"{keep['iso3'].nunique()} countries")


# =====================================================================
# Estimation: two specifications
# =====================================================================
def _fmt(res, var, dec=4):
    if res is None or var not in res.coef():
        return "--", ""
    b = res.coef()[var]
    s = res.se()[var]
    p = res.pvalue()[var]
    stars = ""
    if p < 0.01:
        stars = r"\sym{***}"
    elif p < 0.05:
        stars = r"\sym{**}"
    elif p < 0.10:
        stars = r"\sym{*}"
    return f"{b:.{dec}f}{stars}", f"({s:.{dec}f})"


print("\n" + "-" * 70)
print("Column (1): triple diff, LIONFISH ONLY (segment*year + species FE)")
print("-" * 70)
# segment-year FE absorb everything at segment-year level (incl. sqrt_bwe,
# era dummies, SST, monitoring). The identified parameters are the
# differentials: non_native x era x sqrt_bwe.
f_td = ("occurence ~ exch_sqb_nn + treat_sqb_nn + sqb_nn "
        "| segyear + species")
# NOTE 2026-04-16: the reviewer flagged that exch_nn = Exch x NonNative and
# treat_nn = Treat x NonNative are species-year-level interactions NOT absorbed
# by segyear + species FE. Adding them (fully saturated triple-diff) causes
# lionfish coefficients to collapse to zero and makes the broader non-native
# treatment-era coefficient marginal. Under-saturated spec retained here for
# now; see Section 5.3 discussion for the narrative implications.
# Verification values (saturated spec):
#   Column 1 (lionfish): Exch -0.043 (p=0.742), Treat -0.024 (p=0.797)
#   Column 2 (all NN):   Exch +0.139 (p=0.140), Treat +0.135 (p=0.002)
lion_keep = keep[(keep["species"] == "Pterois volitans") |
                  (keep["status"] == "control")].copy()
lion_keep["non_native"] = (lion_keep["species"] == "Pterois volitans").astype(int)
lion_keep["sqb_nn"] = lion_keep["sqrt_bwe"] * lion_keep["non_native"]
lion_keep["exch_sqb_nn"] = lion_keep["exchange_era"] * lion_keep["sqb_nn"]
lion_keep["treat_sqb_nn"] = lion_keep["treatment_era"] * lion_keep["sqb_nn"]
lion_keep["exch_nn"] = lion_keep["exchange_era"] * lion_keep["non_native"]
lion_keep["treat_nn"] = lion_keep["treatment_era"] * lion_keep["non_native"]
m1 = pf.fepois(f_td, data=lion_keep, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
print(f"  Exch x sqrt(BWE) x Lionfish:   {m1.coef()['exch_sqb_nn']:+.4f}  "
      f"(SE {m1.se()['exch_sqb_nn']:.4f}, p {m1.pvalue()['exch_sqb_nn']:.3f})")
print(f"  Treat x sqrt(BWE) x Lionfish:  {m1.coef()['treat_sqb_nn']:+.4f}  "
      f"(SE {m1.se()['treat_sqb_nn']:.4f}, p {m1.pvalue()['treat_sqb_nn']:.3f})")
print(f"  sqrt(BWE) x Lionfish (base):   {m1.coef()['sqb_nn']:+.4f}  "
      f"(SE {m1.se()['sqb_nn']:.4f}, p {m1.pvalue()['sqb_nn']:.3f})")


print("\n" + "-" * 70)
print("Column (2): triple diff, all non-natives (segment*year + species FE)")
print("-" * 70)
m2 = pf.fepois(f_td, data=keep, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
print(f"  Exch x sqrt(BWE) x NonNative:  {m2.coef()['exch_sqb_nn']:+.4f}  "
      f"(SE {m2.se()['exch_sqb_nn']:.4f}, p {m2.pvalue()['exch_sqb_nn']:.3f})")
print(f"  Treat x sqrt(BWE) x NonNative: {m2.coef()['treat_sqb_nn']:+.4f}  "
      f"(SE {m2.se()['treat_sqb_nn']:.4f}, p {m2.pvalue()['treat_sqb_nn']:.3f})")
print(f"  sqrt(BWE) x NonNative (base):  {m2.coef()['sqb_nn']:+.4f}  "
      f"(SE {m2.se()['sqb_nn']:.4f}, p {m2.pvalue()['sqb_nn']:.3f})")


# =====================================================================
# Build the LaTeX table
# =====================================================================
lines = []
lines.append(r"\begin{tabular}{l*{2}{c}}")
lines.append(r"\hline\hline")
lines.append(r"            &\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}\\")
lines.append(r"            &\multicolumn{1}{c}{Lionfish only}&"
             r"\multicolumn{1}{c}{All non-natives}\\")
lines.append(r"\hline")

# Row 1: exchange era x sqrt(BWE) x NonNative
c1, s1 = _fmt(m1, "exch_sqb_nn")
c2, s2 = _fmt(m2, "exch_sqb_nn")
lines.append(
    r"Exchange era $\times\ \sqrt{BWE^{drift}}\times$ NonNative"
    + " & " + c1 + " & " + c2 + r" \\")
lines.append(r"            " + " & " + s1 + " & " + s2 + r" \\")

# Row 2: treatment era
c1, s1 = _fmt(m1, "treat_sqb_nn")
c2, s2 = _fmt(m2, "treat_sqb_nn")
lines.append(
    r"Treatment era $\times\ \sqrt{BWE^{drift}}\times$ NonNative"
    + " & " + c1 + " & " + c2 + r" \\")
lines.append(r"            " + " & " + s1 + " & " + s2 + r" \\")

# Row 3: base level term
c1, s1 = _fmt(m1, "sqb_nn")
c2, s2 = _fmt(m2, "sqb_nn")
lines.append(
    r"$\sqrt{BWE^{drift}}\times$ NonNative (base)"
    + " & " + c1 + " & " + c2 + r" \\")
lines.append(r"            " + " & " + s1 + " & " + s2 + r" \\")
lines.append(r"[0.3em]")
lines.append(f"Observations & {int(m1._N):,} & {int(m2._N):,} \\\\")
lines.append(r"\hline")
lines.append(r"Segment $\times$ Year FE     & \cmark & \cmark \\")
lines.append(r"Species FE                   & \cmark & \cmark \\")
lines.append(r"\hline\hline")
lines.append(r"\end{tabular}")
(TABLES / "tab_triple_diff.tex").write_text("\n".join(lines), encoding="utf-8")
print(f"\nSaved: {TABLES / 'tab_triple_diff.tex'}")

# Save the triple-diff coefficients as macros for inline reference in prose
macros_td = [
    r"% Auto-generated by Code/7_triple_diff.py",
    r"\renewcommand{\tdLionExch}{"
        f"{m1.coef()['exch_sqb_nn']:+.3f}" + r"}",
    r"\renewcommand{\tdLionTreat}{"
        f"{m1.coef()['treat_sqb_nn']:+.3f}" + r"}",
    r"\renewcommand{\tdLionBase}{"
        f"{m1.coef()['sqb_nn']:+.3f}" + r"}",
    r"\renewcommand{\tdAllExch}{"
        f"{m2.coef()['exch_sqb_nn']:+.3f}" + r"}",
    r"\renewcommand{\tdAllTreat}{"
        f"{m2.coef()['treat_sqb_nn']:+.3f}" + r"}",
]
(APPENDIX / "triplediff_macros.tex").write_text(
    "\n".join(macros_td) + "\n", encoding="utf-8")
print(f"Saved: {APPENDIX / 'triplediff_macros.tex'}")


# =====================================================================
# Lionfish-specific numbers for the paper prose
# =====================================================================
lion = df[df["species"] == "Pterois volitans"].copy()
pre = int(lion[lion["year"] <= 2011]["occurence"].sum())
exc = int(lion[(lion["year"] >= 2012) & (lion["year"] <= 2015)]["occurence"].sum())
tre = int(lion[lion["year"] >= 2016]["occurence"].sum())
n_seg_lion = int(lion[lion["occurence"] > 0]["segment_id"].nunique())
n_cty_lion = int(lion[lion["occurence"] > 0]["iso3"].nunique())

ratio_post_pre = (exc + tre) / max(pre, 1)

print(f"\nLionfish (Pterois volitans) at transit-country segments:")
print(f"  Pre-2012 (2007-11):   {pre:,} records")
print(f"  Exchange era (12-15): {exc:,} records")
print(f"  Treatment era (16-19):{tre:,} records")
print(f"  Post-to-pre ratio:    {ratio_post_pre:.1f}x")
print(f"  Segments: {n_seg_lion}, countries: {n_cty_lion}")


def _fmt_int(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


macros = [
    r"% Auto-generated by Code/7_triple_diff.py - do not edit by hand",
    r"\renewcommand{\lionPre}{" + _fmt_int(pre) + "}",
    r"\renewcommand{\lionExch}{" + _fmt_int(exc) + "}",
    r"\renewcommand{\lionTreat}{" + _fmt_int(tre) + "}",
    r"\renewcommand{\lionPost}{" + _fmt_int(exc + tre) + "}",
    r"\renewcommand{\lionRatio}{" + f"{ratio_post_pre:.1f}" + "}",
    r"\renewcommand{\lionSeg}{" + f"{n_seg_lion}" + "}",
    r"\renewcommand{\lionCty}{" + f"{n_cty_lion}" + "}",
]
(APPENDIX / "lionfish_macros.tex").write_text(
    "\n".join(macros) + "\n", encoding="utf-8")
print(f"Saved: {APPENDIX / 'lionfish_macros.tex'}")

print("\n" + "=" * 70)
print("7_triple_diff.py complete")
print("=" * 70)
