"""
8_placebo_pathway.py
====================
Non-ballast pathway placebo test.

This script is a STANDALONE robustness check. It reads the same unified panel
as 7_triple_diff.py, but defines a different treatment group: species whose
Caribbean invasion is dominated by NON-BALLAST pathways (hull fouling, dry
aquaculture escape, aquarium release). If the paper's main triple-diff is
truly identifying a BWE-drift-specific effect, these species should NOT show
a 2012 or 2015 differential response to BWE drift — because they did not
arrive via mid-ocean ballast-water exchange.

If this script returns a clean null (Exch and Treat coefficients for the
non-ballast species insignificant), it materially strengthens the paper's
main identification.

If it returns a positive differential of similar magnitude to the main
triple-diff, it means our Section 5.3 coefficients may reflect a general
post-2012 intensification of maritime-vectored introductions rather than
a BWE-specific effect.

---
FABIEN TO JULIE (2026-04-16):
Julie, please run this placebo check while I'm finalizing the text. Context:
the pre-submission review flagged that our Section 5.3 triple-diff might be
picking up a 2012 break in maritime activity IN GENERAL rather than in the
BWE channel specifically. To isolate the BWE channel, we need to show that
species whose Caribbean invasion history is NOT dominated by ballast water
(hull fouling, aquarium release) do NOT respond to BWE drift × era.

What the script does:
  - Treatment group: hull-fouling-only species (Bugula neritina, Hydroides
    spp., Ascidia sydneiensis, Styela plicata, Didemnum perlucidum). These
    have SHORT pelagic larval duration and do not disperse via open-ocean
    currents.
  - Control group: same native non-prey species as 7_triple_diff.py
  - Same triple-diff spec as Section 5.3.

Expected outcome: the triple-diff coefficients on exch_sqb_nn and
treat_sqb_nn should be close to zero (and preferably insignificant). If they
are, we add a sentence in Section 5.3 and the paper is stronger. If they
are not, we need to think.

Sample size warning: combined hull-fouling treatment group is ~87 records,
so power is limited. If results come back insignificant with wide CIs,
interpret that as "consistent with a null" rather than "clean placebo
failure." If results come back significantly positive, that's a real
concern.

If this script breaks or is found to be wrong, DELETE IT: it is not wired
into master.py or into any paper output. It is a standalone robustness
check that lives on its own. You can also delete without any side effects.
---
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

# =====================================================================
# NON-BALLAST TREATMENT GROUP
# Species that (i) are flagged by WRiMS as introduced in the Caribbean and
# (ii) have short pelagic larval duration OR are known to be introduced
# primarily through hull fouling / aquarium release / aquaculture escape,
# NOT via mid-ocean ballast-water exchange.
# =====================================================================
NON_BALLAST_TREATMENT = {
    # Hull-fouling bryozoans (short PLD, days)
    "Bugula neritina",
    "Watersipora subtorquata",
    "Celleporaria brunnea",
    # Hull-fouling serpulid worms (larvae settle fast)
    "Hydroides elegans",
    "Hydroides sanctaecrucis",
    "Ficopomatus enigmaticus",
    # Hull-fouling tunicates (short PLD, hours to days)
    "Ascidia sydneiensis",
    "Styela plicata",
    "Didemnum perlucidum",
    "Ciona intestinalis",
    "Botrylloides violaceus",
}

# Control group: same as 7_triple_diff.py (Caribbean natives not known to
# be lionfish prey). Keep identical for apples-to-apples comparison.
NATIVE_CONTROL = {
    "Callinectes bocourti", "Callinectes sapidus",
    "Lutjanus analis",
    "Seriola rivoliana", "Rachycentron canadum",
    "Rhincodon typus", "Galeocerdo cuvier",
    "Carcharhinus falciformis", "Sphyrna mokarran",
    "Pristis pectinata",
    "Acanthostracion polygonium", "Sphoeroides testudineus",
    "Eucidaris tribuloides",
    "Crassostrea rhizophorae", "Pteria colymbus",
    "Trididemnum solidum",
    "Chaetodipterus faber", "Aluterus monoceros",
    "Ablennes hians", "Tylosurus crocodilus", "Platax orbicularis",
}


def main():
    print("=" * 70)
    print("8_placebo_pathway.py -- non-ballast pathway placebo")
    print("=" * 70)

    df = pd.read_csv(PROCESSED / "D1_unified_segment_data.csv")
    for col in ["occurence", "bwe_drift", "mean_sst"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["segment_id"] = df["segment_id"].astype(str)
    df["species"] = df["species"].astype(str)
    df["sqrt_bwe"] = np.sqrt(df["bwe_drift"].clip(lower=0))
    df["exchange_era"] = ((df["year"] >= 2012) & (df["year"] <= 2015)).astype(int)
    df["treatment_era"] = (df["year"] >= 2016).astype(int)

    # Subset to placebo treatment + native control
    keep = df[df["species"].isin(NON_BALLAST_TREATMENT | NATIVE_CONTROL)].copy()
    keep["non_ballast"] = keep["species"].isin(NON_BALLAST_TREATMENT).astype(int)
    keep["sqb_nb"] = keep["sqrt_bwe"] * keep["non_ballast"]
    keep["exch_sqb_nb"] = keep["exchange_era"] * keep["sqb_nb"]
    keep["treat_sqb_nb"] = keep["treatment_era"] * keep["sqb_nb"]
    keep["segyear"] = keep["segment_id"] + "_" + keep["year"].astype(str)
    keep = keep.dropna(subset=["occurence", "sqrt_bwe", "mean_sst"]).copy()

    n_treat_species = keep[keep["non_ballast"] == 1]["species"].nunique()
    n_ctrl_species = keep[keep["non_ballast"] == 0]["species"].nunique()
    n_treat_rec = int(keep[keep["non_ballast"] == 1]["occurence"].sum())
    n_ctrl_rec = int(keep[keep["non_ballast"] == 0]["occurence"].sum())

    print(f"\nNon-ballast treatment group: {n_treat_species} species / {n_treat_rec:,} records")
    print(f"Native control group:        {n_ctrl_species} species / {n_ctrl_rec:,} records")
    print(f"Panel: {len(keep):,} species-segment-year rows, "
          f"{keep['segment_id'].nunique()} segments, "
          f"{keep['iso3'].nunique()} countries")

    if n_treat_rec < 50:
        print("\nWARNING: Non-ballast treatment group has very few records. "
              "Interpret coefficients with caution; SEs will be wide.")

    # Main placebo spec (same as 7_triple_diff.py Column 2 structure)
    print("\n" + "-" * 70)
    print("PLACEBO: triple diff with non-ballast treatment group")
    print("-" * 70)
    f_td = ("occurence ~ exch_sqb_nb + treat_sqb_nb + sqb_nb "
            "| segyear + species")
    try:
        m = pf.fepois(f_td, data=keep, vcov={"CRV1": "iso3"}, fixef_rm="singleton")
        coef = m.coef()
        se = m.se()
        pval = m.pvalue()
        print(f"  Exch x sqrt(BWE) x NonBallast:  {coef['exch_sqb_nb']:+.4f}  "
              f"(SE {se['exch_sqb_nb']:.4f}, p {pval['exch_sqb_nb']:.3f})")
        print(f"  Treat x sqrt(BWE) x NonBallast: {coef['treat_sqb_nb']:+.4f}  "
              f"(SE {se['treat_sqb_nb']:.4f}, p {pval['treat_sqb_nb']:.3f})")
        print(f"  sqrt(BWE) x NonBallast (base):  {coef['sqb_nb']:+.4f}  "
              f"(SE {se['sqb_nb']:.4f}, p {pval['sqb_nb']:.3f})")
        print(f"  N = {int(m._N):,}")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}")
        print("  Likely cause: treatment group is too small / too sparse "
              "for the FE structure to be identified. Consider loosening "
              "the classification (e.g. include slower-establishing "
              "ballast-water species as a joint placebo).")
        return

    print("\n" + "=" * 70)
    print("Interpretation guidance:")
    print("=" * 70)
    print("  If BOTH era coefficients are small and insignificant:")
    print("    -> Clean placebo. Main triple-diff identification survives.")
    print("  If ONE is significant but of similar magnitude to main:")
    print("    -> Ambiguous. Possibly general maritime-activity intensification.")
    print("  If BOTH are significant and similar to main:")
    print("    -> Main triple-diff may not be BWE-specific. Revise narrative.")
    print("=" * 70)


if __name__ == "__main__":
    main()
