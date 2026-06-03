# =============================================================================
# PHEWAS ANALYSIS PIPELINE
# =============================================================================
# 1. Generate Table X2 (ICD–Phecode association summary)
# 2. Create SNP overlap Venn diagram
# 3. Export SNP overlap groups
# 4. Annotate cluster-specific SNP sets
# =============================================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib_venn import venn3_unweighted

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

PATH = "/Users/Hp/Desktop/AMI_analysis/AMI_analysis/"

ACUTE_FILE = "PheWAS_phecodes_features_ACUTE_CARD_unique.csv"
CARDIOMIX_FILE = "PheWAS_phecodes_features_CARDIOMIX_unique.csv"
SMO_CARD_FILE = "PheWAS_phecodes_features_SMO_CARD_unique.csv"

SIGNIFICANCE_THRESHOLD = 0.05

# =============================================================================
# SECTION 1: TABLE X2
# =============================================================================

print("\n================================================")
print("Generating Table X2")
print("================================================")

df = pd.read_csv(PATH + SMO_CARD_FILE)

df.columns = df.columns.str.strip()

df["p.value"] = pd.to_numeric(
    df["p.value"],
    errors="coerce"
)

df["is_significant"] = (
    df["p.value"] < SIGNIFICANCE_THRESHOLD
)

group_cols = [
    "Theme",
    "ICD",
    "Phecode",
    "PhecodeString",
]

summary_rows = []

for keys, group in df.groupby(group_cols):

    theme, icd, phecode, phecode_string = keys

    significant_snps = (
        group.loc[group["is_significant"], "snp"]
        .nunique()
    )

    top_row = group.loc[group["p.value"].idxmin()]

    pval = top_row["p.value"]

    if pd.isna(pval):
        pval_fmt = ""

    elif pval < 0.0001:
        pval_fmt = "<0.0001"

    else:
        pval_fmt = f"{pval:.4f}"

    summary_rows.append(
        {
            "Theme": theme,
            "ICD code": icd,
            "Phecode": phecode,
            "Phecode description": phecode_string,
            "Significant SNPs": significant_snps,
            "Top SNP": top_row["snp"],
            "Top SNP p-value": pval_fmt,
            "Top SNP OR": (
                round(top_row["odds.ratio"], 3)
                if pd.notna(top_row["odds.ratio"])
                else np.nan
            ),
            "Top SNP Gene": top_row["gene_name"],
        }
    )

summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df.sort_values(
    ["Theme", "Significant SNPs"],
    ascending=[True, False]
)

summary_df.to_csv(
    PATH + "SMO_CARD_PheWAS_ICD_Summary.csv",
    index=False
)

print(
    f"✓ Saved: {PATH}SMO_CARD_PheWAS_ICD_Summary.csv"
)

# =============================================================================
# SECTION 2: LOAD CLUSTER FILES
# =============================================================================

print("\n================================================")
print("Loading Cluster SNP Files")
print("================================================")

df_acute = pd.read_csv(PATH + ACUTE_FILE)

df_cardiomix = pd.read_csv(PATH + CARDIOMIX_FILE)

df_smocard = pd.read_csv(PATH + SMO_CARD_FILE)

acute_snps = set(df_acute["snp"])

cardiomix_snps = set(df_cardiomix["snp"])

smocard_snps = set(df_smocard["snp"])

print(f"ACUTE-CARD SNPs: {len(acute_snps)}")
print(f"CARDIOMIX SNPs: {len(cardiomix_snps)}")
print(f"SMO-CARD SNPs: {len(smocard_snps)}")

# =============================================================================
# SECTION 3: SNP OVERLAP VENN DIAGRAM
# =============================================================================

print("\n================================================")
print("Creating Venn Diagram")
print("================================================")

plt.figure(figsize=(12, 10))

venn = venn3_unweighted(
    [acute_snps, cardiomix_snps, smocard_snps],
    set_labels=(
        "ACUTE-CARD",
        "CARDIOMIX",
        "SMO-CARD",
    ),
)

if venn:

    color_map = {
        "100": "#C40000",
        "010": "#F7B372",
        "001": "#F067B4",
        "110": "#D95F29",
        "101": "#D9004C",
        "011": "#F28989",
        "111": "#E63946",
    }

    for region, color in color_map.items():

        patch = venn.get_patch_by_id(region)

        if patch:
            patch.set_color(color)

    for label in venn.set_labels:

        if label:
            label.set_fontsize(18)
            label.set_fontweight("bold")

    for label in venn.subset_labels:

        if label:
            label.set_fontsize(18)

plt.tight_layout()

plt.savefig(
    PATH + "Venn_diagrams_Cluster_PheWAS_snps.svg",
    bbox_inches="tight"
)

plt.savefig(
    PATH + "Venn_diagrams_Cluster_PheWAS_snps.pdf",
    bbox_inches="tight"
)

plt.show()

print("✓ Venn diagram saved")

# =============================================================================
# SECTION 4: EXTRACT SNP OVERLAP GROUPS
# =============================================================================

print("\n================================================")
print("Exporting SNP Groups")
print("================================================")

A = acute_snps
C = cardiomix_snps
S = smocard_snps

results = {
    "ACUTE-CARD_Only": A - (C | S),
    "CARDIOMIX_Only": C - (A | S),
    "SMO-CARD_Only": S - (A | C),

    "ACUTE-CARD_vs_CARDIOMIX_Only": (A & C) - S,
    "ACUTE-CARD_vs_SMO-CARD_Only": (A & S) - C,
    "CARDIOMIX_vs_SMO-CARD_Only": (C & S) - A,

    "All_Three_Clusters": A & C & S,
}

for group_name, snps in results.items():

    output_df = pd.DataFrame(
        sorted(list(snps)),
        columns=["snp"]
    )

    output_file = (
        PATH +
        f"{group_name}_snps.csv"
    )

    output_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"✓ {group_name}: "
        f"{len(output_df)} SNPs"
    )

# =============================================================================
# SECTION 5: ANNOTATE SNP GROUP
# =============================================================================
# Example:
# Merge SMO-CARD-only SNPs back to full SMO-CARD PheWAS file
# =============================================================================

print("\n================================================")
print("Annotating SMO-CARD-only SNPs")
print("================================================")

snp_group = pd.read_csv(
    PATH + "SMO-CARD_Only_snps.csv"
)

annotated = snp_group.merge(
    df_smocard,
    on="snp",
    how="left"
)

annotated.to_csv(
    PATH + "PheWAS_phecodes_snps_SMO_CARD_snps.csv",
    index=False
)

print(
    "✓ Saved: "
    "PheWAS_phecodes_snps_SMO_CARD_snps.csv"
)

print("\nAnalysis Complete.")