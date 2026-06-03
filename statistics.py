# =============================================================================
# ICD ASSOCIATION ANALYSIS BY PROFILE
# =============================================================================

import warnings
from datetime import date

import icd10
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

DATA_DIR = "/Users/Hp/Desktop/tony_AMI_data/"

INPUT_FILE = "pre_AMI_data_with_pre_AMI_profiles.csv"

OUTPUT_FILE = (
    f"Post_AMI_Supplementary_Table_2_"
    f"{date.today().strftime('%Y-%m-%d')}_pre_AMI.csv"
)

PROFILES = [
    "ACUTE-CARD",
    "CARDIOMIX",
    "SMO-CARD",
]

EXCLUDE_COLUMNS = [
    "eid",
    "Age",
    "AMI_age",
    "profile",
    "profile_mapped",
]

EXCLUDE_KEYWORDS = [
    "U071",
    "U072",
    "accidents",
    "pregnancy",
    "childbirth",
    "perinatal",
    "unclassified",
    "symptoms",
    "signs",
]

# =============================================================================
# Utility Functions
# =============================================================================

def get_disease_name(icd_code):
    """
    Return ICD-10 disease description.
    """
    try:
        result = icd10.find(icd_code)
        return result.description if result else None
    except Exception:
        return None


def format_pvalue(p):
    """
    Publication-ready p-value formatting.
    """
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def build_contingency_table(counts, profile_totals):
    """
    Create a present/absent contingency table.
    """
    return np.array(
        [
            [
                counts[profile],
                max(profile_totals[profile] - counts[profile], 0),
            ]
            for profile in PROFILES
        ]
    )


# =============================================================================
# Load Data
# =============================================================================

patient_df = pd.read_csv(
    DATA_DIR + INPUT_FILE,
    encoding="ISO-8859-1",
)

print(f"Loaded {len(patient_df):,} participants")

# =============================================================================
# Identify ICD Columns
# =============================================================================

icd_columns = [
    col
    for col in patient_df.columns
    if col not in EXCLUDE_COLUMNS
]

# =============================================================================
# Filter ICD Codes
# =============================================================================

valid_icd_lookup = {}
unrecognized_codes = []

for code in icd_columns:

    disease_name = get_disease_name(code)

    if disease_name is None:
        unrecognized_codes.append(code)
        continue

    exclude = any(
        keyword.lower() in disease_name.lower()
        for keyword in EXCLUDE_KEYWORDS
    )

    if not exclude:
        valid_icd_lookup[code] = disease_name

print(f"Recognized ICD codes: {len(valid_icd_lookup)}")
print(f"Unrecognized ICD codes: {len(unrecognized_codes)}")

valid_icd_columns = list(valid_icd_lookup.keys())

# =============================================================================
# Clean ICD Columns
# =============================================================================

patient_df[valid_icd_columns] = (
    patient_df[valid_icd_columns]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0)
)

patient_df[valid_icd_columns] = (
    patient_df[valid_icd_columns]
    .clip(0, 1)
)

# =============================================================================
# Profile Totals
# =============================================================================

profile_totals = (
    patient_df["profile"]
    .value_counts()
    .reindex(PROFILES, fill_value=0)
    .to_dict()
)

# =============================================================================
# Chi-Square Analysis
# =============================================================================

results = []

for icd_code in valid_icd_columns:

    counts = (
        patient_df
        .groupby("profile")[icd_code]
        .sum()
        .reindex(PROFILES, fill_value=0)
        .astype(int)
        .to_dict()
    )

    total_count = sum(counts.values())

    if total_count == 0:
        continue

    contingency_table = build_contingency_table(
        counts,
        profile_totals,
    )

    if np.any(contingency_table.sum(axis=1) == 0):
        continue

    try:
        chi2, pvalue, _, _ = chi2_contingency(
            contingency_table
        )
    except ValueError:
        continue

    prevalences = {
        profile: (
            counts[profile] / profile_totals[profile]
            if profile_totals[profile] > 0
            else 0
        )
        for profile in PROFILES
    }

    results.append(
        {
            "ICD10 code": icd_code,
            "Health condition": valid_icd_lookup[icd_code],
            "ACUTE-CARD (count)": counts["ACUTE-CARD"],
            "CARDIOMIX (count)": counts["CARDIOMIX"],
            "SMO-CARD (count)": counts["SMO-CARD"],
            "ACUTE-CARD prevalence": round(
                prevalences["ACUTE-CARD"], 2
            ),
            "CARDIOMIX prevalence": round(
                prevalences["CARDIOMIX"], 2
            ),
            "SMO-CARD prevalence": round(
                prevalences["SMO-CARD"], 2
            ),
            "Total count": total_count,
            "p-value": pvalue,
        }
    )

# =============================================================================
# Results Table
# =============================================================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise ValueError(
        "No valid ICD associations were generated."
    )

# =============================================================================
# FDR Correction
# =============================================================================

_, fdr_values, _, _ = multipletests(
    results_df["p-value"],
    alpha=0.05,
    method="fdr_bh",
)

results_df["FDR adj p-value"] = fdr_values

# =============================================================================
# Format p-values
# =============================================================================

results_df["p-value"] = (
    results_df["p-value"]
    .apply(format_pvalue)
)

results_df["FDR adj p-value"] = (
    results_df["FDR adj p-value"]
    .apply(format_pvalue)
)

# =============================================================================
# Sort & Reorder Columns
# =============================================================================

results_df = (
    results_df
    .sort_values(
        "Total count",
        ascending=False,
    )
)

results_df = results_df[
    [
        "ICD10 code",
        "Health condition",
        "ACUTE-CARD (count)",
        "CARDIOMIX (count)",
        "SMO-CARD (count)",
        "ACUTE-CARD prevalence",
        "CARDIOMIX prevalence",
        "SMO-CARD prevalence",
        "Total count",
        "p-value",
        "FDR adj p-value",
    ]
]

# =============================================================================
# Output
# =============================================================================

print("\n=== ICD Associations by Profile ===\n")
print(results_df.head())

results_df.to_csv(
    DATA_DIR + OUTPUT_FILE,
    index=False,
)

print(
    f"\n✅ Results saved to:\n"
    f"{DATA_DIR + OUTPUT_FILE}"
)