import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

PATH = "/Users/Hp/Desktop/AMI_analysis/AMI_analysis/"
INPUT_FILE = "AMI_early_preAMI_0to1yr_FULLcohort.csv"
OUTPUT_FILE = "AMI_cluster_summary.csv"

ICD_START_COL = 19

CONTINUOUS_VARS = [
    "Age",
    "BMI",
    "IMD_score",
    "Waist Circumference",
    "Hip Circumference",
    "SMART_score",
    "SMART_REACH_score_CVD_mortality",
    "SMART_REACH_score_all_cause_mortality",
    "SBP_bl",
    "DBP_bl",
    "pulse_rate_bl",
    "eGFR",
]

BINARY_VARS = [
    "Sex",
    "stroke",
    "cvd_death_event",
    "all_cause_death_event",
    "composite_cvd_event",
    "Diabetes",
    "CAD",
    "Cerebrovascular_disease",
    "Abnormal_aortic_aneurysm",
    "PAD",
]


# =============================================================================
# Utility functions
# =============================================================================

def print_icd_summary(df, column="n_icd_present"):
    """Print median and range of ICD counts."""

    median_val = df[column].median()
    min_val = df[column].min()
    max_val = df[column].max()

    print(
        f"Participants had a median of {median_val:.0f} "
        f"ICD-10 diagnoses (range {min_val:.0f}–{max_val:.0f})."
    )


def fill_missing_values(df):
    """Impute missing values."""

    df = df.copy()

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    return df


def add_icd_count(df, start_col=ICD_START_COL):
    """Count non-missing ICD diagnoses."""

    icd_cols = df.columns[start_col:]

    df = df.copy()
    df["n_icd_present"] = df[icd_cols].notna().sum(axis=1)

    return df


def median_iqr(series):
    """Format continuous variables as median (Q1, Q3)."""

    return (
        f"{series.median():.1f} "
        f"({series.quantile(0.25):.1f}, "
        f"{series.quantile(0.75):.1f})"
    )


def count_percent(series):
    """Format binary variables as n (%)."""

    n = series.sum()
    pct = 100 * n / len(series)

    return f"{int(n)} ({pct:.1f})"


def summarise_group(df):
    """Generate summary statistics for one group."""

    summary = {
        "Participants (n)": f"n = {len(df)}"
    }

    for var in BINARY_VARS:
        summary[var] = count_percent(df[var])

    for var in CONTINUOUS_VARS:
        summary[var] = median_iqr(df[var])

    return summary


# =============================================================================
# Load data
# =============================================================================

df = pd.read_csv(
    PATH + INPUT_FILE,
    encoding="latin1"
)

print_icd_summary(df)

# =============================================================================
# Missing value imputation
# =============================================================================

df_imputed = fill_missing_values(df)

# =============================================================================
# ICD burden summary
# =============================================================================

df_imputed = add_icd_count(df_imputed)

print_icd_summary(df_imputed)

# =============================================================================
# Profile summaries
# =============================================================================

summary_tables = {}

for profile in sorted(df["profile"].dropna().unique()):
    group_df = df[df["profile"] == profile]
    summary_tables[profile] = summarise_group(group_df)

# Full cohort summary
summary_tables["AMI cohort"] = summarise_group(df)

summary = pd.DataFrame(summary_tables)

# Desired row order
row_order = (
    ["Participants (n)"]
    + BINARY_VARS
    + CONTINUOUS_VARS
)

summary = summary.loc[row_order]

summary.to_csv(PATH + OUTPUT_FILE)

print(summary.head())