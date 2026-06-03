import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')

# ----------------------------------------------------
# Paths and data loading
# ----------------------------------------------------
path = 'c:/Users/Hp/Desktop/tony_AMI_data/'
if not os.path.exists(path):
    path = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else './'

df = pd.read_csv(os.path.join(path, 'AMI_dataset_new_updated.csv'))

# ----------------------------------------------------
# BASE AMI COHORT
# (AMI_dataset_new_updated.csv is assumed already filtered
# to incident AMI with ≥5 years follow-up or death)
# ----------------------------------------------------
df_base = df.copy()

# Identify ICD‑10 diagnosis columns (assumes col0='eid', col1='Age')
icd_columns = df_base.columns[2:]

# Extract AMI age from I21
df_base['AMI_age'] = df_base['I21']

# Keep only rows with a valid AMI age
df_base = df_base.dropna(subset=['AMI_age']).copy()

# Last diagnosis age across all comorbidities (for checks only)
df_base['last_diagnosis_age'] = df_base[icd_columns].max(axis=1)

print(f"AMI cohort size: {df_base.shape[0]}")

# ====================================================
# PART 1: PRE‑AMI SEQUENCES
#   Main window: 365 days to 1 day before AMI
#   Sensitivity: 365 days to 7 days before AMI
# ====================================================

df_pre_main = df_base.copy()
df_pre_sens = df_base.copy()

# 365 days and 7 days in years
one_year = 365.0 / 365.25      # ≈ 1.0
buffer_7d = 7.0 / 365.25       # ≈ 0.019

# -----------------------------
# Helper: build pre‑AMI sequence
# -----------------------------
def build_pre_sequence(row, min_years_before, max_years_before):
    """
    min_years_before, max_years_before are positive numbers
    indicating the allowed range of (AMI_age - dx_age).
      e.g. 0 < years_before <= 1   => 365 days to 1 day before AMI
           0.019 < years_before <= 1 => 365–7 days before AMI
    """
    seq = []
    for col in icd_columns:
        dx_age = row[col]
        if pd.notna(dx_age):
            years_before = row['AMI_age'] - dx_age
            if (years_before > min_years_before) and (years_before <= max_years_before):
                # negative time relative to AMI
                seq.append((col, -years_before))
    return sorted(seq, key=lambda x: x[1])

# -----------------------------
# Main pre‑AMI window: 365–1 days
# (0 < years_before <= 1)
# -----------------------------
df_pre_main['pre_sequence_main'] = df_pre_main.apply(
    lambda r: build_pre_sequence(r, min_years_before=0.0, max_years_before=one_year),
    axis=1
)

empty_main = (df_pre_main['pre_sequence_main'].apply(len) == 0).sum()
print(f"Patients with NO pre‑AMI diagnoses in 365–1 day window: {empty_main}")

pre_main_out = os.path.join(path, 'AMI_preAMI_365to1day_FULLcohort.csv')
df_pre_main.to_csv(pre_main_out, index=False)
print(f"Saved MAIN pre‑AMI dataset: {pre_main_out}")

# -----------------------------
# Sensitivity pre‑AMI window:
# 365–7 days before AMI
# (0.019 < years_before <= 1)
# -----------------------------
df_pre_sens['pre_sequence_excl7d'] = df_pre_sens.apply(
    lambda r: build_pre_sequence(r, min_years_before=buffer_7d, max_years_before=one_year),
    axis=1
)

empty_sens = (df_pre_sens['pre_sequence_excl7d'].apply(len) == 0).sum()
print(f"Patients with NO pre‑AMI diagnoses in 365–7 day window: {empty_sens}")

pre_sens_out = os.path.join(path, 'AMI_preAMI_365to7days_FULLcohort.csv')
df_pre_sens.to_csv(pre_sens_out, index=False)
print(f"Saved SENSITIVITY pre‑AMI dataset: {pre_sens_out}")

# ====================================================
# PART 2: POST‑AMI SEQUENCES (0–5 YEARS)
# ====================================================

df_post = df_base.copy()
print(f"Post‑AMI cohort size (should match pre): {df_post.shape[0]}")

# Convert ages to time since AMI for each diagnosis
df_relative = df_post[icd_columns].subtract(df_post['AMI_age'], axis=0)

# Keep only post‑AMI diagnoses (≥ 0 years after AMI)
df_relative = df_relative.where(df_relative >= 0)

# -----------------------------
# Build post‑AMI sequence (0–5 years)
# -----------------------------
def build_post_sequence(row):
    seq = []
    for col in icd_columns:
        dx_time = row[col]
        if pd.notna(dx_time) and 0 <= dx_time <= 5:
            seq.append((col, dx_time))
    return sorted(seq, key=lambda x: x[1])

df_post['post_sequence'] = df_relative.apply(build_post_sequence, axis=1)

empty_post = (df_post['post_sequence'].apply(len) == 0).sum()
print(f"Patients with NO post‑AMI diagnoses (0–5 yrs): {empty_post}")

post_out = os.path.join(path, 'AMI_postAMI_0to5yrs_FULLcohort.csv')
df_post.to_csv(post_out, index=False)
print(f"Saved POST‑AMI dataset: {post_out}")

# ====================================================
# PART 3: EARLY AND LATE POST‑AMI WINDOWS
#   Early: 0–1 year
#   Late:  >1–5 years
# ====================================================

# Early: 0–1 year
df_early = df_relative.applymap(
    lambda x: x if (pd.notna(x) and 0 <= x <= 1) else np.nan
)
df_early['eid'] = df_post['eid']
df_early['tag'] = 'early'

# Late: 1–5 years (>1 to 5)
df_late = df_relative.applymap(
    lambda x: x if (pd.notna(x) and 1 < x <= 5) else np.nan
)
df_late['eid'] = df_post['eid']
df_late['tag'] = 'late'

early_out = os.path.join(path, 'AMI_early_postAMI_0to1yr_FULLcohort.csv')
late_out = os.path.join(path, 'AMI_late_postAMI_1to5yrs_FULLcohort.csv')

df_early.to_csv(early_out, index=False)
df_late.to_csv(late_out, index=False)

print(f"Saved EARLY post‑AMI dataset: {early_out}")
print(f"Saved LATE post‑AMI dataset:  {late_out}")