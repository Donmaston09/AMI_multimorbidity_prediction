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

# This should be your 0–1 year pre‑AMI cohort
infile = os.path.join(path, 'AMI_early_preAMI_0to1yr_FULLcohort.csv')
df = pd.read_csv(infile)

# ----------------------------------------------------
# 1. Convert ICD columns to binary indicators
# ----------------------------------------------------
# Non‑ICD columns you do NOT want to binarise
exclude_columns = ['eid', 'Age', 'AMI_age', 'profile']

df_binary = df.copy()
for col in df.columns:
    if col not in exclude_columns:
        # presence = not null and not empty string
        df_binary[col] = df[col].notna() & df[col].astype(str).str.strip().ne('')
        df_binary[col] = df_binary[col].astype(int)

# Use the binary version for aggregation
df = df_binary

# --- Helper functions and ICD Grouping Map (as provided) ---
all_icd_codes = [
    'A02', 'A04', 'A08', 'A09', 'A40', 'A41', 'A46', 'A48', 'A49', 'A69', 'A86', 'B00', 'B01', 'B02', 'B07', 'B16', 'B17', 'B18', 'B25', 'B34', 'B35', 'B36', 'B37', 'B44', 'B49', 'B58', 'B59', 'B90', 'B91', 'B94', 'B95', 'B96', 'B97', 'B99', 'C00', 'C01', 'C02', 'C04', 'C05', 'C06', 'C07', 'C09', 'C14', 'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21', 'C22', 'C23', 'C24', 'C25', 'C26', 'C32', 'C34', 'C37', 'C38', 'C41', 'C43', 'C44', 'C45', 'C48', 'C49', 'C50', 'C51', 'C53', 'C54', 'C55', 'C56', 'C57', 'C60', 'C61', 'C62', 'C64', 'C65', 'C66', 'C67', 'C69', 'C71', 'C73', 'C76', 'C77', 'C78', 'C79', 'C80', 'C81', 'C82', 'C83', 'C84', 'C85', 'C88', 'C90', 'C91', 'C92', 'C93', 'C94', 'C95', 'D02', 'D03', 'D04', 'D05', 'D06', 'D07', 'D09', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'D16', 'D17', 'D18', 'D21', 'D22', 'D23', 'D24', 'D25', 'D26', 'D27', 'D28', 'D29', 'D30', 'D31', 'D32', 'D33', 'D34', 'D35', 'D36', 'D37', 'D38', 'D40', 'D41', 'D43', 'D44', 'D45', 'D46', 'D47', 'D48', 'D50', 'D51', 'D52', 'D53', 'D56', 'D57', 'D58', 'D59', 'D61', 'D62', 'D63', 'D64', 'D65', 'D68', 'D69', 'D70', 'D72', 'D73', 'D75', 'D80', 'D84', 'D86', 'D89', 'E02', 'E03', 'E04', 'E05', 'E06', 'E07', 'E10', 'E11', 'E13', 'E16', 'E20', 'E21', 'E22', 'E23', 'E24', 'E26', 'E27', 'E28', 'E29', 'E34', 'E46', 'E53', 'E55', 'E61', 'E65', 'E66', 'E73', 'E74', 'E75', 'E78', 'E79', 'E80', 'E83', 'E85', 'E86', 'E87', 'E88', 'E89', 'F01', 'F02', 'F03', 'F05', 'F06', 'F10', 'F11', 'F12', 'F13', 'F14', 'F17', 'F19', 'F20', 'F22', 'F23', 'F25', 'F29', 'F30', 'F31', 'F32', 'F33', 'F34', 'F39', 'F40', 'F41', 'F42', 'F43', 'F44', 'F45', 'F48', 'F50', 'F52', 'F60', 'F69', 'F79', 'F80', 'F81', 'F84', 'F90', 'F99', 'G00', 'G03', 'G04', 'G05', 'G06', 'G09', 'G11', 'G12', 'G14', 'G20', 'G21', 'G23', 'G24', 'G25', 'G30', 'G31', 'G35', 'G37', 'G40', 'G43', 'G44', 'G45', 'G46', 'G47', 'G50', 'G51', 'G52', 'G53', 'G54', 'G55', 'G56', 'G57', 'G58', 'G59', 'G60', 'G61', 'G62', 'G63', 'G70', 'G71', 'G72', 'G73', 'G80', 'G81', 'G82', 'G83', 'G90', 'G91', 'G93', 'G94', 'G95', 'G96', 'G97', 'G98', 'G99', 'H00', 'H01', 'H02', 'H04', 'H05', 'H10', 'H11', 'H16', 'H17', 'H18', 'H20', 'H21', 'H22', 'H25', 'H26', 'H27', 'H28', 'H30', 'H31', 'H33', 'H34', 'H35', 'H36', 'H40', 'H43', 'H44', 'H46', 'H47', 'H49', 'H50', 'H51', 'H52', 'H53', 'H54', 'H55', 'H57', 'H59', 'H60', 'H61', 'H65', 'H66', 'H69', 'H70', 'H71', 'H72', 'H73', 'H74', 'H80', 'H81', 'H83', 'H90', 'H91', 'H92', 'H93', 'H95', 'I05', 'I06', 'I07', 'I08', 'I09', 'I10', 'I11', 'I12', 'I13', 'I15', 'I20', 'I22', 'I23', 'I24', 'I25', 'I26', 'I27', 'I28', 'I30', 'I31', 'I33', 'I34', 'I35', 'I36', 'I37', 'I38', 'I40', 'I42', 'I43', 'I44', 'I45', 'I46', 'I47', 'I48', 'I49', 'I50', 'I51', 'I60', 'I61', 'I62', 'I63', 'I65', 'I66', 'I67', 'I68', 'I69', 'I70', 'I71', 'I72', 'I73', 'I74', 'I77', 'I78', 'I79', 'I80', 'I81', 'I82', 'I83', 'I85', 'I86', 'I87', 'I88', 'I89', 'I95', 'I97', 'I99', 'J00', 'J01', 'J02', 'J03', 'J04', 'J05', 'J06', 'J10', 'J11', 'J12', 'J13', 'J14', 'J15', 'J17', 'J18', 'J20', 'J22', 'J30', 'J31', 'J32', 'J33', 'J34', 'J35', 'J36', 'J38', 'J39', 'J40', 'J41', 'J42', 'J43', 'J44', 'J45', 'J47', 'J61', 'J67', 'J68', 'J69', 'J70', 'J80', 'J81', 'J82', 'J84', 'J85', 'J86', 'J90', 'J91', 'J92', 'J93', 'J94', 'J95', 'J96', 'J98', 'J99', 'K00', 'K01', 'K02', 'K04', 'K05', 'K06', 'K08', 'K09', 'K11', 'K12', 'K13', 'K14', 'K20', 'K21', 'K22', 'K23', 'K25', 'K26', 'K27', 'K28', 'K29', 'K30', 'K31', 'K35', 'K36', 'K37', 'K38', 'K40', 'K41', 'K42', 'K43', 'K44', 'K45', 'K46', 'K50', 'K51', 'K52', 'K55', 'K56', 'K57', 'K58', 'K59', 'K60', 'K61', 'K62', 'K63', 'K64', 'K65', 'K66', 'K70', 'K71', 'K72', 'K73', 'K74', 'K75', 'K76', 'K80', 'K81', 'K82', 'K83', 'K85', 'K86', 'K90', 'K91', 'K92', 'L02', 'L03', 'L04', 'L05', 'L08', 'L12', 'L13', 'L20', 'L21', 'L23', 'L24', 'L25', 'L27', 'L28', 'L29', 'L30', 'L40', 'L43', 'L50', 'L51', 'L53', 'L56', 'L57', 'L60', 'L65', 'L71', 'L72', 'L73', 'L80', 'L81', 'L82', 'L83', 'L84', 'L85', 'L89', 'L90', 'L91', 'L92', 'L93', 'L94', 'L95', 'L97', 'L98', 'M00', 'M02', 'M05', 'M06', 'M07', 'M10', 'M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20', 'M21', 'M22', 'M23', 'M24', 'M25', 'M30', 'M31', 'M32', 'M33', 'M34', 'M35', 'M40', 'M41', 'M43', 'M45', 'M46', 'M47', 'M48', 'M49', 'M50', 'M51', 'M53', 'M54', 'M60', 'M62', 'M65', 'M66', 'M67', 'M70', 'M71', 'M72', 'M75', 'M76', 'M77', 'M79', 'M80', 'M81', 'M84', 'M85', 'M86', 'M87', 'M88', 'M89', 'M90', 'M91', 'M93', 'M94', 'M95', 'M96', 'M99', 'N00', 'N02', 'N03', 'N04', 'N05', 'N08', 'N10', 'N11', 'N12', 'N13', 'N14', 'N15', 'N16', 'N17', 'N18', 'N19', 'N20', 'N21', 'N23', 'N25', 'N26', 'N27', 'N28', 'N29', 'N30', 'N31', 'N32', 'N34', 'N35', 'N36', 'N39', 'N40', 'N41', 'N42', 'N43', 'N45', 'N47', 'N48', 'N49', 'N50', 'N60', 'N61', 'N62', 'N63', 'N64', 'N70', 'N71', 'N72', 'N73', 'N75', 'N76', 'N77', 'N80', 'N81', 'N82', 'N83', 'N84', 'N85', 'N86', 'N87', 'N88', 'N89', 'N90', 'N92', 'N93', 'N94', 'N95', 'N99', 'O03', 'O32', 'O34', 'O36', 'O63', 'O68', 'O70', 'O72', 'O80', 'Q05', 'Q07', 'Q21', 'Q23', 'Q24', 'Q25', 'Q27', 'Q28', 'Q38', 'Q39', 'Q40', 'Q43', 'Q44', 'Q54', 'Q60', 'Q61', 'Q62', 'Q63', 'Q65', 'Q66', 'Q67', 'Q74', 'Q76', 'Q78', 'Q79', 'Q82', 'Q85', 'Q87', 'Q89', 'R00', 'R01', 'R03', 'R04', 'R05', 'R06', 'R07', 'R10', 'R11', 'R12', 'R13', 'R14', 'R15', 'R16', 'R17', 'R18', 'R20', 'R21', 'R22', 'R23', 'R25', 'R26', 'R27', 'R30', 'R31', 'R32', 'R33', 'R34', 'R35', 'R36', 'R40', 'R42', 'R43', 'R47', 'R49', 'R50', 'R51', 'R52', 'R53', 'R54', 'R55', 'R56', 'R57', 'R58', 'R59', 'R60', 'R61', 'R62', 'R64', 'R69', 'R70', 'R71', 'R73', 'R74', 'R76', 'R77', 'R78', 'R79', 'R80', 'R82', 'R84', 'R85', 'R86', 'R87', 'R89', 'R90', 'R91', 'R92', 'R93', 'R94', 'S00', 'S01', 'S02', 'S03', 'S05', 'S06', 'S09', 'S10', 'S11', 'S12', 'S13', 'S14', 'S19', 'S20', 'S21', 'S22', 'S27', 'S29', 'S30', 'S31', 'S32', 'S35', 'S36', 'S37', 'S39', 'S40', 'S41', 'S42', 'S43', 'S46', 'S49', 'S50', 'S51', 'S52', 'S56', 'S60', 'S61', 'S62', 'S63', 'S64', 'S65', 'S66', 'S67', 'S68', 'S69', 'S70', 'S71', 'S72', 'S73', 'S76', 'S79', 'S80', 'S81', 'S82', 'S83', 'S86', 'S89', 'S90', 'S91', 'S92', 'S93', 'S96', 'S99', 'T14', 'T17', 'T18', 'T20', 'T22', 'T23', 'T24', 'T31', 'T36', 'T38', 'T39', 'T40', 'T42', 'T43', 'T44', 'T45', 'T46', 'T47', 'T48', 'T50', 'T51', 'T59', 'T63', 'T68', 'T78', 'T79', 'T80', 'T81', 'T82', 'T83', 'T84', 'T85', 'T86', 'T87', 'T88', 'V03', 'V13', 'V18', 'V23', 'V28', 'V43', 'V47', 'V48', 'V78', 'V80', 'V89', 'W00', 'W01', 'W03', 'W05', 'W06', 'W07', 'W08', 'W10', 'W11', 'W12', 'W13', 'W17', 'W18', 'W19', 'W20', 'W21', 'W22', 'W23', 'W25', 'W26', 'W27', 'W29', 'W31', 'W45', 'W49', 'W50', 'W54', 'W55', 'W57', 'X10', 'X31', 'X50', 'X58', 'X78', 'X99', 'Y00', 'Y04', 'Y09', 'Y65', 'Y71', 'Y79', 'Y83', 'Y84', 'Y95', 'Z22', 'Z40', 'Z41', 'Z42', 'Z43', 'Z44', 'Z45', 'Z46', 'Z47', 'Z49', 'Z52', 'Z56', 'Z57', 'Z59', 'Z60', 'Z63', 'Z72', 'Z73', 'Z74', 'Z75', 'Z80', 'Z81', 'Z82', 'Z83', 'Z84', 'Z85', 'Z89', 'Z90', 'Z93', 'Z94', 'Z95', 'Z96', 'Z97', 'Z99'
]
def get_codes_by_prefix(codes, prefix):
    return [code for code in codes if code.startswith(prefix)]
icd_groups_final = {
    "Ischemic Heart Disease (I20, I22-I25)": ['I20', 'I22', 'I23', 'I24', 'I25'],
    "Heart Failure (I50)": ['I50'],
    "Hypertension & HHD (I10-I15)": get_codes_by_prefix(all_icd_codes, 'I1'),
    "Arrhythmias & Conduction (I44-I49)": ['I44', 'I45', 'I46', 'I47', 'I48', 'I49'],
    "Cerebrovascular Disease (I60-I69)": get_codes_by_prefix(all_icd_codes, 'I6'),
    "Valvular & Myocardial Disease": get_codes_by_prefix(all_icd_codes, 'I0') + get_codes_by_prefix(all_icd_codes, 'I3') + ['I40', 'I42', 'I43', 'I51'],
    "Atherosclerosis & Vascular (I70-I99)": get_codes_by_prefix(all_icd_codes, 'I2') + get_codes_by_prefix(all_icd_codes, 'I7') + get_codes_by_prefix(all_icd_codes, 'I8') + get_codes_by_prefix(all_icd_codes, 'I9'),
    "Malignant Neoplasms (C00-C95)": get_codes_by_prefix(all_icd_codes, 'C'),
    "Benign & Unspecified Neoplasms (D00-D48)": get_codes_by_prefix(all_icd_codes, 'D'),
    "Diabetes Mellitus (E10, E11, E13)": ['E10', 'E11', 'E13'],
    "Dyslipidemia & Obesity (E65, E66, E78)": ['E65', 'E66', 'E78'],
    "Thyroid & Fluid/Metabolic Dis.": get_codes_by_prefix(all_icd_codes, 'E0') + get_codes_by_prefix(all_icd_codes, 'E2') + get_codes_by_prefix(all_icd_codes, 'E3') + get_codes_by_prefix(all_icd_codes, 'E4') + get_codes_by_prefix(all_icd_codes, 'E5') + get_codes_by_prefix(all_icd_codes, 'E7') + get_codes_by_prefix(all_icd_codes, 'E8'),
    "Acute/Chronic Kidney Failure (N17-N19)": ['N17', 'N18', 'N19'],
    "Other Renal & Genitourinary Dis.": get_codes_by_prefix(all_icd_codes, 'N0') + get_codes_by_prefix(all_icd_codes, 'N1') + get_codes_by_prefix(all_icd_codes, 'N2') + get_codes_by_prefix(all_icd_codes, 'N3') + get_codes_by_prefix(all_icd_codes, 'N4') + get_codes_by_prefix(all_icd_codes, 'N5') + get_codes_by_prefix(all_icd_codes, 'N6') + get_codes_by_prefix(all_icd_codes, 'N7') + get_codes_by_prefix(all_icd_codes, 'N8') + get_codes_by_prefix(all_icd_codes, 'N9'),
    "Pneumonia/Severe Lower Resp. (J10-J18)": get_codes_by_prefix(all_icd_codes, 'J1'),
    "COPD, Asthma & Chronic Lung Dis.": get_codes_by_prefix(all_icd_codes, 'J4') + get_codes_by_prefix(all_icd_codes, 'J6') + get_codes_by_prefix(all_icd_codes, 'J8') + get_codes_by_prefix(all_icd_codes, 'J9'),
    "Upper & Other Resp. Dis.": get_codes_by_prefix(all_icd_codes, 'J0') + get_codes_by_prefix(all_icd_codes, 'J2') + get_codes_by_prefix(all_icd_codes, 'J3') + get_codes_by_prefix(all_icd_codes, 'J7'),
    "Sepsis & Infectious Diseases (A, B)": get_codes_by_prefix(all_icd_codes, 'A') + get_codes_by_prefix(all_icd_codes, 'B'),
    "Dementia & Neurodegenerative (F0, G20, G30)": get_codes_by_prefix(all_icd_codes, 'F0') + get_codes_by_prefix(all_icd_codes, 'G2') + get_codes_by_prefix(all_icd_codes, 'G3'),
    "Major Psychiatric Disorders (F1-F4)": get_codes_by_prefix(all_icd_codes, 'F1') + get_codes_by_prefix(all_icd_codes, 'F2') + get_codes_by_prefix(all_icd_codes, 'F3') + get_codes_by_prefix(all_icd_codes, 'F4'),
    "Other Neurological & Sensory (G, H)": get_codes_by_prefix(all_icd_codes, 'G') + get_codes_by_prefix(all_icd_codes, 'H'),
    "Arthritis & Connective Tissue (M00-M35, L93)": get_codes_by_prefix(all_icd_codes, 'M0') + get_codes_by_prefix(all_icd_codes, 'M1') + get_codes_by_prefix(all_icd_codes, 'M3') + ['L93'],
    "Degenerative Joint & Bone Dis.": get_codes_by_prefix(all_icd_codes, 'M2') + get_codes_by_prefix(all_icd_codes, 'M4') + get_codes_by_prefix(all_icd_codes, 'M5') + get_codes_by_prefix(all_icd_codes, 'M6') + get_codes_by_prefix(all_icd_codes, 'M7') + get_codes_by_prefix(all_icd_codes, 'M8') + get_codes_by_prefix(all_icd_codes, 'M9'),
    "GI Tract, Peptic Ulcer & Diverticular (K20-K66)": get_codes_by_prefix(all_icd_codes, 'K2') + get_codes_by_prefix(all_icd_codes, 'K3') + get_codes_by_prefix(all_icd_codes, 'K4') + get_codes_by_prefix(all_icd_codes, 'K5') + get_codes_by_prefix(all_icd_codes, 'K6'),
    "Liver, Pancreas & Malabsorption (K70-K92)": get_codes_by_prefix(all_icd_codes, 'K7') + get_codes_by_prefix(all_icd_codes, 'K8') + get_codes_by_prefix(all_icd_codes, 'K9'),
    "Trauma, Poisoning & External Causes (S, T, V, W, X, Y)": get_codes_by_prefix(all_icd_codes, 'S') + get_codes_by_prefix(all_icd_codes, 'T') + get_codes_by_prefix(all_icd_codes, 'V') + get_codes_by_prefix(all_icd_codes, 'W') + get_codes_by_prefix(all_icd_codes, 'X') + get_codes_by_prefix(all_icd_codes, 'Y'),
    "Symptoms, History, and Health Status (R, Z)": get_codes_by_prefix(all_icd_codes, 'R') + get_codes_by_prefix(all_icd_codes, 'Z'),
}

# --- 1. Perform Aggregation (Adds new columns to the existing 'df') ---
relevant_icd_cols = [col for col in all_icd_codes if col in df.columns]
new_category_cols = []
for group_name, codes in icd_groups_final.items():
    valid_codes = [code for code in codes if code in relevant_icd_cols]
    if valid_codes:
        # CORRECTED STEP: Create a COUNT column: Sum the binary presence (0 or 1) of all relevant codes.
        df[group_name] = df[valid_codes].sum(axis=1)
        new_category_cols.append(group_name)

# --- 2. Create the New, Compressed DataFrame ---
# This DataFrame contains only the new count features.
df_reduced = df[new_category_cols]

print(f"✅ Dimension reduction complete: {len(relevant_icd_cols)} ICD codes reduced to {len(new_category_cols)} clinically meaningful features.")
print("---")
print("The new compressed DataFrame is called 'df_reduced' and contains 25 COUNT features.")

# If you want to keep non-ICD columns like age, sex, outcome:
df_final = pd.concat([df_binary[['eid', 'profile']], df_reduced], axis=1)
#outfile = os.path.join(path, 'AMI_early_preAMI_0to1yr_REDUCED_features.csv')
#df_final.to_csv(outfile, index=False)
# df_final from the reduced pre‑AMI dataset, after mapping profile
# df_final: columns ['eid', 'profile', <27 grouped count features>]

# ICD-group count columns only:
icd_group_cols = [c for c in df_final.columns if c not in ['eid', 'profile']]

# Number of patients with total count == 0 in the 0–1 year window
n_no_preami = (df_final[icd_group_cols].sum(axis=1) == 0).sum()
print(f"Patients with NO pre‑AMI diagnoses in 0–1 year window: {n_no_preami}")

#print(f"Saved EARLY pre‑AMI reduced dataset: {outfile}")