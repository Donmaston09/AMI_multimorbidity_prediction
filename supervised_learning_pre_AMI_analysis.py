import os
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# =====================================================
# 1. Load pre‑AMI reduced feature dataset
# =====================================================
path = "c:/Users/Hp/Desktop/tony_AMI_data/"
if not os.path.exists(path):
    path = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else './'

infile = os.path.join(path, "AMI_early_preAMI_0to1yr_REDUCED_features.csv")

df = pd.read_csv(infile)

#### Account for Missing Information 
for col in df.columns:
    # fill continuous variables with median and mode for count variable 

    if df[col].dtype == 'O':  # Check if the variable is categorical
        # Fill missing values with mode for categorical variables
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        # Fill missing values with median for continuous variables
        df[col].fillna(df[col].median(), inplace=True)

# -----------------------------------------------------
# Correct mapping of profiles to numeric labels
# (0 = ACUTE‑CARD, 1 = CARDIOMIX, 2 = SMO‑CARD)
# -----------------------------------------------------
profile_map = {
    "ACUTE-CARD": 0,
    "CARDIOMIX": 1,
    "SMO-CARD": 2,
}

df["profile"] = df["profile"].map(profile_map)

# Drop any rows with missing labels
df = df.dropna(subset=["profile"]).copy()
df["profile"] = df["profile"].astype(int)

# Set eid as index so it is not used as a feature
if "eid" in df.columns:
    df = df.set_index("eid")

# Target and features
y = df["profile"]
X = df.drop(columns=["profile"])

print(f"Shape of X: {X.shape}")
print(f"Shape of y: {y.shape}")
print(f"Number of features: {X.shape[1]}")

# =====================================================
# 2. Train–test split (80/20, stratified)
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nData split:")
print(f"X_train: {X_train.shape}")
print(f"X_test:  {X_test.shape}")

# =====================================================
# 3. Robust scaling
# =====================================================
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Wrap back into DataFrames (useful for SHAP later)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

# =====================================================
# 4. Class weights (balanced + slight up‑weighting for CARDIOMIX)
# =====================================================
classes = np.unique(y_train)
base_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, base_weights))

# Optional: slightly emphasise CARDIOMIX (class 1)
class_weight_dict[1] *= 1.3

print("\nClass weights:", class_weight_dict)

# For CatBoost we need a list in label order
catboost_class_weights = [class_weight_dict[c] for c in sorted(classes)]

# =====================================================
# 5. Define models and hyper‑parameter grids
# =====================================================
models = {
    "Logistic Regression": {
        "model": LogisticRegression(
            multi_class="multinomial",
            solver="lbfgs",
            max_iter=600,
            random_state=42,
            class_weight=class_weight_dict,
        ),
        "params": {"C": [0.1, 1.0, 10.0]},
    },
    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42,
            class_weight=class_weight_dict,
        ),
        "params": {
            "n_estimators": [200],
            "max_depth": [5, 10, None],
        },
    },
    "XGBoost": {
        "model": xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            random_state=11,
            eval_metric="mlogloss",
        ),
        "params": {
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
            "n_estimators": [200],
            "min_child_weight": [1, 3],
        },
    },
    "CatBoost": {
        "model": CatBoostClassifier(
            loss_function="MultiClass",
            random_seed=42,
            verbose=0,
            class_weights=catboost_class_weights,
        ),
        "params": {
            "iterations": [300, 500],
            "depth": [4, 6],
            "learning_rate": [0.05, 0.1],
        },
    },
}

# =====================================================
# 6. Grid search + evaluation on test set
# =====================================================
def fit_and_evaluate_all(models, X_train, y_train, X_test, y_test):
    best_models = {}
    metrics_rows = []

    for name, info in models.items():
        print(f"\n{'='*70}\nTraining {name}\n{'='*70}")
        grid = GridSearchCV(
            estimator=info["model"],
            param_grid=info["params"],
            cv=3,
            scoring="f1_weighted",
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_models[name] = best_model

        print(f"Best params for {name}: {grid.best_params_}")

        # Predictions and probabilities
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        f1_macro = f1_score(y_test, y_pred, average="macro")
        prec_weighted = precision_score(y_test, y_pred, average="weighted")
        rec_weighted = recall_score(y_test, y_pred, average="weighted")
        auc_ovr = roc_auc_score(y_test, y_proba, multi_class="ovr")

        print(f"Accuracy:      {acc:.3f}")
        print(f"F1 (weighted): {f1_weighted:.3f}")
        print(f"F1 (macro):    {f1_macro:.3f}")
        print(f"AUC (OVR):     {auc_ovr:.3f}")

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "F1_weighted": f1_weighted,
                "F1_macro": f1_macro,
                "Precision_weighted": prec_weighted,
                "Recall_weighted": rec_weighted,
                "AUC_OVR": auc_ovr,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    return best_models, metrics_df


best_models, metrics_df = fit_and_evaluate_all(
    models, X_train_scaled_df, y_train, X_test_scaled_df, y_test
)

print("\nSummary metrics on test set:")
print(metrics_df)

# Save point estimates (good candidate for updated Supplementary Table S2)
metrics_outfile = os.path.join(path, "preAMI_model_performance_point_estimates_updated.csv")
metrics_df.to_csv(metrics_outfile, index=False)
print(f"\nSaved point‑estimate metrics to: {metrics_outfile}")

# =====================================================
# 7. Bootstrap 95% CIs for AUC and F1 (Reviewer 1)
#    Here shown for ALL models; you can report CatBoost in main text
# =====================================================
def bootstrap_metric_ci(model, X_test, y_test, n_boot=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    n = len(y_test)
    auc_vals = []
    f1_vals = []

    X_np = X_test.to_numpy()
    y_np = y_test.to_numpy()

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        X_b = X_np[idx]
        y_b = y_np[idx]

        y_pred_b = model.predict(X_b)
        y_proba_b = model.predict_proba(X_b)

        f1_b = f1_score(y_b, y_pred_b, average="weighted")
        auc_b = roc_auc_score(y_b, y_proba_b, multi_class="ovr")

        f1_vals.append(f1_b)
        auc_vals.append(auc_b)

    f1_ci = (np.percentile(f1_vals, 2.5), np.percentile(f1_vals, 97.5))
    auc_ci = (np.percentile(auc_vals, 2.5), np.percentile(auc_vals, 97.5))

    return f1_ci, auc_ci


ci_rows = []
for name, model in best_models.items():
    print(f"\nBootstrapping CIs for {name}...")
    f1_ci, auc_ci = bootstrap_metric_ci(model, X_test_scaled_df, y_test, n_boot=1000)

    ci_rows.append(
        {
            "Model": name,
            "F1_weighted_CI_lower": f1_ci[0],
            "F1_weighted_CI_upper": f1_ci[1],
            "AUC_OVR_CI_lower": auc_ci[0],
            "AUC_OVR_CI_upper": auc_ci[1],
        }
    )

ci_df = pd.DataFrame(ci_rows)
print("\nBootstrap 95% CIs:")
print(ci_df)

ci_outfile = os.path.join(path, "preAMI_model_performance_bootstrap_CI_updated.csv")
ci_df.to_csv(ci_outfile, index=False)
print(f"\nSaved bootstrap CIs to: {ci_outfile}")

# -----------------------------------------------------
# 8. Pairwise AUROC p-values (Bootstrap)                
# -----------------------------------------------------

def bootstrap_auc_distribution(model, X_test, y_test, n_boot=1000, random_state=42):
    """Generate bootstrap distribution of AUROC for a given model.
    Returns a NumPy array of bootstrapped AUROC values.
    """
    rng = np.random.default_rng(random_state)
    n = len(y_test)
    auc_vals = []
    X_np = X_test.to_numpy()
    y_np = y_test.to_numpy()
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        X_b = X_np[idx]
        y_b = y_np[idx]
        # Ensure both classes present
        if len(np.unique(y_b)) < 2:
            continue
        y_proba_b = model.predict_proba(X_b)
        auc_b = roc_auc_score(y_b, y_proba_b, multi_class="ovr")
        auc_vals.append(auc_b)
    return np.array(auc_vals)

# Compute pairwise p‑values using bootstrap distributions
pairwise_rows = []
model_names = list(best_models.keys())
auc_distributions = {}
for name in model_names:
    print(f"\nGenerating AUROC bootstrap distribution for {name} ...")
    auc_distributions[name] = bootstrap_auc_distribution(best_models[name], X_test_scaled_df, y_test, n_boot=2000)

for i, name_i in enumerate(model_names):
    for j, name_j in enumerate(model_names):
        if i >= j:
            continue
        # Two‑sided p‑value: proportion of differences <= 0
        diff = auc_distributions[name_i] - auc_distributions[name_j]
        p_val = 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))
        pairwise_rows.append({
            "Model_A": name_i,
            "Model_B": name_j,
            "AUROC_diff_mean": np.mean(diff),
            "p_value": p_val,
        })

pairwise_df = pd.DataFrame(pairwise_rows)
print("\nPairwise AUROC bootstrap p‑values:")
print(pairwise_df)
pairwise_outfile = os.path.join(path, "preAMI_model_auroc_pairwise_pvalues.csv")
pairwise_df.to_csv(pairwise_outfile, index=False)
print(f"\nSaved pairwise p‑values to: {pairwise_outfile}")
