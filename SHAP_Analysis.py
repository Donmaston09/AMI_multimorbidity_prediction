# =============================================================================
# SHAP ANALYSIS PIPELINE
# =============================================================================
# Models:
#   - Random Forest
#   - XGBoost
#
# Outputs:
#   - SHAP summary plots (top 15 features)
#   - SHAP feature importance tables
# =============================================================================

import warnings

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

PATH = "/Users/Hp/Desktop/tony_AMI_data/"

CLASS_NAMES = [
    "ACUTE-CARD",
    "CARDIOMIX",
    "SMO-CARD",
]

TOP_FEATURES = 15

# =============================================================================
# PREPARE DATA
# =============================================================================

shap.initjs()

X_train_df = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns,
)

X_test_df = pd.DataFrame(
    X_test_scaled,
    columns=X_train.columns,
)

# =============================================================================
# FUNCTIONS
# =============================================================================

def calculate_shap_values(
    model,
    X_train_df,
    X_test_df,
):
    """
    Calculate SHAP values for a fitted model.
    """

    explainer = shap.Explainer(
        model,
        X_train_df,
    )

    return explainer(
        X_test_df,
        check_additivity=False,
    )


def save_shap_summary_plots(
    shap_values,
    X_df,
    class_names,
    output_prefix,
    top_n=15,
):
    """
    Save SHAP summary plots for each class.
    """

    for i, class_name in enumerate(class_names):

        shap_values_class = (
            shap_values[..., i]
            .values
        )

        mean_abs_shap = np.abs(
            shap_values_class
        ).mean(axis=0)

        top_idx = np.argsort(
            mean_abs_shap
        )[-top_n:][::-1]

        top_features = X_df.columns[top_idx]

        shap_subset = shap_values_class[:, top_idx]

        X_subset = X_df[top_features]

        shap.summary_plot(
            shap_subset,
            X_subset,
            plot_type="dot",
            show=False,
        )

        plt.gca().tick_params(
            labelsize=16
        )

        plt.tight_layout()

        plt.savefig(
            PATH +
            f"{class_name}_{output_prefix}_SHAP_summary.svg",
            bbox_inches="tight",
        )

        plt.savefig(
            PATH +
            f"{class_name}_{output_prefix}_SHAP_summary.pdf",
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"✓ Saved SHAP plot: "
            f"{class_name}"
        )


def save_feature_importance(
    shap_values,
    feature_names,
    class_names,
    output_prefix,
):
    """
    Save SHAP feature importance tables.
    """

    for i, class_name in enumerate(class_names):

        shap_values_class = (
            shap_values[..., i]
            .values
        )

        importance_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean Absolute SHAP":
                    np.abs(shap_values_class)
                    .mean(axis=0),
            }
        )

        importance_df = (
            importance_df
            .sort_values(
                "Mean Absolute SHAP",
                ascending=False,
            )
        )

        importance_df.to_csv(
            PATH +
            f"{output_prefix}_{class_name}_feature_importance.csv",
            index=False,
        )

        print(
            f"✓ Saved feature importance: "
            f"{class_name}"
        )


def run_shap_pipeline(
    model,
    model_name,
    X_train_df,
    X_test_df,
    class_names,
):
    """
    Complete SHAP workflow.
    """

    print("\n" + "=" * 60)
    print(f"Running SHAP Analysis: {model_name}")
    print("=" * 60)

    shap_values = calculate_shap_values(
        model,
        X_train_df,
        X_test_df,
    )

    save_shap_summary_plots(
        shap_values=shap_values,
        X_df=X_test_df,
        class_names=class_names,
        output_prefix=model_name,
        top_n=TOP_FEATURES,
    )

    save_feature_importance(
        shap_values=shap_values,
        feature_names=X_train_df.columns,
        class_names=class_names,
        output_prefix=model_name,
    )

    print(
        f"\n✓ {model_name} SHAP analysis complete."
    )

    return shap_values


# =============================================================================
# RANDOM FOREST
# =============================================================================

shap_values_rf = run_shap_pipeline(
    model=best_models["Random Forest"],
    model_name="RF_pre_AMI",
    X_train_df=X_train_df,
    X_test_df=X_test_df,
    class_names=CLASS_NAMES,
)

# =============================================================================
# XGBOOST
# =============================================================================

shap_values_xgb = run_shap_pipeline(
    model=best_models["XGBoost"],
    model_name="XGB_pre_AMI",
    X_train_df=X_train_df,
    X_test_df=X_test_df,
    class_names=CLASS_NAMES,
)

print("\nAll SHAP analyses completed successfully.")