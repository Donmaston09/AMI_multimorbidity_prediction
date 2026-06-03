import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import silhouette_score, davies_bouldin_score
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

import argparse
import argparse
warnings.filterwarnings("ignore")

# Parse command-line arguments
parser = argparse.ArgumentParser(description="DTW clustering workflow")
parser.add_argument("--baseline-days", type=int, default=7,
    help="Limit baseline pre-AMI data to this many days before AMI")
args = parser.parse_args()
BASELINE_DAYS = args.baseline_days

# Define base path for data files (can be overridden by environment variable)
path = os.getenv("AMI_DATA_PATH", "")


# =============================================================================
# Configuration
# =============================================================================

N_METADATA_COLS = 9
AMI_CODE = "I21"
N_CLUSTERS = 3
K_RANGE = range(2, 9)
RANDOM_STATE = 42


# =============================================================================
# Data preprocessing
# =============================================================================

def adjust_relative_to_ami(df, ami_col=AMI_CODE, metadata_cols=N_METADATA_COLS, baseline_days=None):
    """Adjust diagnosis ages relative to AMI age and optionally limit baseline data."""

    diag_cols = df.columns[metadata_cols:]

    adjusted_diag = df.apply(
        lambda row: row[diag_cols].apply(
            lambda x: x - row[ami_col] if pd.notna(x) else np.nan
        ),
        axis=1,
    )

    # Apply baseline filter if specified (keep only events within baseline_days before AMI)
    if baseline_days is not None:
        adjusted_diag = adjusted_diag.applymap(
            lambda x: x if pd.isna(x) or x >= -baseline_days else np.nan
        )

    return pd.concat([df.iloc[:, :metadata_cols], adjusted_diag], axis=1)
    """Adjust diagnosis ages relative to AMI age."""
    
    diag_cols = df.columns[metadata_cols:]

    adjusted_diag = df.apply(
        lambda row: row[diag_cols].apply(
            lambda x: x - row[ami_col] if pd.notna(x) else np.nan
        ),
        axis=1,
    )

    return pd.concat([df.iloc[:, :metadata_cols], adjusted_diag], axis=1)


def round_sequence(sequence):
    """Round event ages in sequence."""
    return [(code, round(age, 1)) for code, age in sequence]


def prepare_timeseries(sequence_series):
    """Convert sequences into scaled padded time series."""

    sequences = [[time for _, time in seq] for seq in sequence_series]

    max_len = max(map(len, sequences))

    padded = pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",
        dtype="float64"
    )

    return TimeSeriesScalerMeanVariance().fit_transform(padded)


# =============================================================================
# Clustering evaluation
# =============================================================================

def evaluate_clusters(X, k_range):
    """Calculate SSE, Silhouette, and DBI scores."""

    sse = []
    silhouette_scores = []
    db_scores = []

    X_flat = X[:, :, 0]

    for k in k_range:
        model = TimeSeriesKMeans(
            n_clusters=k,
            metric="dtw",
            random_state=RANDOM_STATE,
        )

        labels = model.fit_predict(X)

        sse.append(model.inertia_)
        silhouette_scores.append(
            silhouette_score(X_flat, labels)
        )
        db_scores.append(
            davies_bouldin_score(X_flat, labels)
        )

    return sse, silhouette_scores, db_scores


def plot_cluster_metrics(k_range, sse, sil_scores, db_scores, save_path):
    """Plot clustering evaluation metrics."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 8))

    metrics = [
        (sse, "Elbow Method (SSE)", "SSE", None),
        (sil_scores, "Silhouette Score", "Score", "green"),
        (db_scores, "Davies-Bouldin Index", "DBI", "red"),
    ]

    for ax, (values, title, ylabel, color) in zip(axes, metrics):
        ax.plot(k_range, values, marker="o", color=color)
        ax.set_title(title, fontsize=20)
        ax.set_xlabel("Number of Clusters", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.tick_params(labelsize=14)

    plt.tight_layout()
    plt.savefig(f"{save_path}.svg", bbox_inches="tight")
    plt.savefig(f"{save_path}.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Final clustering
# =============================================================================

def run_final_clustering(X, n_clusters):
    """Fit final DTW clustering model."""

    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric="dtw",
        random_state=RANDOM_STATE,
    )

    return model.fit_predict(X) + 1  # 1-index clusters


def plot_cluster_sizes(df, cluster_col, save_path):
    """Plot cluster size distribution."""

    cluster_sizes = df[cluster_col].value_counts().sort_index()

    plt.figure(figsize=(8, 6))
    plt.bar(
        cluster_sizes.index,
        cluster_sizes.values,
        color=["orange", "deeppink", "darkred"],
    )

    plt.xlabel("Cluster", fontsize=20)
    plt.ylabel("Number of Patients", fontsize=20)
    plt.xticks(cluster_sizes.index, fontsize=20)
    plt.yticks(fontsize=20)

    plt.savefig(f"{save_path}.svg", bbox_inches="tight")
    plt.savefig(f"{save_path}.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Main workflow
# =============================================================================



df_adjusted = adjust_relative_to_ami(df, baseline_days=BASELINE_DAYS)
df_adjusted["sequence"] = df_adjusted["sequence"].apply(round_sequence)

X_scaled = prepare_timeseries(df_adjusted["sequence"])

# Determine optimal k
sse, sil_scores, db_scores = evaluate_clusters(
    X_scaled,
    K_RANGE
)

plot_cluster_metrics(
    K_RANGE,
    sse,
    sil_scores,
    db_scores,
    path + "DTW_optimal_Clustering_AMI",
)

# Final clustering
df_clusters = df_adjusted.copy()

df_clusters["cluster"] = run_final_clustering(
    X_scaled,
    N_CLUSTERS
)

print(df_clusters[["eid", "cluster"]].head())

print("\nCluster Sizes:")
print(df_clusters["cluster"].value_counts().sort_index())

plot_cluster_sizes(
    df_clusters,
    "cluster",
    path + "DTW_clustering_AMI_size",
)