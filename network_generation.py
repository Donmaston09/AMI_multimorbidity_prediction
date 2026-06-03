import warnings
from itertools import chain

import numpy as np
import pandas as pd

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

warnings.filterwarnings("ignore")


# =============================================================================
# Configuration
# =============================================================================

OUTPUT_DIR = "/Users/Hp/Desktop/tony_AMI_data/"

CORRELATION_QUANTILE = 0.95
N_TOPICS = 2
N_TOP_TERMS = 50
MIN_DOCUMENTS = 5

COLUMNS_TO_SKIP = [
    "eid",
    "Age",
    "I21",
    "profile",
    "n_icd_present",
]


# =============================================================================
# Feature preparation
# =============================================================================

def get_icd_columns(df):
    """Return ICD columns used for topic modelling."""

    return [
        col
        for col in df.columns
        if col not in COLUMNS_TO_SKIP
    ]


def create_binary_matrix(df, icd_cols):
    """Convert ICD dates to binary presence/absence."""

    binary_df = df[icd_cols].notna().astype(int)
    binary_df["profile"] = df["profile"]

    return binary_df


# =============================================================================
# LDA topic modelling
# =============================================================================

def build_documents(cluster_df, icd_cols):
    """Convert binary ICD matrix into LDA documents."""

    documents = []

    for _, row in cluster_df[icd_cols].iterrows():
        codes = [
            icd
            for icd, value in row.items()
            if value == 1
        ]

        if codes:
            documents.append(" ".join(codes))

    return documents


def run_lda(documents,
            n_topics=N_TOPICS,
            n_top_terms=N_TOP_TERMS):
    """Fit LDA model and extract topics."""

    vectorizer = CountVectorizer()

    X_counts = vectorizer.fit_transform(documents)

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
    )

    lda.fit(X_counts)

    terms = vectorizer.get_feature_names_out()

    topics = []

    for topic in lda.components_:
        top_terms = [
            terms[i]
            for i in topic.argsort()[-n_top_terms:]
        ]

        topics.append(top_terms)

    return topics


def lda_per_cluster(df, icd_cols):
    """Run LDA independently within each cluster."""

    lda_results = {}

    binary_df = create_binary_matrix(df, icd_cols)

    for cluster in sorted(binary_df["profile"].unique()):

        cluster_df = binary_df[
            binary_df["profile"] == cluster
        ]

        documents = build_documents(
            cluster_df,
            icd_cols,
        )

        if len(documents) < MIN_DOCUMENTS:
            print(
                f"⚠️ Cluster {cluster} "
                f"too small for LDA."
            )
            continue

        topics = run_lda(documents)

        lda_results[cluster] = topics

        print(f"\nCluster {cluster}")

        for i, topic in enumerate(topics, start=1):
            print(f"Topic {i}: {topic}")

    return lda_results


# =============================================================================
# Correlation network
# =============================================================================

def get_dynamic_threshold(
    corr_matrix,
    quantile=CORRELATION_QUANTILE,
):
    """Calculate quantile-based correlation threshold."""

    non_diag = (
        corr_matrix.where(
            ~np.eye(
                corr_matrix.shape[0],
                dtype=bool,
            )
        )
        .abs()
        .stack()
    )

    return non_diag.quantile(quantile)


def build_edge_table(corr_matrix, threshold):
    """Generate filtered edge list."""

    edges = corr_matrix.stack().reset_index()

    edges.columns = [
        "Source",
        "Target",
        "Weight",
    ]

    edges = edges[
        edges["Source"] != edges["Target"]
    ]

    edges = edges[
        np.abs(edges["Weight"]) >= threshold
    ]

    edges["Pair"] = (
        np.sort(
            edges[["Source", "Target"]],
            axis=1,
        )
        .astype(str)
        .tolist()
    )

    edges = (
        edges
        .drop_duplicates("Pair")
        .drop(columns="Pair")
    )

    return edges


def build_node_table(
    features,
    cluster,
    X_cluster,
    edges,
):
    """Generate node metadata."""

    nodes = pd.DataFrame(
        {"ID": features}
    ).set_index("ID")

    nodes["Cluster"] = cluster

    nodes["Presence_Count"] = (
        X_cluster.sum(axis=0)
    )

    source_degree = (
        edges.groupby("Source").size()
    )

    target_degree = (
        edges.groupby("Target").size()
    )

    degree = source_degree.add(
        target_degree,
        fill_value=0,
    )

    nodes["Degree"] = (
        nodes.index
        .map(degree)
        .fillna(0)
        .astype(int)
    )

    return nodes.reset_index()


# =============================================================================
# Network generation
# =============================================================================

def generate_networks(
    df,
    lda_topics,
    icd_cols,
):
    """Generate node and edge tables."""

    binary_df = create_binary_matrix(
        df,
        icd_cols,
    )

    all_nodes = []
    all_edges = []

    for cluster, topics in lda_topics.items():

        print(
            f"\n--- Processing "
            f"Cluster {cluster} ---"
        )

        selected_features = [
            term.upper().strip()
            for term in chain.from_iterable(topics)
        ]

        X_cluster = (
            binary_df[
                binary_df["profile"] == cluster
            ]
            .drop(columns="profile")
        )

        valid_features = [
            f
            for f in selected_features
            if f in X_cluster.columns
        ]

        if len(valid_features) < 2:
            print(
                "⚠️ Too few valid features."
            )
            continue

        X_final = X_cluster[
            valid_features
        ]

        corr_matrix = X_final.corr()

        threshold = get_dynamic_threshold(
            corr_matrix
        )

        print(
            f"Threshold: "
            f"{threshold:.4f}"
        )

        edges = build_edge_table(
            corr_matrix,
            threshold,
        )

        nodes = build_node_table(
            valid_features,
            cluster,
            X_final,
            edges,
        )

        print(
            f"Nodes: {len(nodes)}"
        )
        print(
            f"Edges: {len(edges)}"
        )

        all_nodes.append(nodes)
        all_edges.append(edges)

    return (
        pd.concat(
            all_nodes,
            ignore_index=True,
        ),
        pd.concat(
            all_edges,
            ignore_index=True,
        ),
    )


# =============================================================================
# Main workflow
# =============================================================================

df_1.columns = df_1.columns.str.strip()

icd_cols = get_icd_columns(df_1)

print("\n--- Running LDA ---")

lda_topics = lda_per_cluster(
    df_1,
    icd_cols,
)

print("\n--- Building Networks ---")

nodes_df, edges_df = generate_networks(
    df_1,
    lda_topics,
    icd_cols,
)

nodes_df.to_csv(
    f"{OUTPUT_DIR}nodes_latest.csv",
    index=False,
)

edges_df.to_csv(
    f"{OUTPUT_DIR}edges_latest.csv",
    index=False,
)

print("\n✅ Network files saved")