# =============================================================================
# Pathway Enrichment Analysis Pipeline
# =============================================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.cm as cm

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

PATH = "/Users/Hp/Desktop/tony_AMI_data/"

FILES = {
    "lda_themes": "LDA_cluster_themes.csv",
    "phecode_map": "Phecode_map12_filtered.csv",
    "phewas_gene_map": "PheWAS_GWAS_filtered.csv",
    "pathway_results": "pathway_enrichment_AMI_LDA_profiles.csv",
}

PROFILES = [
    "ACUTE-CARD",
    "CARDIOMIX",
    "SMO-CARD",
]

PLOT_PARAMS = {
    "ACUTE-CARD": {"cmap": "Reds"},
    "CARDIOMIX": {"cmap": "Oranges"},
    "SMO-CARD": {"cmap": "PuRd"},
}

# =============================================================================
# LDA Themes
# =============================================================================

cluster_themes = {
    "Cluster 0 - Theme 1": ['k92', 'm19', 'k62', 'r94', 'k80', 'r93', 'i71', 'r07', 'm13', 'n40',
                            'i73', 'm17', 'n39', 'k64', 'j18', 'd12', 'k59', 'k63', 'i24', 'a09',
                            'j90', 'i35', 'k21', 'r11', 'i45', 'y83', 'i34', 'r55', 'j22', 'd64',
                            'e66', 'z82', 'i47', 'k57', 'i20', 'n17', 'i49', 'i46', 'e87', 'i95',
                            'e78', 'r00', 'i44', 'i48', 'i10', 'i08', 'i50', 'i51', 'z95', 'i25'],

    "Cluster 0 - Theme 2": ['m25', 'r10', 'm13', 'n40', 'm81', 'i45', 'i35', 'h91', 'j98', 'm79',
                            'y84', 'k44', 'd50', 'j18', 'j90', 'h25', 'h26', 'r79', 'y83', 'm54',
                            'f41', 'k29', 'z90', 'r06', 'f32', 'i50', 'e03', 'j44', 't81', 'i34',
                            'j45', 'n18', 'z96', 'z85', 'i48', 'z72', 'm19', 'k21', 'i51', 'e66',
                            'e11', 'f17', 'i24', 'r07', 'i20', 'z82', 'i10', 'z95', 'e78', 'i25'],

    "Cluster 1 - Theme 1": ['l98', 'r56', 'r54', 'r51', 'k29', 'k44', 'z99', 'r26', 'c34', 'd50',
                            'n19', 'i71', 'j98', 'r04', 'r11', 'r91', 'n40', 'i26', 'i07', 'r55',
                            'i73', 'b96', 'f32', 'j90', 'i67', 'a09', 'i48', 'i63', 'n17', 'n39',
                            'e03', 'h26', 'a41', 't82', 'i47', 'z90', 'r93', 'i95', 'g93', 'i49',
                            'r00', 'y83', 'z85', 'r57', 'i24', 'i46', 'i50', 'e78', 'z82', 'i25'],

    "Cluster 1 - Theme 2": ['z75', 'r94', 'i42', 'c44', 'k64', 'h25', 'r10', 'r31', 'h52', 'j69',
                            'k59', 'j45', 'k80', 'm81', 'm13', 'k92', 'm54', 't81', 'f41', 'r69',
                            'k57', 'j22', 'k21', 'y95', 'z72', 'j44', 'z96', 'i34', 'r79', 'd64',
                            'i08', 'n17', 'n18', 'i45', 'm19', 'i35', 'e11', 'i44', 'e87', 'j96',
                            'r07', 'i48', 'j18', 'e66', 'i20', 'f17', 'i51', 'i25', 'i10', 'z95'],

    "Cluster 2 - Theme 1": ['k92', 'i08', 'r32', 'i48', 'i50', 'e66', 'e86', 'b96', 'r11', 'f32',
                            'r13', 'm13', 'n40', 'm47', 'r42', 'd50', 'r54', 'm25', 'r06', 'n18',
                            'k57', 'd64', 'r53', 'f05', 'k44', 'k29', 'r00', 'r55', 'e87', 'w19',
                            'z96', 'm79', 'n17', 'i24', 'k21', 'r33', 'i20', 'e78', 'i10', 'r07',
                            'i95', 'm54', 'm19', 'i51', 'i67', 'n39', 'r26', 'k59', 'z95', 'i25'],

    "Cluster 2 - Theme 2": ['r00', 'k29', 'r11', 'h25', 'i47', 'k59', 'j44', 'e78', 'b95', 'e86',
                            'r94', 'e83', 'l89', 'i20', 'z96', 'i10', 'y84', 'z90', 't82', 'i46',
                            'a09', 'n39', 'd50', 'k92', 'i24', 'i73', 'j22', 'b96', 'i34', 'z85',
                            'i08', 'j98', 'i44', 'n18', 'y95', 't81', 'j96', 'd64', 'a41', 'z95',
                            'i95', 'y83', 'i51', 'i48', 'j90', 'i25', 'e87', 'j18', 'n17', 'i50']
}

# =============================================================================
# Utility Functions
# =============================================================================

def save_dataframe(df, filename):
    filepath = Path(PATH) / filename
    df.to_csv(filepath, index=False)
    print(f"Saved: {filepath}")


def themes_to_dataframe(cluster_themes):
    rows = []

    for label, codes in cluster_themes.items():

        cluster, theme = label.split(" - ")

        rows.extend(
            {
                "Cluster": cluster,
                "Theme": theme,
                "ICD": code.upper(),
            }
            for code in codes
        )

    return pd.DataFrame(rows)


def map_icd_to_genes(themes_df, phecode_map, phewas_map):

    phecodes_df = themes_df.merge(
        phecode_map,
        on="ICD",
        how="inner",
    )

    genes_df = phecodes_df.merge(
        phewas_map,
        on="Phecode",
        how="inner",
    )

    return phecodes_df, genes_df


def export_gene_list(
    df,
    output_file,
    gene_col="gene_name",
):

    genes = (
        df[gene_col]
        .dropna()
        .loc[lambda x: x != "-"]
        .unique()
        .tolist()
    )

    with open(output_file, "w") as f:
        f.write("\n".join(genes))

    print(f"{len(genes)} genes saved")

    return genes


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_pathway_heatmap(df):

    heatmap_data = df.pivot(
        index="Pathway name",
        columns="profile",
        values="neg log_FDR",
    )

    plt.figure(figsize=(18, 8))

    sns.heatmap(
        heatmap_data,
        cmap=sns.diverging_palette(
            220,
            10,
            as_cmap=True,
        ),
        annot=True,
        fmt=".1f",
        linewidths=0.5,
        cbar_kws={
            "label": r"$-\log_{10}(FDR)$"
        },
    )

    plt.title(
        "Pathway Enrichment Analysis Heatmap",
        fontsize=18,
    )

    plt.xlabel("Profile")
    plt.ylabel("Pathway")

    plt.tight_layout()

    plt.savefig(
        Path(PATH) / "pathway_enrichment_heatmap.svg",
        bbox_inches="tight",
    )

    plt.savefig(
        Path(PATH) / "pathway_enrichment_heatmap.pdf",
        bbox_inches="tight",
    )

    plt.show()


def plot_profile_enrichment(
    df,
    profiles,
    output_file,
    top_n=20,
):

    global_max = (
        df["neg log_FDR"].max() * 1.05
    )

    fig, axes = plt.subplots(
        1,
        len(profiles),
        figsize=(24, 10),
        facecolor="white",
        sharex=True,
        sharey=True,
    )

    for i, profile in enumerate(profiles):

        ax = axes[i]

        df_profile = (
            df[df["profile"] == profile]
            .sort_values(
                "neg log_FDR",
                ascending=False,
            )
            .head(top_n)
        )

        cmap = cm.get_cmap(
            PLOT_PARAMS[profile]["cmap"] + "_r"
        )

        norm = plt.Normalize(
            df_profile["neg log_FDR"].min(),
            df_profile["neg log_FDR"].max(),
        )

        colors = [
            cmap(norm(x))
            for x in df_profile["neg log_FDR"]
        ]

        ax.barh(
            df_profile["Pathway name"],
            df_profile["neg log_FDR"],
            color=colors,
        )

        ax.invert_yaxis()

        ax.set_xlim(0, global_max)

        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")

        ax.set_title(
            profile,
            fontsize=20,
            pad=15,
        )

        if i == 0:
            ax.set_ylabel(
                "Pathway Name",
                fontsize=18,
            )
        else:
            ax.tick_params(
                axis="y",
                length=0,
            )

        ax.tick_params(
            axis="both",
            labelsize=14,
        )

        ax.spines["top"].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.55,
        0.94,
        r"$-\log_{10}(FDR)$",
        ha="center",
        fontsize=18,
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(
        f"{output_file}.svg",
        bbox_inches="tight",
    )

    plt.savefig(
        f"{output_file}.pdf",
        bbox_inches="tight",
    )

    plt.show()


# =============================================================================
# Main Workflow
# =============================================================================

print("\n--- Step 1: Create ICD Theme Table ---")

themes_df = themes_to_dataframe(
    cluster_themes
)

save_dataframe(
    themes_df,
    FILES["lda_themes"],
)

# =============================================================================

print("\n--- Step 2: ICD → Phecode → Gene Mapping ---")

phecode_map = pd.read_csv(
    Path(PATH) / FILES["phecode_map"],
    encoding="ISO-8859-1",
)

phewas_map = (
    pd.read_csv(
        Path(PATH) / FILES["phewas_gene_map"],
        encoding="ISO-8859-1",
    )
    .rename(
        columns={
            "phewas.code": "Phecode"
        }
    )
)

phecodes_df, genes_df = map_icd_to_genes(
    themes_df,
    phecode_map,
    phewas_map,
)

save_dataframe(
    phecodes_df,
    "phecodes_features.csv",
)

save_dataframe(
    genes_df,
    "PheWAS_phecodes_features.csv",
)

# =============================================================================

print("\n--- Step 3: Export Gene List ---")

gene_list = export_gene_list(
    genes_df,
    Path(PATH) / "gene_list.txt",
)

print(
    f"Unique genes extracted: {len(gene_list)}"
)

# =============================================================================

print("\n--- Step 4: Load Pathway Results ---")

enrichment_df = pd.read_csv(
    Path(PATH) / FILES["pathway_results"],
    encoding="ISO-8859-1",
)

# =============================================================================

print("\n--- Step 5: Generate Heatmap ---")

plot_pathway_heatmap(
    enrichment_df
)

# =============================================================================

print("\n--- Step 6: Generate Profile Comparison Plot ---")

plot_profile_enrichment(
    enrichment_df,
    profiles=PROFILES,
    output_file=(
        Path(PATH)
        / "pathway_enrichment_comparison"
    ),
)

print(
    "\n✅ Pathway enrichment analysis complete."
)