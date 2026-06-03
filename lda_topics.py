### LDA Analysis Phases for clustering Profiling

import numpy as np
import pandas as pd

#path = "/Users/Hp/Desktop/tony_AMI_data/"

df_1 = pd.read_csv(path+'postAMI_wide_actual_values.csv')

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# ✅ Correct ICD code selection
icd_cols = [col for col in df_1.columns if col not in ['eid', 'profile', 'Age', 'I21', 'n_icd_present']]

def lda_per_cluster(df_1, cluster_labels, icd_cols, n_topics=2, n_top_terms=10):
    lda_results = {}

    # Binary representation of ICD codes
    pre_binary = df_1[icd_cols].notna().astype(int)
    pre_binary["profile"] = cluster_labels

    for cl in sorted(pre_binary["profile"].unique()):
        cluster_subset = pre_binary[pre_binary["profile"] == cl]
        documents = []
        for _, row in cluster_subset[icd_cols].iterrows():
            codes = [icd for icd, val in row.items() if val == 1]
            if codes:
                documents.append(" ".join(codes))

        if len(documents) < 5:  # avoid too-small clusters
            print(f"⚠️ Cluster {cl} too small for LDA.")
            continue

        # Vectorize
        vectorizer = CountVectorizer()
        X_counts = vectorizer.fit_transform(documents)

        # Fit LDA
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(X_counts)

        # Extract topics
        terms = vectorizer.get_feature_names_out()
        topics = []
        for i, topic in enumerate(lda.components_):
            top_terms = [terms[j] for j in topic.argsort()[-n_top_terms:]]
            topics.append(top_terms)
            print(f"Cluster {cl} - Theme {i+1}: {top_terms}")

        lda_results[cl] = topics

    return lda_results

# Run LDA per cluster
lda_topics = lda_per_cluster(df_1, df_1["profile"], icd_cols, n_topics=2, n_top_terms=10)

from collections import Counter
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# === ICD to category map ===
icd_category_map = {
    "I20": "Ischemic heart disease",
    "I24": "Ischemic heart disease",
    "I25": "Ischemic heart disease",

    "I46": "Cardiac arrest",
    "I48": "Atrial fibrillation/flutter",
    "I49": "Arrhythmias",
    "I50": "Heart failure",
    "I51": "Other heart disease",
    "I44": "Conduction disorder",
    "I45": "Conduction disorder",

    # Newly added
    "I10": "Hypertension",
    "I08": "Valve disorders",
    "I67": "Cerebrovascular disease",
    "I95": "Hypotension",

    "E11": "Diabetes mellitus (type 2)",
    "E78": "Dyslipidemia",
    "E87": "Electrolyte imbalance",
    "E66": "Obesity",

    "N17": "Acute kidney injury",
    "N39": "Urinary tract disorders",

    "D64": "Anemia",

    "J18": "Pneumonia",
    "J90": "Pleural effusion",

    "K57": "Diverticular disease",
    "K59": "Constipation",

    "M54": "Back pain",
    "M19": "Osteoarthritis",

    "F17": "Nicotine dependence",

    "Z82": "Family history of CVD",
    "Z95": "Cardiac device/pacemaker",
    "Z85": "History of malignancy",

    "R00": "Cardiac symptoms (palpitations)",
    "R07": "Chest pain",
    "R26": "Gait abnormalities",
    "R57": "Shock",

    "A41": "Sepsis",

    "Y83": "Complications of surgical procedures"
}

# === Cluster themes ===
cluster_themes = {
    "Cluster 1 - Theme 1": ['e78', 'r00', 'i44', 'i48', 'i10', 'i08', 'i50', 'i51', 'z95', 'i25'],
    "Cluster 1 - Theme 2": ['e11', 'f17', 'i24', 'r07', 'i20', 'z82', 'i10', 'z95', 'e78', 'i25'],
    "Cluster 2 - Theme 1": ['r00', 'y83', 'z85', 'r57', 'i24', 'i46', 'i50', 'e78', 'z82', 'i25'],
    "Cluster 2 - Theme 2": ['r07', 'i48', 'j18', 'e66', 'i20', 'f17', 'i51', 'i25', 'i10', 'z95'],
    "Cluster 3 - Theme 1": ['i95', 'm54', 'm19', 'i51', 'i67', 'n39', 'r26', 'k59', 'z95', 'i25'],
    "Cluster 3 - Theme 2": ['i95', 'y83', 'i51', 'i48', 'j90', 'i25', 'e87', 'j18', 'n17', 'i50']
}

# === Map ICD codes to categories ===
def map_icd_to_category(icd_codes):
    return [icd_category_map.get(code.upper(), "Other/Unknown") for code in icd_codes]

# Count categories per cluster
cluster_category_counts = {}
for theme, codes in cluster_themes.items():
    cluster = theme.split(" - ")[0]
    categories = map_icd_to_category(codes)
    cluster_category_counts.setdefault(cluster, []).extend(categories)

# Convert to DataFrame
category_rows = []
for cluster, cats in cluster_category_counts.items():
    for cat, count in Counter(cats).items():
        category_rows.append({"Cluster": cluster, "Category": cat, "Count": count})

category_df = pd.DataFrame(category_rows)

# Pivot for heatmap
heatmap_data = category_df.pivot(index="Category", columns="Cluster", values="Count").fillna(0)

# Plot with increased axis title font size and color bar tick label size
plt.figure(figsize=(24, 12))
ax = sns.heatmap(heatmap_data, annot=False, cmap="Reds", fmt="g", cbar_kws={'label': 'Count'})
ax.set_xlabel("Cluster", fontsize=26)
ax.set_ylabel("Clinical Category", fontsize=26)
ax.figure.axes[-1].yaxis.label.set_size(23)       # Color bar label font size
ax.figure.axes[-1].tick_params(labelsize=23)      # Color bar tick label font size
plt.xticks(fontsize=26)
plt.yticks(fontsize=26)
plt.tight_layout()
plt.savefig(path+"cluster_category_heatmap_with_colorbar_ticks.pdf")
plt.savefig(path+"cluster_category_heatmap_with_colorbar_ticks.svg")
plt.show()