# Clinical Multimorbidity Trajectories after AMI

## Overview
This repository contains the code and analysis scripts used in the study *Explainable Temporal Machine Learning of Multimorbidity Trajectories after Acute Myocardial Infarction*.

- Clustering of longitudinal ICD‑10 diagnoses using DTW‑k‑means.
- Supervised classification of patient profiles with CatBoost, XGBoost, etc.
- Topic modeling, network analysis, and PheWAS.

## Repository Structure
```
AMI_multimorbidity_prediction/
├─ scripts/               # All Python scripts
├─ docs/                 # Manuscript files, response letter, graphical abstract
├─ results/              # Generated figures, tables, and plots
├─ README.md
├─ CONTRIBUTING.md
├─ CODE_OF_CONDUCT.md
├─ LICENSE
└─ .gitignore
```

## Installation
```bash
git clone <repo-url>
cd AMI_multimorbidity_prediction
python -m pip install -r requirements.txt
```

## Usage
All scripts can be run from the `scripts/` directory. Example:
```bash
python clustering.py
python supervised_learning_pre_AMI_analysis.py
```
Each script provides a `--help` flag for detailed arguments.

## Data Availability Statement
The UK Biobank dataset used in this study cannot be publicly shared due to licensing restrictions. Researchers wishing to reproduce the analyses must request access to the UK Biobank resource directly from the UK Biobank (see https://www.ukbiobank.ac.uk/). A brief description of the dataset and its DOI can be included here once obtained.

## Citation
Please cite the manuscript when using this code. A BibTeX entry will be added to `CITATION.cff` in a future release.