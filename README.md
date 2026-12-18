<div align="right">

**English** | [فارسی](./README.fa.md)

</div>

# Loan Approval Prediction — Data Mining & Machine Learning

An end-to-end Python Data Mining & Machine Learning pipeline on the **Loan Approval Dataset** (`loan_approval_dataset.csv`), implementing, tuning, comparing, and validating four classic algorithms with automated exploratory data analysis (EDA), evaluation visualizations, sanity checks, and automated reporting.

## Implemented Algorithms

| Category | Algorithm | Module |
|---|---|---|
| Frequent Pattern Mining | **FP-Growth** + Association Rules + Rule-Based Classifier | `src/frequent_pattern_part.py` |
| Supervised Classification | **Decision Tree** (with GridSearchCV on training split) | `src/decision_tree_part.py` |
| Probabilistic Classification | **Naive Bayes** (3 variants selected via Cross-Validation) | `src/naive_bayes_part.py` |
| Unsupervised Learning | **K-Means Clustering** (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz + PCA) | `src/clustering_part.py` |

## Project Structure

```text
loan-approval-data-mining/
├── main.py                      # Main pipeline entry point
├── sanity_checks.py             # Validation tests (Permutation, Reproducibility, Sensitivity)
├── requirements.txt             # Python dependencies
├── data/
│   └── loan_approval_dataset.csv
├── src/
│   ├── preprocessing.py         # Loading, cleaning, 70/30 Stratified train/test split
│   ├── eda.py                   # Exploratory data analysis plots
│   ├── evaluation.py            # Shared metrics & model comparison plots
│   ├── frequent_pattern_part.py
│   ├── decision_tree_part.py
│   ├── naive_bayes_part.py
│   ├── clustering_part.py
│   └── report.py                # Automated Markdown report generator
└── outputs/                     # Generated reports, figures, and CSV tables
```

## Getting Started

Requires **Python 3.9+**.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Run Main Pipeline
```bash
python main.py
```

### Run Validation Sanity Checks (Optional)
```bash
python sanity_checks.py
```
