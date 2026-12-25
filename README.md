# Bleep ML Internship Projects

This repository contains the three machine learning projects I completed for my internship at Bleep Education. Each project covers a different type of problem (regression, classification and clustering) and follows the same steps: check and clean the data, explore it, train and compare algorithms, evaluate them honestly, and write a report.

## Projects

| # | Project | Task | Dataset | Main result |
| :-: | :--- | :--- | :--- | :--- |
| 01 | [Used Car Price Prediction](01-used-car/) | Regression | [CarDekho vehicle dataset (Kaggle)](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) | Random Forest was the best model: R² 0.9432 and MAE about ₹72,897 (saved results, see the reproducibility note below) |
| 02 | [Email Spam Detection](02-email-spam/) | Classification | [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | Random Forest was the best model: precision 0.9367, recall 0.9256 and 21 false positives on 842 test emails |
| 03 | [Seeds Clustering](03-seeds-clustering/) | Clustering | [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds) | Hierarchical Clustering (ARI 0.7970) and K-Means (ARI 0.7733) with k = 3; DBSCAN found only one cluster |

Every project folder has its own README with the objective, dataset details, workflow, results and key learnings.

## Folder structure

```
Bleep_ML_internship/
├── README.md
├── requirements.txt
├── .gitignore
├── 01-used-car/
│   ├── data/
│   │   └── Car details v3.csv
│   ├── plots/                      (6 figures)
│   ├── used_car_price_prediction.ipynb
│   ├── report.md
│   ├── report.pdf
│   └── README.md
├── 02-email-spam/
│   ├── data/
│   │   ├── spambase.data
│   │   ├── spambase.names
│   │   └── spambase.DOCUMENTATION
│   ├── plots/                      (6 figures)
│   ├── email_spam_detection.ipynb
│   ├── report.md
│   ├── report.pdf
│   └── README.md
└── 03-seeds-clustering/
    ├── data/
    │   └── seeds_dataset.txt
    ├── plots/                      (8 figures)
    ├── seeds_clustering.ipynb
    ├── report.md
    ├── report.pdf
    └── README.md
```

## How to run the notebooks

1. Install the packages once, from this folder: `pip install -r requirements.txt` (use Python 3.10, 3.11 or 3.12).
2. Go into the project folder you want, for example: `cd 01-used-car`
3. Start Jupyter there: `jupyter notebook used_car_price_prediction.ipynb` (the notebook names are `email_spam_detection.ipynb` and `seeds_clustering.ipynb` for the other two projects).
4. Choose **Kernel → Restart & Run All**.

**Important: run each notebook from inside its own project folder.** The notebooks read the data from `data/...` and save figures to `plots/...` using relative paths. If you start a notebook from this top-level folder instead, it stops with a `FileNotFoundError`.

## What was tested

- `pip install -r requirements.txt` works, and all three notebooks run from beginning to end with no errors on Python 3.10.20, 3.11.15 and 3.12.3.
- The saved results of Projects 02 and 03 are reproduced exactly on every one of these runs.
- Python 3.10.11 itself was not tested.

## Reproducibility note for Project 01

The Random Forest and Decision Tree numbers saved in the Project 01 notebook and report are slightly different from what you get with the package versions in `requirements.txt`. With NumPy 1.26.4, Linear Regression gives identical results, but Random Forest gives R² 0.9424 (instead of 0.9432) and Decision Tree gives R² 0.8425 (instead of 0.8664), which puts the Decision Tree below Linear Regression.

The saved numbers were reproduced exactly in a test environment with NumPy 2.2.6 (Python 3.10, pandas 2.2.2, scikit-learn 1.7.2, matplotlib 3.9.4). The cause is that `np.log1p` returns values that differ in the last digit between NumPy 1.26 and 2.x for about a quarter of the training prices, and tree models react to tiny differences like that. Random Forest was the best model in every environment that was tested. The exact install command for reproducing the saved numbers is in `01-used-car/README.md`.

## Datasets

The datasets are included in each project's `data/` folder, unchanged from the original downloads. The sources are linked in the table above. Spambase and Seeds come from the UCI Machine Learning Repository, and the used car data comes from Kaggle.
