# Seeds Clustering (Clustering)

This is one of three projects I completed for my machine learning internship at Bleep Education. It is an unsupervised learning project: I grouped 210 wheat seeds using only their measurements, with three clustering algorithms (K-Means, Hierarchical Clustering and DBSCAN), and then checked how close the groups were to the real wheat varieties.

## Objective

- Group seeds that look alike using only their physical measurements.
- Compare K-Means, Hierarchical Clustering (Ward) and DBSCAN.
- Evaluate the clusters in two separate ways: internal metrics that need no labels, and external metrics that compare against the true varieties.

## Problem statement

Each seed has seven measurements (area, perimeter, compactness, kernel length, kernel width, asymmetry coefficient and kernel groove length). Without using the variety label, group the seeds into clusters and see how well those clusters match the three real varieties.

Clustering suits this problem because we want to discover groups instead of predicting a known target, and it would be useful when the variety is not known. The dataset happens to include the true varieties, so the result can be checked afterwards. The `variety` column is never given to any algorithm. It is used only for the final comparison.

## Dataset

- **Source:** [UCI Seeds (Dataset 236)](https://archive.ics.uci.edu/dataset/236/seeds), file `data/seeds_dataset.txt`.
- **Size:** 210 seeds, 7 numeric features and 1 label column (`variety`, values 1, 2 and 3, with 70 seeds each).
- **File format:** there is no header row and the values are separated by tabs (some rows use double tabs), so I read the file with a whitespace separator and named the columns myself.
- **Checks:** no missing values and no duplicate rows. As a sanity check on the column order, the `compactness` column matches the formula 4πA / P² (largest difference 0.001).

## Tools and technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn (K-Means, Agglomerative Clustering, DBSCAN, PCA and the metrics), SciPy (for the dendrogram) and Jupyter Notebook. The package versions are pinned in the `requirements.txt` file in the repository root.

## Workflow

1. Loaded the file, named the columns and checked the data.
2. Kept the `variety` label aside and standardised the 7 features with `StandardScaler`, because all three algorithms use distances.
3. Explored the data: summary statistics, skewness, unusual values (5 values flagged by the IQR rule, which I kept) and correlations. `area` and `perimeter` are almost the same measurement (r = 0.994).
4. Plotted the feature distributions and a correlation heatmap.
5. Ran K-Means for k = 2 to 8 and looked at inertia, Silhouette Score and Davies-Bouldin Index to choose k.
6. Fitted K-Means (k = 3), Hierarchical Clustering with Ward linkage (3 clusters, with a dendrogram) and DBSCAN.
7. Evaluated with internal metrics first (Silhouette Score and Davies-Bouldin Index). Only after that did I use the true varieties for external metrics (Adjusted Rand Index and Normalized Mutual Information) and contingency tables.
8. Used PCA to squash the 7 dimensions into 2 so that the clusters can be drawn.

## Algorithms implemented

- **K-Means:** places k centres, assigns each seed to its nearest centre, moves each centre to the average of its seeds, and repeats. It needs k in advance.
- **Hierarchical Clustering (Ward linkage):** starts with each seed alone and keeps merging the two closest groups, choosing the merge that increases the spread inside the groups the least. The dendrogram is cut to give 3 clusters.
- **DBSCAN:** groups seeds that are packed closely together and labels isolated seeds as noise. It does not need k, but it needs `eps` and `min_samples`. I used `min_samples = 14` (2 × the 7 features, a common rule of thumb) and took `eps = 1.5099` from the knee of the k-distance plot. That plot uses the distance to the 14th neighbour, counting the seed itself, so it is really the distance to the 13th other seed.

I did not run large hyperparameter searches. Each setting follows one rule that is explained in the notebook.

## Why k = 3?

- The elbow in the inertia curve bends at k = 3: inertia drops by 228.5 from k = 2 to 3, but only by 59.4 from 3 to 4.
- The internal metrics, on their own, actually prefer k = 2: Silhouette 0.4658 (k = 2) against 0.4007 (k = 3), and Davies-Bouldin 0.7969 against 0.9279 (lower is better).
- I still used k = 3 because the dataset has three wheat varieties, and the elbow also bends there. This is knowledge about the number of groups. The labels themselves were never given to the algorithms.
- The comparison with the true varieties supports it: K-Means with k = 3 has ARI 0.7733, against 0.4805 for k = 2.

## Results and evaluation

**Internal evaluation (no labels used):**

| Model | Clusters | Noise points | Silhouette | Davies-Bouldin |
| :--- | ---: | ---: | ---: | ---: |
| K-Means (k=3) | 3 | 0 | 0.4007 | 0.9279 |
| Hierarchical (Ward, k=3) | 3 | 0 | 0.3926 | 0.9445 |
| DBSCAN | 1 | 2 | not available | not available |

**External evaluation (compared with the true varieties, only after clustering):**

| Model | ARI | NMI |
| :--- | ---: | ---: |
| K-Means (k=3) | 0.7733 | 0.7279 |
| Hierarchical (Ward, k=3) | 0.7970 | 0.7498 |
| DBSCAN (noise counted as its own group) | 0.0002 | 0.0183 |

What this means:

- K-Means and Hierarchical Clustering give similar results. Hierarchical matches the real varieties slightly better (ARI 0.7970 against 0.7733), while K-Means scores slightly better on the internal metrics. The difference is small, so neither is clearly better.
- Both found three groups of about 70 seeds each, like the real varieties. 17 of the 210 seeds (K-Means) and 15 (Hierarchical) are outside the majority variety of their cluster, and every one of them involves variety 1, which overlaps with the other two varieties in the PCA plot.
- The internal and external metrics tell different stories about k. The internal metrics prefer 2 clusters, but the true varieties follow 3 clusters much better.

**DBSCAN limitation:** with the rule-based `eps`, DBSCAN found only 1 cluster (208 seeds) and 2 noise points. The varieties overlap, so it sees one dense group. Because it has a single cluster, Silhouette and Davies-Bouldin cannot be calculated, and its ARI and NMI are close to 0. A short sensitivity check shows that other values of `eps` do not fix this: `eps` = 1.0 gives 3 clusters only by labelling 74 of the 210 seeds (35%) as noise, and `eps` = 0.8 gives 2 clusters with 180 noise points. That check was only for explanation, not for choosing `eps`.

Other limitations: only 210 seeds, one fixed random seed (`random_state=42`), and the strongly correlated size features mean the data has fewer independent measurements than 7.

## Folder structure

```
03-seeds-clustering/
├── data/
│   └── seeds_dataset.txt
├── plots/                      (8 figures, 01 to 08)
├── seeds_clustering.ipynb
├── report.md
├── report.pdf
└── README.md
```

## How to run the notebook

1. Install the packages from the repository root: `pip install -r requirements.txt` (Python 3.10 to 3.12).
2. Open a terminal in this folder: `cd 03-seeds-clustering`
3. Start Jupyter: `jupyter notebook seeds_clustering.ipynb`
4. Choose **Kernel → Restart & Run All**.

Run it from inside this folder, because the notebook reads `data/...` and saves figures to `plots/` using relative paths. When the notebook was re-run on another machine, the printed results were identical.

## Key learnings

- Distance-based algorithms need scaled features, otherwise the features with the biggest numbers dominate.
- Internal metrics (Silhouette, Davies-Bouldin) and external metrics (ARI, NMI) answer different questions, and they can disagree. I kept them in separate sections and never used the labels to train.
- Choosing k is a judgement call. I explained why I used k = 3 even though the internal metrics prefer k = 2.
- No algorithm works everywhere. DBSCAN fails on data where the groups overlap, and that is a useful result, not a mistake.
- PCA helps to look at clusters in 2D, and the plot is only a summary of the 7 dimensions (the first two components explain 89.0% of the variance).

## Conclusion

Hierarchical Clustering (ARI 0.7970) and K-Means (ARI 0.7733) recovered the three wheat varieties fairly well from the measurements alone, with variety 1 being the hardest to separate. DBSCAN could not separate the overlapping varieties. The full details are in `report.md` and `report.pdf`.
