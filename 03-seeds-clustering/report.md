# Seeds Clustering — Project Report

**Project:** `03-seeds-clustering` (Clustering)  
**Dataset:** [UCI Seeds (Dataset 236)](https://archive.ics.uci.edu/dataset/236/seeds) (`data/seeds_dataset.txt`)  
**Notebook:** `seeds_clustering.ipynb`  
**Random Seed:** `random_state=42`

---

## 1. Introduction

Clustering is a type of **unsupervised learning**: an algorithm looks for groups of similar items in the data without being told the right answer. In this project, 210 wheat seeds are grouped using seven measurements of their shape and size. Three algorithms are implemented in `seeds_clustering.ipynb` and compared: **K-Means**, **Hierarchical Clustering (Ward linkage)** and **DBSCAN**.

The results are evaluated in two separate ways. **Internal evaluation** (Silhouette Score and Davies-Bouldin Index) uses only the data and the clusters. **External evaluation** (Adjusted Rand Index and Normalized Mutual Information) compares the clusters with the true wheat varieties, and is possible only because this dataset happens to include them.

---

## 2. Problem Statement

**Goal:** group seeds that look alike using only their seven measurements, and find out how well the groups match the three real wheat varieties.

**Why clustering is suitable:**
1. We want to *discover groups* rather than predict a known target, so this is an unsupervised problem.
2. Identifying the variety of a seed normally needs an expert or a lab test. Grouping seeds automatically from measurements is useful when labels are missing.
3. All seven features are continuous numbers, so distance-based grouping makes sense.
4. The dataset also contains the true variety, so the result can be checked honestly afterwards.

**Rules followed:** the `variety` column is never given to any algorithm. It is used only after clustering, for the external comparison. Internal and external metrics are reported separately.

---

## 3. Dataset Description

- **Original Source:** [UCI Machine Learning Repository — Seeds (Dataset 236)](https://archive.ics.uci.edu/dataset/236/seeds).
- **Verified Input File:** `data/seeds_dataset.txt` (SHA-256: `1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f`). It has 210 lines with 8 values each, **no header row**, and tab-separated values (some rows have double tabs), so it is read with a whitespace separator and the column names are assigned in the UCI order.
- **Shape and Types:** `210` rows × `8` columns (`7` `float64` features and `1` `int64` label), with `0` missing values and `0` duplicate rows.
- **Class Distribution (for information only):** variety 1 = `70`, variety 2 = `70`, variety 3 = `70` seeds. According to the UCI description the varieties are Kama, Rosa and Canadian.
- **Column-Order Check:** UCI defines compactness as 4πA / P². The largest difference between the `compactness` column and this formula is `0.001`, which confirms that the columns were named correctly.

| # | Feature | Meaning |
|---|---|---|
| 1 | `area` | Area of the kernel |
| 2 | `perimeter` | Perimeter of the kernel |
| 3 | `compactness` | 4πA / P² (how round the kernel is) |
| 4 | `kernel_length` | Length of the kernel |
| 5 | `kernel_width` | Width of the kernel |
| 6 | `asymmetry_coefficient` | How asymmetric the kernel is |
| 7 | `kernel_groove_length` | Length of the kernel groove |
| 8 | `variety` | Wheat variety (1, 2 or 3), **not used for clustering** |

---

## 4. Data Preprocessing

The raw data is already clean, so only two steps were needed:

1. **Separate features from the label:** `X` (the 7 measurements) is the only input to the algorithms. `y_true` (the variety) is kept aside for the external evaluation.
2. **Standardise the features** with `StandardScaler` (mean 0, standard deviation 1). K-Means, Hierarchical Clustering and DBSCAN all use distances, and without scaling a feature with large numbers (such as `area`, about 10–21) would dominate one with small numbers (such as `compactness`, about 0.81–0.92).

No rows were removed. There is no train/test split because clustering has no target to predict, so the scaler is fitted on all 210 seeds and no test information can leak.

---

## 5. EDA

The EDA uses only the seven measurements and never the variety label.

- **Ranges:** `area` 10.59–21.18, `perimeter` 12.41–17.25, `compactness` 0.808–0.918, `kernel_length` 4.899–6.675, `kernel_width` 2.630–4.033, `asymmetry_coefficient` 0.765–8.456, `kernel_groove_length` 4.519–6.550. The very different scales confirm that scaling is needed.
- **Skewness:** small for every feature, from `-0.54` (`compactness`) to `0.56` (`kernel_groove_length`), so no transformation is needed.
- **Unusual values (1.5 × IQR rule):** `3` for `compactness` and `2` for `asymmetry_coefficient`; none for the other features. They are plausible measurements, so they were kept.
- **Groove longer than kernel:** `15` seeds have a `kernel_groove_length` larger than their `kernel_length`. These are measured values and were kept.
- **Strong correlations (|r| ≥ 0.9):** `area` vs `perimeter` (`0.994`), `perimeter` vs `kernel_length` (`0.972`), `area` vs `kernel_width` (`0.971`), `area` vs `kernel_length` (`0.95`), `perimeter` vs `kernel_width` (`0.945`) and `kernel_length` vs `kernel_groove_length` (`0.933`). The size measurements move together, so the data has fewer independent directions than 7.

---

## 6. Data Visualization

### Distribution of the Seven Seed Measurements
![Distribution of the Seven Seed Measurements](plots/01_feature_distributions.png)

`area`, `perimeter` and `kernel_groove_length` each show two humps (for example `area` has peaks near 12 and 19), which hints at more than one size group. `compactness` has one hump with a longer left tail, `asymmetry_coefficient` has one hump with a longer right tail, and `kernel_width` is spread almost evenly. No single feature separates the seeds into clean groups.

### Correlation Between the Seed Measurements
![Correlation Between the Seed Measurements](plots/02_correlation_heatmap.png)

The five size measurements are strongly and positively correlated (0.75–0.99). `compactness` is most related to `kernel_width` (0.76) and only weakly to `kernel_length` (0.37). `asymmetry_coefficient` is only weakly and negatively related to the other features (-0.33 to -0.01), so it adds different information.

---

## 7. Model Implementation

All three algorithms use the scaled data. No large hyperparameter search was done; each setting follows one documented rule.

- **K-Means:** places *k* centres, assigns each seed to the nearest centre, moves each centre to the average of its seeds, and repeats. Run with `n_init=10` and `random_state=42`.
- **Hierarchical Clustering (Ward linkage):** starts with every seed alone and keeps merging the two closest groups, where Ward merges the pair that increases the within-group spread the least. The tree is cut to give 3 clusters.
- **DBSCAN:** groups seeds that are packed closely together and labels isolated seeds as noise (`-1`). It needs `min_samples` and `eps`.

### Choosing k for K-Means
For k = 2 to 8, three label-free numbers were recorded (inertia, Silhouette Score, Davies-Bouldin Index):

| k | Inertia | Silhouette (higher is better) | Davies-Bouldin (lower is better) |
|---|---|---|---|
| 2 | 659.1718 | 0.4658 | 0.7969 |
| 3 | 430.6590 | 0.4007 | 0.9279 |
| 4 | 371.3017 | 0.3276 | 1.0626 |
| 5 | 326.5137 | 0.2849 | 1.1825 |
| 6 | 289.8040 | 0.2798 | 1.1457 |
| 7 | 262.9736 | 0.2709 | 1.1864 |
| 8 | 240.6426 | 0.2510 | 1.2497 |

![K-Means: Elbow, Silhouette and Davies-Bouldin for k = 2 to 8](plots/03_kmeans_k_selection.png)

The inertia curve bends at k = 3 (the drop from k = 2 to 3 is 228.5, and from k = 3 to 4 only 59.4). However, the Silhouette Score and the Davies-Bouldin Index on their own both prefer **k = 2**. **k = 3** was used for K-Means and Hierarchical Clustering because the dataset documentation says the seeds belong to three wheat varieties and the elbow also bends at 3. This is domain knowledge about the number of groups; the variety labels themselves were never given to the algorithms.

### Final settings
- **K-Means:** `k = 3`. Cluster sizes: `72`, `67`, `71`.
- **Hierarchical (Ward):** `3` clusters. Cluster sizes: `73`, `70`, `67`. scikit-learn and SciPy give identical clusters (ARI = `1.0`). The last three merges happen at heights `9.41`, `21.6` and `39.79`, so one cluster is clearly more distinct than the other two.

![Dendrogram (Ward Linkage, Last 30 Merges)](plots/04_dendrogram.png)

- **DBSCAN:** `min_samples = 14` (2 × the 7 features, a common rule of thumb) and `eps = 1.5099`, taken from the knee of the k-distance plot (the point farthest from the straight line joining the first and last points, with both axes scaled to 0–1). The k-distance plot shows, for every seed, the distance to its 14th nearest neighbour. The seed itself counts as the first neighbour, so this is the distance to the 13th *other* seed; DBSCAN counts `min_samples` in the same way (the seed itself is included).

![K-Distance Plot for DBSCAN](plots/05_dbscan_k_distance.png)

Result: `1` cluster (`208` seeds) and `2` noise points. A short sensitivity check (explanation only, not used to choose `eps`):

| eps | Clusters | Noise points |
|---|---|---|
| 0.80 | 2 | 180 |
| 1.00 | 3 | 74 |
| 1.20 | 1 | 19 |
| 1.40 | 1 | 4 |
| 1.51 | 1 | 2 |

---

## 8. Results and Evaluation

### Internal evaluation (no labels used)

| Model | Clusters | Noise points | Silhouette | Davies-Bouldin |
|---|---|---|---|---|
| **K-Means (k=3)** | 3 | 0 | **0.4007** | **0.9279** |
| Hierarchical (Ward, k=3) | 3 | 0 | 0.3926 | 0.9445 |
| DBSCAN | 1 | 2 | not available | not available |

Silhouette and Davies-Bouldin need at least 2 clusters, so they cannot be computed for DBSCAN's single cluster.

### External evaluation (true varieties used only now)

| Model | ARI | NMI |
|---|---|---|
| K-Means (k=3) | 0.7733 | 0.7279 |
| **Hierarchical (Ward, k=3)** | **0.7970** | **0.7498** |
| DBSCAN (noise counted as one extra group) | 0.0002 | 0.0183 |

For reference, K-Means with k = 2 gives ARI `0.4805` and NMI `0.5536`.

True variety (rows) versus cluster (columns):

| K-Means (k=3) | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---|---|---|
| Variety 1 | 6 | 2 | 62 |
| Variety 2 | 0 | 65 | 5 |
| Variety 3 | 66 | 0 | 4 |

| Hierarchical (Ward, k=3) | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---|---|---|
| Variety 1 | 64 | 4 | 2 |
| Variety 2 | 4 | 66 | 0 |
| Variety 3 | 5 | 0 | 65 |

| DBSCAN | Noise (-1) | Cluster 0 |
|---|---|---|
| Variety 1 | 0 | 70 |
| Variety 2 | 0 | 70 |
| Variety 3 | 2 | 68 |

![True Variety vs Cluster (Seed Counts)](plots/07_contingency_tables.png)

### Visual comparison with PCA
PCA (fitted on the scaled measurements only) reduces the 7 dimensions to 2. The first two components explain `71.9%` and `17.1%` of the variance (`89.0%` in total), so the picture is a fair summary. The last panel shows the true varieties and is for comparison only.

![PCA View of the Clusters and the True Varieties](plots/06_pca_cluster_comparison.png)

![Internal and External Metric Comparison](plots/08_metric_comparison.png)

### Observations
- **K-Means and Hierarchical (Ward)** give similar results. Hierarchical clustering matches the true varieties slightly better (ARI 0.7970 vs 0.7733), while K-Means scores slightly better on the internal metrics (Silhouette 0.4007 vs 0.3926).
- Both are far better than chance but not perfect. `17` of the 210 seeds are outside the majority variety of their cluster for K-Means and `15` for Hierarchical. In both cases every one of these seeds involves variety 1, so variety 1 is the group that overlaps with the other two (in the PCA plot it sits between varieties 2 and 3).
- **DBSCAN** joins the three varieties into one dense region with the rule-based `eps`. Smaller `eps` values give three clusters only by labelling 74 of the 210 seeds (about 35%) as noise (`eps` = 1.0), or two clusters with 180 noise points (`eps` = 0.8). Its ARI and NMI are close to 0.

---

## 9. Conclusion

1. **Hierarchical Clustering (Ward) matched the real varieties best** (ARI 0.7970, NMI 0.7498), closely followed by **K-Means** (ARI 0.7733, NMI 0.7279). Both found three groups of nearly equal size (about 70 seeds each, like the real varieties) from the seven measurements alone. Their ARI values differ by only 0.024, and they have 17 and 15 seeds outside the majority variety of their cluster (out of 210), so neither is clearly better.
2. **DBSCAN did not work well on this dataset.** With the `eps` chosen by our rule it sees one big dense group because the varieties overlap. This is a result of the data and the chosen settings, not a coding error; other `eps` values give different groupings but none gives a clean three-group split.
3. **Internal and external metrics tell different stories.** Silhouette and Davies-Bouldin prefer k = 2 over k = 3 (they reward clearly separated groups, and the varieties overlap, mainly variety 1 with the other two), yet the comparison with the true varieties shows k = 3 follows them much better (ARI 0.7733 for k = 3 vs 0.4805 for k = 2). Internal metrics are useful guides but do not always match the real structure.
4. **Limitations:**
   - Only 210 seeds are used.
   - k = 3 came from the dataset documentation rather than from the metrics alone.
   - No hyperparameter tuning was done on purpose.
   - The results come from one fixed random seed (`random_state=42`).
   - The strongly correlated size features mean the data effectively has fewer independent measurements than 7.
