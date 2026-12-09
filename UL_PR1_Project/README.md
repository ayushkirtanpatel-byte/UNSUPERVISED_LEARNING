# Mall Customer Segmentation — K-Means · Hierarchical · DBSCAN

**Red & White Skill Education · Unsupervised Learning · Practical Report 1 (PR 1)**

Segmenting 200 mall customers by **Annual Income** and **Spending Score** with three clustering algorithms, comparing them, and turning the segments into marketing actions.

## Dataset
* **Mall Customer Segmentation Data** — Kaggle: <https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python>
* `Mall_Customers.csv` — 200 rows × 5 columns (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`), no missing values, no duplicates. License: CC0 Public Domain.
* Preprocessing: drop `CustomerID`, rename columns to `Annual_Income` / `Spending_Score`, encode `Gender` (Female = 0, Male = 1), apply `StandardScaler` to Age, Annual_Income and Spending_Score. Primary clustering uses the 2-feature subset `Annual_Income` + `Spending_Score`.

## Algorithms
| Algorithm | Brief description | Key choice in this project |
|---|---|---|
| **K-Means** | Centroid-based. Assigns each customer to the nearest of *k* centroids and updates the centroids until they stop moving. | *k* = 5, chosen by Elbow method **and** Silhouette score (both agree) |
| **Agglomerative Hierarchical (Ward)** | Connectivity-based, bottom-up. Starts with every customer alone and repeatedly merges the two groups that increase within-cluster variance the least. | 5 clusters, from the longest gap in the dendrogram |
| **DBSCAN** | Density-based. Grows clusters from dense regions, labels sparse points as noise (−1), and needs no *k*. | `eps = 0.4`, `min_samples = 5` (from the 4-NN distance plot + grid search) |

## Key results
| Algorithm | Clusters | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|
| K-Means | 5 | 0 | 0.617 | 0.482 | 352.4 |
| Hierarchical (Ward) | 5 | 0 | 0.613 | 0.491 | 346.3 |
| DBSCAN (noise excluded) | 5 | 10 | 0.645 | 0.446 | 397.3 |

All three algorithms find **five customer segments**; K-Means and Hierarchical agree on 197 of 200 customers (Adjusted Rand Index 0.957). **Recommended for deployment: K-Means** (most interpretable, assigns every customer, can score new customers). Using all 4 features lowered the silhouette (0.375 vs 0.617), so Age and Gender are used to *describe* segments, not to form them.

| Segment | Customers | Marketing action |
|---|---|---|
| High Income, High Spenders | 37 | VIP loyalty rewards |
| Average Income, Average Spenders | 83 | Bundle offers + points-based loyalty |
| Low Income, High Spenders | 24 | Budget promotions, instalments, youth discounts |
| Low Income, Low Spenders | 23 | Low-cost coupons and free events |
| High Income, Low Spenders | 33 | Premium targeting + survey of why they shop elsewhere |

## Screenshots
| | |
|---|---|
| ![Histograms](screenshots/01_histograms_kde.png)<br>**Fig 1** — Distributions of Age, Annual Income and Spending Score with KDE | ![Pairplot](screenshots/02_pairplot.png)<br>**Fig 2** — Pairplot: five groups are visible in Income vs Spending |
| ![Heatmap](screenshots/03_correlation_heatmap.png)<br>**Fig 3** — Correlation heatmap (Age vs Spending ≈ −0.49; Income vs Spending ≈ 0) | ![Elbow](screenshots/04_elbow_method.png)<br>**Fig 4** — Elbow method: elbow at k = 5 |
| ![Silhouette](screenshots/05_silhouette_scores.png)<br>**Fig 5** — Silhouette score: best at k = 5 (0.617) | ![K-Means](screenshots/06_kmeans_clusters.png)<br>**Fig 6** — K-Means clusters with centroids (black X) |
| ![Dendrogram](screenshots/07_dendrogram.png)<br>**Fig 7** — Ward dendrogram with the optimal cut (5 clusters) | ![Hierarchical](screenshots/08_hierarchical_clusters.png)<br>**Fig 8** — Agglomerative hierarchical clusters |
| ![KM vs Hier](screenshots/09_kmeans_vs_hierarchical.png)<br>**Fig 9** — K-Means vs Hierarchical side by side (3 customers differ) | ![k-distance](screenshots/10_k_distance_plot.png)<br>**Fig 10** — 4-NN distance plot for DBSCAN `eps` (knee ≈ 0.44) |
| ![DBSCAN](screenshots/11_dbscan_clusters.png)<br>**Fig 11** — DBSCAN clusters; noise shown as black x | ![Comparison](screenshots/12_three_panel_comparison.png)<br>**Fig 12** — Three-panel comparison of all algorithms |
| ![2 vs 4 features](screenshots/13_two_vs_four_features.png)<br>**Fig 13** — Extension: silhouette with 2 vs 4 features | |



## Repository structure
```
├── UL_PR1.ipynb          # complete notebook (all 7 tasks, executed)
├── UL_PR1.html           # HTML export of the notebook
├── Mall_Customers.csv    # dataset
├── generate_dataset.py   # script that regenerates a Mall_Customers.csv of the same structure
├── requirements.txt
├── README.md
└── screenshots/          # key plots used in this README
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook UL_PR1.ipynb      # then Kernel > Restart & Run All
```

## Tools used
Python · pandas · NumPy · scikit-learn (KMeans, AgglomerativeClustering, DBSCAN, metrics) · SciPy (hierarchical linkage, dendrogram) · Matplotlib · Seaborn · Jupyter Notebook · Git & GitHub

## Video
🎥 https://drive.google.com/file/d/1nI2PsOboZfmzeqyPKPsGk5MAk-hN_AqB/view?usp=sharing