# 💳 Credit Card Customer Segmentation — Unsupervised Learning

**Red & White Skill Education · Practical Exam · Unsupervised Learning · Set C**

Segmenting ~8,950 credit-card holders of an Indian private bank into behavioural personas with **K-Means**, **Agglomerative Hierarchical Clustering** and **DBSCAN**, so Relationship Managers can offer the right product to the right customer.



## 📁 Dataset
* Kaggle: [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) — `CC_GENERAL.csv`, 8,950 rows × 18 columns.
* ⚠️ The `CC_GENERAL.csv` in this repo is a **schema-identical synthetic replica** (same columns, ranges, missing values, skew and outliers), produced by `generate_dataset.py`, because the original could not be downloaded. To use the real data, overwrite `CC_GENERAL.csv` with the Kaggle file and re-run the notebook.

## 🗂️ Repository content
| File | Purpose |
|---|---|
| `CreditCardSegmentation_UnsupervisedLearning.ipynb` | fully executed notebook (Steps 1–7) |
| `CreditCardSegmentation_UnsupervisedLearning.html` | HTML export of the executed notebook |
| `cc_scaler.pkl` | saved `StandardScaler` |
| `cc_segmentation_model.pkl` | saved best model (K-Means, k = 6) |
| `cc_pipeline_meta.pkl` | imputation medians, cap thresholds, log-columns, persona & action per cluster (used by `predict_segment()`) |
| `summary_report.md` | ~430-word report |
| `requirements.txt` | libraries |
| `generate_dataset.py`, `CC_GENERAL.csv` | data |
| `images/` | screenshots used below |

## ⚙️ How to run
```bash
git clone https://github.com/<your-username>/creditcard-segmentation-unsupervised-learning.git
cd creditcard-segmentation-unsupervised-learning
pip install -r requirements.txt
jupyter notebook CreditCardSegmentation_UnsupervisedLearning.ipynb   # Run All
```
Score a new cardholder (after running the notebook once, or using the saved `.pkl` files):
```python
result = predict_segment({...17 raw columns of CC_GENERAL.csv...})   # → {'cluster': 3, 'persona': 'Premium Spenders', 'recommended_action': ...}
```

## 🔬 Method in short
1. **EDA** — missing values (median imputation), duplicates, log-scale histograms, correlation heatmap, Pareto (27 % of customers → 80 % of purchases).
2. **Feature engineering** — `Monthly_Avg_Purchase`, `Monthly_Avg_Cash_Advance`, `Limit_Usage`, `Payment_to_Minpayment_Ratio`; IQR winsorisation (`Q3 + 3·IQR`); `log1p`; `StandardScaler`; PCA (12 comps = 95 %).
3. **K-Means** — elbow + silhouette → k = 6. **Hierarchical** — Ward dendrogram cut at ≈ 91 → 6 clusters; Ward vs Complete vs Average. **DBSCAN** — k-NN distance plot (ε ≈ 2.52) and eps × min_samples grid → ε = 2.0, min_samples = 10.
4. **Evaluation** — Silhouette, Davies-Bouldin, Calinski-Harabasz, K-Means stability over 5 seeds.

## 📊 Results
| Algorithm | Hyper-parameters | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Noise % |
|---|---|---|---|---|---|---|
| **K-Means** | k = 6, k-means++, n_init = 20 | 6 | **0.231** | 1.521 | **2,193** | 0 |
| Agglomerative | Ward, n = 6 | 6 | 0.199 | 1.827 | 1,900 | 0 |
| DBSCAN | eps = 2.0, min_samples = 10 | 7 (3 meaningful) | 0.077 | **1.147** | 607 | 12.5 |

K-Means is the deployed model (best overall rank, stable: silhouette 0.2312 ± 0.0000 over 5 seeds, can `predict` new customers).

## 🧑‍💼 Cardholder personas (K-Means) & actions
| Persona | Share | Description | Action |
|---|---|---|---|
| Premium Spenders | 10.4 % | highest limit & spend, 49 % of purchase volume | upgrade to super-premium card |
| Premium Revolvers | 11.7 % | high balance + limit, cash advance, rarely full payers | balance-transfer EMI plan |
| Cash-Advance Reliant | 13.1 % | no purchases, lives on cash advances | cheaper personal-loan product + risk monitoring |
| Instalment (EMI) Shoppers | 24.5 % | moderate spend, mostly instalments | pre-approved no-cost-EMI offers |
| Transactors | 26.7 % | frequent spend, 62 % pay in full | cash-back / reward boosters |
| Dormant Cardholders | 13.6 % | card barely used | reactivation offer, fee waiver |

## 🖼️ Screenshots
| | |
|---|---|
| ![elbow](images/11_kmeans_elbow_silhouette.png) | ![3d](images/14_kmeans_3d.png) |
| ![dendrogram](images/15_dendrogram.png) | ![knn](images/20_dbscan_knn_distance.png) |
| ![grid](images/21_dbscan_grid_heatmap.png) | ![metrics](images/24_metrics_comparison.png) |
| ![pareto](images/05_pareto_curve.png) | ![corr](images/03_correlation_heatmap.png) |

## 🎥 Video
- 
https://drive.google.com/file/d/115JmrX79_Cr88UwIx6Cy1HeUbsun_2w3/view?usp=sharing