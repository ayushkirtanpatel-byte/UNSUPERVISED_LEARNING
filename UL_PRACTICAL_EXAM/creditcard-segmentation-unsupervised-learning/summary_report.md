# Summary Report — Credit Card Customer Segmentation (Unsupervised Learning, Set C)

**Business problem & data.** The credit-cards division of a large Indian private bank wants to replace one-size-fits-all upgrades, rewards and limit revisions with behavioural segments so Relationship Managers can offer the right product to the right customer. The dataset (`CC_GENERAL.csv`) holds 8,950 cardholders × 18 columns (balance, purchases, cash advance, limit, payments, tenure, frequencies…). `CUST_ID` was dropped; 1 missing `CREDIT_LIMIT` and 313 missing `MINIMUM_PAYMENTS` were imputed with the median; no duplicates were found. *(The file in this repo is a schema-identical synthetic replica of the Kaggle dataset — see README.)*

**Feature engineering & preprocessing.** Four behavioural features were added: `Monthly_Avg_Purchase`, `Monthly_Avg_Cash_Advance`, `Limit_Usage` and `Payment_to_Minpayment_Ratio`. Money columns are extremely right-skewed, so extreme outliers were winsorised at `Q3 + 3·IQR` (no rows dropped), monetary columns were `log1p`-transformed (skewness fell for all 12), and all 21 features were standardised, because K-Means, Ward and DBSCAN are distance-based. PCA showed 12 components keep 95 % of the variance; clustering on PCA data gave almost identical K-Means results (ARI 0.99).

**Algorithm performance.** K-Means (k = 6, chosen from the elbow curve and silhouette) scored best overall: silhouette 0.231, Davies-Bouldin 1.52, Calinski-Harabasz 2,193, and was perfectly stable over five random seeds (ARI ≥ 0.996). Agglomerative-Ward (6 clusters) reached 0.199 / 1.83 / 1,900 and agreed with K-Means on 84 % of customers; complete and average linkage produced degenerate, one-giant-cluster solutions. DBSCAN (ε = 2.0, min_samples = 10) found three dense segments but a poor silhouette (0.077) and labelled 12.5 % of customers as noise. This matched business intuition: K-Means gives six balanced, easily nameable personas, while DBSCAN's value is outlier detection — its noise customers generate 27 % of purchases and need manual RM / credit-risk review.

**Cardholder segments (K-Means).**
- **Premium Spenders (10 %)** — highest limit and spend; 49 % of all purchase volume.
- **Premium Revolvers (12 %)** — high balance and limit, cash advance, rarely pay in full; the interest-income engine.
- **Cash-Advance Reliant (13 %)** — no purchases, use the card as a loan; 55 % of cash-advance volume.
- **Instalment (EMI) Shoppers (25 %)** — moderate spend, mostly on instalments, revolving balances.
- **Transactors (27 %)** — frequent spend, 62 % pay in full, low balance.
- **Dormant Cardholders (14 %)** — card barely used, small limit.

**Next steps.** (1) Enrich with income, bureau score, delinquency history, merchant categories and monthly time series. (2) Semi-supervised refinement using RM feedback and campaign response to correct borderline customers. (3) Real-time scoring API wrapping `predict_segment()` (scaler + model + metadata are already saved) with monthly re-training and drift monitoring, and a separate risk alert for DBSCAN-style outliers.
