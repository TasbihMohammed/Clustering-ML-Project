# Customer Personality Analysis: Clustering - Final Report

## 1. Project overview
**Goal:** segment the customers of a retail company into groups based on demographics and purchasing behaviour, so that marketing can target each group differently.

**Data:** the Kaggle *Customer Personality Analysis* dataset (`marketing_campaign.csv`, 2,240 customers, 29 columns). After cleaning, 2,044 customers remain and 12 scaled features are used for modelling (`model_ready.csv`).

**Methods:** K-Means, Hierarchical (agglomerative) clustering, DBSCAN and Gaussian Mixture Models (GMM), compared with internal validation metrics, visual inspection, agreement between methods, stability analysis and business profiling.

**Team:** Basma Ali (lead / integration), A'laa Ahmed (EDA), Tasbeeh Mohammed (preprocessing + repo), Habiba Ragab (K-Means), Lamis Mohammed (Hierarchical), Haneen Mohammed (DBSCAN + GMM), Alzahraa Mohammed (evaluation + report).

## 2. Data preparation
Steps (see `data/processed/preprocessing_log.txt`; code in `src/preprocessing.py`):
- Dropped constant columns (`Z_CostContact`, `Z_Revenue`).
- Removed 182 duplicate customers (identical in every column except ID), 4 rows with invalid `Marital_Status` (Absurd / YOLO), 3 rows with impossible age (> 100), 1 income outlier (> 200,000) and 6 customers with zero purchases.
- Imputed 24 missing `Income` values with the median income of the same education level.
- Engineered features: `Age`, `Customer_Tenure_Days`, `Total_Children`, `Living_With_Partner`, `Education_Level`, `Total_Spent`, `Total_Purchases`, `Total_Accepted_Cmp`.
- Applied `log1p` to the right-skewed columns `Total_Spent` and `NumDealsPurchases`, then standardised the 12 modelling features: Age, Income, Education_Level, Living_With_Partner, Total_Children, Recency, Customer_Tenure_Days, Total_Spent, Total_Purchases, NumDealsPurchases, NumWebVisitsMonth, Total_Accepted_Cmp.

Main EDA findings (`notebooks/01_eda.ipynb`, figures in `reports/figures/eda_*.png`): income and total spending are strongly and positively correlated (about 0.80); spending is negatively correlated with the number of children (about -0.51) and with monthly web visits (about -0.50). On the modelling features, `Total_Spent` and `Total_Purchases` are correlated at about 0.90. 8 principal components are needed to keep 90% of the variance, so the features overlap but cannot be reduced to 2 or 3 dimensions without losing information.

## 3. Models and parameter choices
| Model | Setting chosen | Reason |
|---|---|---|
| K-Means | k = 2, 12 features | Highest silhouette (0.208) and sharpest elbow. Removing `Total_Purchases` lowered the silhouette to 0.187, so all 12 features were kept. |
| Hierarchical | **Ward linkage, k = 3** | Average linkage had the best silhouette (0.333 at k=3) but produced clusters of 5, 2 and 2,037 customers (Calinski-Harabasz about 12), so it was rejected. Ward gives balanced clusters (494 / 820 / 730). |
| DBSCAN | PCA with 8 components, eps = 1.776, min_samples = 10 | Best silhouette among configurations with 2-10 clusters and at most 15% noise. |
| GMM | 3 components, diagonal covariance | Chosen manually: the lowest BIC (9 components) produced tiny unstable clusters, while 3 components give balanced, interpretable groups. |

## 4. Evaluation
Evaluation is done in `notebooks/06_evaluation.ipynb` (helpers in `src/evaluation.py`); the numbers are also saved in `reports/evaluation_summary.csv`. DBSCAN noise points are excluded from the metrics.

### 4.1 Internal metrics
| Model | Clusters | Noise | Smallest / largest cluster | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|---|
| K-Means (k=2) | 2 | 0% | 942 / 1,102 | 0.208 | 1.80 | 595 |
| Hierarchical (Ward, k=3) | 3 | 0% | 494 / 820 | 0.148 | 2.04 | 426 |
| DBSCAN | 2 | 11.1% | 604 / 1,213 | 0.108 | 2.92 | 181 |
| GMM (diag, k=3) | 3 | 0% | 472 / 793 | 0.159 | 2.02 | 439 |
| *Hierarchical (average, k=3) - rejected* | 3 | 0% | **2** / 2,037 | 0.333 | 1.03 | 12 |

(Figure: `eval_metrics_comparison.png`. The DBSCAN silhouette is computed on the 12 scaled features; the 0.119 reported in its notebook was computed in the 8-D PCA space used to select its parameters.)

**Key points**
- The rejected average-linkage model has the best silhouette and Davies-Bouldin only because it put 2,037 customers in one cluster and isolated 5 and 2 outliers in the others. Its Calinski-Harabasz score (12) shows the real structure is poor. This is the reason silhouette alone was not used to choose a model.
- Among the valid models, K-Means (k=2) scores best on all three metrics, followed by GMM, Ward and then DBSCAN. K-Means has fewer clusters, which makes its scores easier to obtain; GMM and Ward are the fair comparison for 3 segments, and they score almost the same.
- All silhouettes are below 0.25, which means clusters overlap: customers form a continuum rather than sharply separated groups.

### 4.2 Visual check
The PCA plot (`eval_pca_all_methods.png`; PC1 and PC2 explain 43.5% of the variance) shows K-Means, Ward and GMM splitting the customers along the income/spending direction (PC1), while DBSCAN's two clusters do not follow that direction and are mixed together, with its noise points concentrated on the high-PC1 side.

### 4.3 Agreement between methods (Adjusted Rand Index)
- Ward and GMM agree strongly (ARI = 0.70): both find budget, mid-income and high-income segments.
- K-Means agrees moderately with GMM (0.41) and Ward (0.42): its low-value cluster matches the budget segments, and its high-value cluster is split by the 3-cluster models into mid-income and high-income customers.
- DBSCAN has almost no agreement with the other methods (ARI about 0.02), consistent with it splitting customers by household status (`eval_ari_heatmap.png`).

### 4.4 Stability
Each model was refit on 30 random 80% subsamples and compared with the full-data solution (ARI):
| Model | Mean ARI | Std |
|---|---|---|
| K-Means (k=2) | 0.987 | 0.009 |
| K-Means (k=3) | 0.978 | 0.013 |
| Hierarchical (Ward, k=3) | 0.675 | 0.067 |
| GMM (diag, k=3) | 0.942 | 0.177 |

K-Means is very stable. GMM is stable on average, but the large spread shows that in some subsamples it converges to a different solution. Ward is the least stable on average, which is expected because hierarchical merges depend on the exact set of points. Segment boundaries of the 3-cluster models should therefore not be treated as fixed.

## 5. Customer segments
**K-Means (k=2)**
| Segment | Size | Income | Total spent | Purchases | Children | Campaigns accepted |
|---|---|---|---|---|---|---|
| Low-value | 1,102 (54%) | 36.8k | 158 | 7.1 | 1.3 | 0.2 |
| High-value | 942 (46%) | 69.8k | 1,134 | 18.9 | 0.6 | 0.8 |

**GMM (3 components), recommended for marketing use**
| Segment | Size | Income | Total spent | Purchases | Children | Web visits / month | Deals purchases | Campaigns accepted |
|---|---|---|---|---|---|---|---|---|
| 0. Budget customers | 793 (39%) | 32.7k | 66 | 5.1 | 1.3 | 6.5 | 1.9 | 0.2 |
| 1. Mid-income family shoppers | 779 (38%) | 58.3k | 723 | 16.4 | 1.2 | 5.6 | 3.6 | 0.4 |
| 2. High-income big spenders | 472 (23%) | 74.1k | 1,328 | 18.8 | 0.0 | 2.8 | 1.0 | 1.0 |

The Ward hierarchical segments tell the same story: 494 high-income customers (income 76.1k, spending 1,348, almost no children), 820 budget customers (33.4k, spending 88) and 730 mid-income family shoppers (56.6k, spending 691). Age (about 42 to 49) and recency (about 49 days) are almost the same across segments, so they do not distinguish customers.

Suggested actions:
- **Budget customers:** many website visits but very low spending; use low-cost promotions and bundles to raise basket size.
- **Mid-income family shoppers:** the most deal-driven group (highest deal purchases), so discounts and family offers are effective.
- **High-income big spenders:** highest campaign acceptance and no children; target with premium products and loyalty programmes rather than discounts.

DBSCAN's two clusters differ almost only in `Living_With_Partner`, so they are not used for segmentation. Its 227 noise customers are a useful list of atypical (often very high-value) customers to review separately.

## 6. Conclusion and recommendation
- **Final segmentation:** GMM with 3 segments, because it gives balanced, interpretable groups that map to clear marketing actions, and Ward clustering independently confirms the same three segments (ARI 0.70). K-Means (k=2) is the more stable and better-scoring option and is the right choice if only a simple high-value / low-value split is needed.
- **Not recommended:** DBSCAN (clusters reflect household status) and Hierarchical with average linkage (degenerate clusters).
- The low silhouette scores mean the segments should be treated as practical groupings on a continuum, not as natural categories.

## 7. Limitations and next steps
- Silhouette scores are low for every model; richer features (for example spending share per product category) might separate customers better.
- `Total_Spent`, `Total_Purchases` and `Income` are strongly correlated and dominate the distance calculation; a PCA-based or weighted version could be tested.
- The GMM number of components (3) was chosen manually for interpretability, not by BIC.
- Duplicates were removed before the `Alone` -> `Single` merge in the marital status, so one pair of customers that became identical after that step remains in the data. This has no visible effect on the results.

## 8. Reproducibility
```bash
pip install -r requirements.txt
python -m src.preprocessing   # raw data -> data/processed/clean_data.csv, model_ready.csv
python -m src.clustering      # re-fits the 4 final models -> data/processed/labels_*.csv
```
Then run `notebooks/06_evaluation.ipynb` to regenerate `reports/evaluation_summary.csv` and `reports/figures/eval_*.png`. All models use `random_state=42`; the saved labels were verified to be reproducible from the saved parameters.
