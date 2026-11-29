# Customer Personality Analysis: Clustering - Final Report

## 1. Project overview
**Goal:** segment customers of a retail company into groups based on demographics and purchasing behaviour, so that marketing can target each group differently.

**Data:** `marketing_campaign.csv` (2,240 customers, 29 columns). After cleaning, 2,044 customers remain; 12 scaled features are used for modelling (`model_ready.csv`).

**Team:** Basma Ali (lead / integration), A'laa Ahmed (EDA), Tasbeeh Mohammed (preprocessing + repo), Habiba Ragab (K-Means), Lamis Mohammed (Hierarchical), Haneen Mohammed (DBSCAN + GMM), Alzahraa Mohammed (evaluation + report).

## 2. Data preparation
Steps (see `data/processed/preprocessing_log.txt`):
- Dropped constant columns (`Z_CostContact`, `Z_Revenue`).
- Removed 182 duplicate customers, 4 rows with invalid `Marital_Status` (Absurd / YOLO), 3 rows with impossible age (> 100), 1 income outlier (> 200,000) and 6 customers with zero purchases.
- Imputed 24 missing `Income` values with the median per education level.
- Engineered features: `Age`, `Customer_Tenure_Days`, `Total_Children`, `Living_With_Partner`, `Education_Level`, `Total_Spent`, `Total_Purchases`, `Total_Accepted_Cmp`.
- Standardised the 12 modelling features: Age, Income, Education_Level, Living_With_Partner, Total_Children, Recency, Customer_Tenure_Days, Total_Spent, Total_Purchases, NumDealsPurchases, NumWebVisitsMonth, Total_Accepted_Cmp.

Main EDA findings (figures in `reports/figures/eda_*.png`): spending is strongly linked to income and inversely linked to the number of children; `Total_Spent` and `Total_Purchases` are highly correlated (about 0.90), and 8 principal components are needed to keep 90% of the variance, so the features overlap but are not redundant enough to reduce to 2-3 dimensions.

## 3. Models and parameter choices
| Model | Setting chosen | Reason |
|---|---|---|
| K-Means | k = 2, 12 features | Highest silhouette (0.208) and sharpest elbow. Removing `Total_Purchases` lowered the silhouette to 0.187, so all 12 features were kept. |
| Hierarchical | Average linkage, k = 3 | Chosen from dendrograms and a silhouette grid over linkage and k. |
| DBSCAN | PCA with 8 components, eps = 1.776, min_samples = 10 | Best silhouette among configurations with 2-10 clusters and at most 15% noise. |
| GMM | 3 components, diagonal covariance | Chosen manually: lowest BIC (9 components) produced tiny unstable clusters, while 3 components give balanced, interpretable groups. |

## 4. Evaluation
Evaluation was done in `notebooks/06_evaluation.ipynb` (helpers in `src/evaluation.py`); numbers are also saved in `reports/evaluation_summary.csv`. DBSCAN noise points are excluded from the metrics.

### 4.1 Internal metrics
| Model | Clusters | Noise | Smallest / largest cluster | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|---|
| K-Means (k=2) | 2 | 0% | 942 / 1,102 | 0.208 | 1.80 | 595 |
| Hierarchical (average, k=3) | 3 | 0% | **2** / 2,037 | 0.333 | 1.03 | 12 |
| DBSCAN | 2 | 11.1% | 604 / 1,213 | 0.108 | 2.92 | 181 |
| GMM (diag, k=3) | 3 | 0% | 472 / 793 | 0.159 | 2.02 | 439 |
| *Hierarchical (Ward, k=3), supplementary* | 3 | 0% | 494 / 820 | 0.148 | 2.04 | 426 |

(Figure: `eval_metrics_comparison.png`. The DBSCAN silhouette here is computed on the 12 scaled features; the 0.119 reported in its notebook was computed in the 8-D PCA space used to select its parameters.)

**Key points**
- The Hierarchical model has the best silhouette and Davies-Bouldin only because average linkage put 2,037 customers in one cluster and isolated 5 and 2 outlier customers in the others. Its Calinski-Harabasz score (12) shows the real structure is poor. It is not a usable segmentation. A Ward (k=3) run, added only for comparison, gives balanced clusters with scores close to GMM.
- Among valid models, K-Means (k=2) scores best on all three metrics, followed by GMM and then DBSCAN.
- All silhouettes are below 0.25, which means clusters overlap: customers form a continuum rather than sharply separated groups.

### 4.2 Visual check
The PCA plot (`eval_pca_all_methods.png`, PC1 and PC2 explain 43.5% of the variance) shows K-Means and GMM splitting the cloud along the income/spending direction (PC1), while DBSCAN's two clusters do not follow that direction, and the hierarchical result is a single cloud plus 7 isolated outlier points.

### 4.3 Agreement between methods
K-Means and GMM agree moderately (ARI = 0.41): GMM's cluster 0 almost exactly matches K-Means' low-value cluster (792 of 1,102 customers), and GMM splits K-Means' high-value group into mid-income and high-income customers. The Hierarchical and DBSCAN labels have no agreement with any other method (ARI around 0), consistent with the problems described above (`eval_ari_heatmap.png`).

### 4.4 Stability
Each model was refit on 30 random 80% subsamples and compared with the full-data solution (ARI):
| Model | Mean ARI | Std |
|---|---|---|
| K-Means (k=2) | 0.987 | 0.009 |
| K-Means (k=3) | 0.978 | 0.013 |
| GMM (diag, k=3) | 0.942 | 0.177 |

K-Means is very stable. GMM is stable on average, but the large spread shows that in some subsamples it converges to a different solution, so its segment boundaries should not be treated as fixed.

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

Age (42 to 48) and recency (about 49 days) are almost the same across segments, so they do not distinguish customers.

Suggested actions:
- **Budget customers:** many website visits but very low spending; use low-cost promotions and bundles to raise basket size.
- **Mid-income family shoppers:** the most deal-driven group (highest deal purchases), so discounts and family offers are effective.
- **High-income big spenders:** highest campaign acceptance and no children; target with premium products and loyalty programmes rather than discounts.

DBSCAN's two clusters differ almost only in `Living_With_Partner`, so they are not used for segmentation. Its 227 noise customers are a useful list of atypical (often very high-value) customers to review separately.

## 6. Conclusion and recommendation
- **Final segmentation:** GMM with 3 segments, because it gives balanced, interpretable groups that map to clear marketing actions. K-Means (k=2) is the more stable and better-scoring option, and is the right choice if only a simple high-value / low-value split is needed.
- **Not recommended:** Hierarchical (average, k=3) and DBSCAN, for the reasons above.
- The low silhouette scores mean segments should be treated as practical groupings on a continuum, not natural categories.

## 7. Limitations and next steps
- The K-Means and GMM silhouettes are low; richer features (for example spending share per product category) might separate customers better.
- `Total_Spent`, `Total_Purchases` and `Income` are strongly correlated and dominate the distance calculation; a PCA-based or weighted version could be tested.
- The hierarchical labels should be regenerated with Ward linkage (k=3) if a usable hierarchical result is required.
- Repository note: `src/visualization.py` is empty and the actual file is named `visualization. py` (with a space), so the notebooks fall back to local plotting code.

## 8. Reproducibility
```bash
pip install -r requirements.txt
python -m src.preprocessing
# run notebooks 01 to 06 in order; 06_evaluation.ipynb regenerates reports/evaluation_summary.csv and eval_*.png
```
