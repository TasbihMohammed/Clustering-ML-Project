# Customer Personality Analysis - Customer Segmentation with Clustering

Segmenting retail customers into groups by demographics and purchasing behaviour using four clustering algorithms (K-Means, Hierarchical, DBSCAN, GMM), then comparing them and profiling the resulting segments for marketing use.

## Key results

| Model | Clusters | Silhouette | Calinski-Harabasz | Verdict |
|---|---|---|---|---|
| K-Means (k=2) | 2 | 0.208 | 595 | Best score among valid models, very stable, coarse |
| Hierarchical (Ward, k=3) | 3 | 0.148 | 426 | Balanced, confirms the GMM segments |
| DBSCAN (PCA-8D) | 2 (+11% noise) | 0.108 | 181 | Splits on household status; useful mainly for outliers |
| **GMM (diag, k=3)** | 3 | 0.159 | 439 | **Recommended:** balanced and interpretable |

**Recommended segments (GMM):** Budget customers (39%), Mid-income family shoppers (38%) and High-income big spenders (23%). Silhouette scores are low for all models, so customers form a continuum rather than sharply separated groups. Full discussion in [`reports/final_report.md`](reports/final_report.md).

## Dataset
Customer Personality Analysis (Kaggle): 2,240 customers and 29 columns (demographics, product spending, purchase channels, campaign responses). The raw file is **tab separated**. After cleaning, 2,044 customers and 12 scaled features are used for modelling.

## Repository structure
```
Clustering-ML-Project/
├── data/
│   ├── raw/marketing_campaign.csv        # original data
│   └── processed/
│       ├── clean_data.csv                # cleaned data + engineered features (readable values)
│       ├── model_ready.csv               # scaled 12-feature matrix used by the algorithms
│       ├── labels_{kmeans,hierarchical,dbscan,gmm}.csv   # one column `Cluster`, DBSCAN noise = -1
│       └── preprocessing_log.txt         # what was removed / imputed
├── notebooks/
│   ├── 01_eda.ipynb                      # exploratory data analysis
│   ├── 02_preprocessing.ipynb            # cleaning, feature engineering, scaling
│   ├── 03_kmeans.ipynb                   # K-Means (elbow, silhouette)
│   ├── 04_hierarchical.ipynb             # dendrograms, linkage comparison
│   ├── 05_dbscan.ipynb                   # DBSCAN + GMM
│   └── 06_evaluation.ipynb               # model comparison, stability, profiling
├── src/
│   ├── preprocessing.py                  # python -m src.preprocessing
│   ├── clustering.py                     # python -m src.clustering (final models)
│   ├── evaluation.py                     # metrics, agreement, stability helpers
│   └── visualization.py                  # PCA cluster plot
├── reports/
│   ├── final_report.md                   # final report
│   ├── evaluation_summary.csv            # metrics table
│   └── figures/                          # eda_*.png, preprocessing_*.png, eval_*.png
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/TasbihMohammed/Clustering-ML-Project.git
cd Clustering-ML-Project
pip install -r requirements.txt

python -m src.preprocessing   # raw data -> clean_data.csv, model_ready.csv
python -m src.clustering      # fits the 4 final models -> labels_*.csv
jupyter notebook              # open the notebooks in order (01 -> 06)
```
Run all commands from the project root. The notebooks read the files in `data/processed/`, so they can also be opened directly without re-running the scripts.

## Pipeline
1. **Preprocessing:** removes duplicates, invalid categories and outliers; imputes missing income; engineers `Age`, `Total_Children`, `Living_With_Partner`, `Total_Spent`, `Total_Purchases`, etc.; applies `log1p` to skewed columns and standardises.
2. **Modelling:** K-Means (k chosen by elbow + silhouette), Hierarchical (linkage and k compared; Ward, k=3), DBSCAN (eps chosen by k-distance plot and grid search on a PCA space), GMM (components compared by AIC/BIC, silhouette and cluster size).
3. **Evaluation:** silhouette, Davies-Bouldin, Calinski-Harabasz, PCA plots, Adjusted Rand Index between methods, bootstrap stability and business profiling.

## Team
| Member | Role |
|---|---|
| Basma Ali | Lead / Integrator |
| A'laa Ahmed | EDA |
| Tasbeeh Mohammed | Preprocessing + Repo |
| Habiba Ragab | K-Means |
| Lamis Mohammed | Hierarchical Clustering |
| Haneen Mohammed | DBSCAN + GMM |
| Alzahraa Mohammed | Evaluation + Report |
