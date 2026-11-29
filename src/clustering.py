"""Final clustering models of the project.

Usage (from the project root):
    python -m src.clustering

Re-fits the four final models on data/processed/model_ready.csv and rewrites
data/processed/labels_{kmeans,hierarchical,dbscan,gmm}.csv
(one column `Cluster`, same row order as model_ready.csv, DBSCAN noise = -1).
The parameters below are the ones selected in notebooks 03, 04 and 05.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

RANDOM_STATE = 42
PROCESSED = Path("data/processed")


def fit_kmeans(X, k=2):
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)


def fit_hierarchical(X, k=3, linkage="ward"):
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)


def fit_dbscan(X, eps=1.776, min_samples=10, pca_variance=0.90):
    """DBSCAN on the PCA space that keeps 90% of the variance (8 components)."""
    X_pca = PCA(n_components=pca_variance, random_state=RANDOM_STATE).fit_transform(np.asarray(X))
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_pca)


def fit_gmm(X, n_components=3, covariance_type="diag"):
    gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                          n_init=10, random_state=RANDOM_STATE)
    return gmm.fit(X).predict(X)


def run(processed_dir=PROCESSED):
    processed_dir = Path(processed_dir)
    X = pd.read_csv(processed_dir / "model_ready.csv")
    models = {
        "kmeans": fit_kmeans,
        "hierarchical": fit_hierarchical,
        "dbscan": fit_dbscan,
        "gmm": fit_gmm,
    }
    for name, fit in models.items():
        labels = fit(X)
        assert len(labels) == len(X)
        pd.DataFrame({"Cluster": labels}).to_csv(processed_dir / f"labels_{name}.csv", index=False)
        print(f"{name:13s}", dict(sorted(pd.Series(labels).value_counts().items())))


if __name__ == "__main__":
    run()
