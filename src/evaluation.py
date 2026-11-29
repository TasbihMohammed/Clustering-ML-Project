"""Evaluation helpers for the clustering project.

Used by notebooks/06_evaluation.ipynb.
Labels convention: one column `Cluster`, same row order as model_ready.csv, DBSCAN noise = -1.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

METHODS = ["kmeans", "hierarchical", "dbscan", "gmm"]
NAMES = {
    "kmeans": "K-Means (k=2)",
    "hierarchical": "Hierarchical (average, k=3)",
    "dbscan": "DBSCAN (PCA-8D)",
    "gmm": "GMM (diag, k=3)",
}


def load_data(root):
    root = Path(root)
    X = pd.read_csv(root / "data/processed/model_ready.csv")
    df = pd.read_csv(root / "data/processed/clean_data.csv")
    labels = {m: pd.read_csv(root / f"data/processed/labels_{m}.csv")["Cluster"].to_numpy() for m in METHODS}
    for m, l in labels.items():
        assert len(l) == len(X) == len(df), f"Row mismatch for {m}"
    return X, df, labels


def internal_metrics(X, labels, extra=None):
    """Silhouette / Davies-Bouldin / Calinski-Harabasz (noise excluded) + structure info."""
    X = np.asarray(X)
    all_labels = dict(labels)
    if extra:
        all_labels.update(extra)
    rows = []
    for name, lab in all_labels.items():
        lab = np.asarray(lab)
        keep = lab != -1
        sizes = pd.Series(lab[keep]).value_counts()
        n_cl = len(sizes)
        row = {
            "method": NAMES.get(name, name),
            "n_clusters": n_cl,
            "noise_%": round(100 * (~keep).mean(), 1),
            "smallest_cluster": int(sizes.min()),
            "largest_cluster": int(sizes.max()),
        }
        if n_cl > 1:
            row["silhouette"] = silhouette_score(X[keep], lab[keep])
            row["davies_bouldin"] = davies_bouldin_score(X[keep], lab[keep])
            row["calinski_harabasz"] = calinski_harabasz_score(X[keep], lab[keep])
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def agreement_matrix(labels):
    ms = list(labels)
    return pd.DataFrame(
        [[adjusted_rand_score(labels[a], labels[b]) for b in ms] for a in ms],
        index=[NAMES[m] for m in ms],
        columns=[NAMES[m] for m in ms],
    )


def pca_2d(X, random_state=42):
    pca = PCA(n_components=2, random_state=random_state)
    return pca.fit_transform(np.asarray(X)), pca.explained_variance_ratio_


def profile(df, labels, cols):
    tmp = df.copy()
    tmp["Cluster"] = labels
    out = tmp.groupby("Cluster")[cols].mean().round(1)
    out.insert(0, "size", tmp["Cluster"].value_counts().sort_index())
    out.insert(1, "size_%", (100 * out["size"] / len(tmp)).round(1))
    return out


def bootstrap_stability(X, fit_predict, n_runs=30, frac=0.8, seed=42):
    """Mean/std ARI between a full-data fit and fits on random 80% subsamples
    (compared on the shared points). Higher = more stable segmentation."""
    X = np.asarray(X)
    rng = np.random.RandomState(seed)
    ref = fit_predict(X)
    scores = []
    for _ in range(n_runs):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        lab = fit_predict(X[idx])
        scores.append(adjusted_rand_score(ref[idx], lab))
    return float(np.mean(scores)), float(np.std(scores))
