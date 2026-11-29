"""Plotting helpers shared by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


def plot_clusters_pca(X, labels, title="Clusters (PCA 2D)", random_state=42):
    """Scatter plot of the clusters on the first two principal components.

    DBSCAN noise points (label -1) are drawn in light gray.
    """
    labels = np.asarray(labels)
    pca = PCA(n_components=2, random_state=random_state)
    pcs = pca.fit_transform(np.asarray(X))
    df_plot = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "Cluster": labels})

    plt.figure(figsize=(8, 6))
    clusters = sorted(c for c in set(labels) if c != -1)
    palette = dict(zip(clusters, sns.color_palette("tab10", max(len(clusters), 1))))
    if -1 in labels:
        noise = df_plot[df_plot["Cluster"] == -1]
        plt.scatter(noise["PC1"], noise["PC2"], s=10, color="lightgray", label="Noise")
    for c in clusters:
        sub = df_plot[df_plot["Cluster"] == c]
        plt.scatter(sub["PC1"], sub["PC2"], s=12, alpha=0.7, color=palette[c],
                    label=f"Cluster {c} (n={len(sub)})")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
