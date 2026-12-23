"""Dimensionality reduction, agglomerative clustering and cluster diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA


def reduce_and_cluster(X: np.ndarray, n_components: int, n_clusters: int, method: str = "ward"):
    """PCA to ``n_components`` then agglomerative clustering on the reduced frames.

    Returns ``(X_reduced, labels, pca)``.
    """
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)
    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage=method).fit_predict(X_reduced)
    return X_reduced, labels, pca


def cumulative_variance(X: np.ndarray) -> np.ndarray:
    """Cumulative explained variance ratio of a full PCA, used to pick ``n_components``."""
    pca = PCA().fit(X)
    return np.cumsum(pca.explained_variance_ratio_)


def linkage_matrix(X: np.ndarray, method: str = "ward") -> np.ndarray:
    """Hierarchical linkage used for the dendrogram that confirms the number of clusters."""
    return linkage(X, method=method)


def cluster_means(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean standardised MFCC vector per cluster, shape (n_clusters, n_mfcc)."""
    return np.stack([X[labels == c].mean(axis=0) for c in np.unique(labels)])


def discriminative_coefficients(X: np.ndarray, labels: np.ndarray, top: int = 5) -> list[str]:
    """Coefficients whose cluster means differ most, named ``zH0`` .. ``zH12`` as in the notebook."""
    df = frames_dataframe(X, labels)
    group_means = df.groupby("cluster").mean()
    var_between = group_means.var(axis=0).sort_values(ascending=False)
    return list(var_between.index[:top])


def frames_dataframe(X: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=[f"zH{i}" for i in range(X.shape[1])])
    df["cluster"] = labels
    return df
