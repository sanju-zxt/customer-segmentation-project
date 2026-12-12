"""Clustering evaluation metrics (pure NumPy/SciPy)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist
from typing import Optional
from dataclasses import dataclass


@dataclass
class ClusteringMetrics:
    """Container for clustering evaluation metrics."""
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    inertia: float
    n_clusters: int
    cluster_sizes: np.ndarray


def silhouette_score(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """
    Compute mean Silhouette Coefficient for all samples.
    
    Silhouette ranges from -1 to 1:
    - 1: Well-separated clusters
    - 0: Overlapping clusters
    - -1: Wrong clustering
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input data.
    labels : array-like, shape (n_samples,)
        Cluster labels.
    metric : str
        Distance metric.
    
    Returns
    -------
    float
        Mean silhouette coefficient.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters <= 1 or n_clusters >= len(X):
        return 0.0
    
    # Compute pairwise distances
    distances = cdist(X, X, metric=metric)
    
    silhouettes = []
    for i in range(len(X)):
        label_i = labels[i]
        
        # a(i): mean distance to points in same cluster
        same_cluster = labels == label_i
        if np.sum(same_cluster) > 1:
            a_i = np.mean(distances[i, same_cluster][distances[i, same_cluster] > 0])
        else:
            a_i = 0.0
        
        # b(i): minimum mean distance to points in other clusters
        b_i = np.inf
        for other_label in unique_labels:
            if other_label == label_i:
                continue
            other_cluster = labels == other_label
            if np.any(other_cluster):
                mean_dist = np.mean(distances[i, other_cluster])
                b_i = min(b_i, mean_dist)
        
        if b_i == np.inf:
            s_i = 0.0
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
        silhouettes.append(s_i)
    
    return float(np.mean(silhouettes))


def silhouette_samples(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Compute Silhouette Coefficient for each sample."""
    unique_labels = np.unique(labels)
    n_samples = len(X)
    distances = cdist(X, X, metric=metric)
    silhouettes = np.zeros(n_samples)
    
    for i in range(n_samples):
        label_i = labels[i]
        
        same_cluster = labels == label_i
        if np.sum(same_cluster) > 1:
            a_i = np.mean(distances[i, same_cluster][distances[i, same_cluster] > 0])
        else:
            a_i = 0.0
        
        b_i = np.inf
        for other_label in unique_labels:
            if other_label == label_i:
                continue
            other_cluster = labels == other_label
            if np.any(other_cluster):
                mean_dist = np.mean(distances[i, other_cluster])
                b_i = min(b_i, mean_dist)
        
        if b_i == np.inf:
            silhouettes[i] = 0.0
        else:
            silhouettes[i] = (b_i - a_i) / max(a_i, b_i)
    
    return silhouettes


def calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Calinski-Harabasz Index (Variance Ratio Criterion).
    
    Higher values indicate better-defined clusters.
    
    CH = (Tr(B_k) / (k-1)) / (Tr(W_k) / (n-k))
    where B_k is between-cluster dispersion, W_k is within-cluster dispersion.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    n_samples, n_features = X.shape
    
    if n_clusters <= 1 or n_clusters >= n_samples:
        return 0.0
    
    # Overall mean
    overall_mean = np.mean(X, axis=0)
    
    # Between-cluster dispersion
    between_disp = 0.0
    within_disp = 0.0
    
    for label in unique_labels:
        cluster_points = X[labels == label]
        n_cluster = len(cluster_points)
        cluster_mean = np.mean(cluster_points, axis=0)
        
        between_disp += n_cluster * np.sum((cluster_mean - overall_mean) ** 2)
        within_disp += np.sum((cluster_points - cluster_mean) ** 2)
    
    if within_disp == 0:
        return np.inf
    
    ch_score = (between_disp / (n_clusters - 1)) / (within_disp / (n_samples - n_clusters))
    return float(ch_score)


def davies_bouldin_score(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """
    Compute Davies-Bouldin Index.
    
    Lower values indicate better clustering (more separation, less dispersion).
    
    DB = (1/k) * sum_{i=1}^k max_{j!=i} ( (s_i + s_j) / d(c_i, c_j) )
    where s_i is average distance within cluster i, d is distance between centroids.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters <= 1:
        return 0.0
    
    # Compute centroids and within-cluster scatter
    centroids = np.array([X[labels == l].mean(axis=0) for l in unique_labels])
    scatters = np.array([
        np.mean(cdist(X[labels == l], centroids[i:i+1], metric=metric))
        for i, l in enumerate(unique_labels)
    ])
    
    # Centroid distances
    centroid_distances = cdist(centroids, centroids, metric=metric)
    np.fill_diagonal(centroid_distances, np.inf)
    
    # Davies-Bouldin for each cluster
    db_scores = []
    for i in range(n_clusters):
        ratios = (scatters[i] + scatters) / centroid_distances[i]
        db_scores.append(np.max(ratios))
    
    return float(np.mean(db_scores))


def inertia_score(X: np.ndarray, labels: np.ndarray, centroids: Optional[np.ndarray] = None) -> float:
    """
    Compute inertia (within-cluster sum of squares).
    
    If centroids not provided, computes from labels.
    """
    if centroids is None:
        unique_labels = np.unique(labels)
        centroids = np.array([X[labels == l].mean(axis=0) for l in unique_labels])
    
    return float(np.sum((X - centroids[labels]) ** 2))


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    metric: str = "euclidean"
) -> ClusteringMetrics:
    """
    Compute all clustering metrics at once.
    
    Returns ClusteringMetrics object with all scores.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    cluster_sizes = np.array([np.sum(labels == l) for l in unique_labels])
    
    if centroids is None and n_clusters > 0:
        centroids = np.array([X[labels == l].mean(axis=0) for l in unique_labels])
    
    return ClusteringMetrics(
        silhouette=silhouette_score(X, labels, metric),
        calinski_harabasz=calinski_harabasz_score(X, labels),
        davies_bouldin=davies_bouldin_score(X, labels, metric),
        inertia=inertia_score(X, labels, centroids) if centroids is not None else 0.0,
        n_clusters=n_clusters,
        cluster_sizes=cluster_sizes
    )


def find_optimal_k(
    X: np.ndarray,
    k_range: list[int],
    method: str = "silhouette",
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42
) -> tuple[int, dict[int, ClusteringMetrics]]:
    """
    Find optimal number of clusters using K-Means.
    
    Returns (best_k, metrics_by_k).
    """
    from .kmeans import kmeans
    
    metrics_by_k = {}
    best_score = -np.inf if method in ("silhouette", "calinski_harabasz") else np.inf
    best_k = k_range[0]
    
    for k in k_range:
        result = kmeans(X, k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        metrics = evaluate_clustering(X, result.labels, result.centroids)
        metrics_by_k[k] = metrics
        
        score = getattr(metrics, method)
        if method in ("silhouette", "calinski_harabasz"):
            if score > best_score:
                best_score = score
                best_k = k
        else:  # davies_bouldin, inertia - lower is better
            if score < best_score:
                best_score = score
                best_k = k
    
    return best_k, metrics_by_k


def elbow_curve(
    X: np.ndarray,
    k_range: list[int],
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42
) -> dict[int, float]:
    """Compute inertia for each k (for elbow method)."""
    from .kmeans import kmeans
    
    inertias = {}
    for k in k_range:
        result = kmeans(X, k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        inertias[k] = result.inertia
    return inertias