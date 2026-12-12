"""Agglomerative Hierarchical clustering implementation (pure NumPy/SciPy)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram as scipy_dendrogram
from typing import Optional, Literal
from dataclasses import dataclass


LinkageMethod = Literal["ward", "complete", "average", "single"]


@dataclass
class HierarchicalResult:
    """Result of Agglomerative Hierarchical clustering."""
    labels: np.ndarray                    # Cluster assignment for each point
    n_clusters: int                       # Number of clusters
    linkage_matrix: np.ndarray            # Scipy linkage matrix (n-1 x 4)
    distances: np.ndarray                 # Pairwise distances (condensed form)


def hierarchical(
    X: np.ndarray,
    n_clusters: Optional[int] = None,
    distance_threshold: Optional[float] = None,
    linkage_method: LinkageMethod = "ward",
    metric: str = "euclidean",
    compute_full_tree: bool = True
) -> HierarchicalResult:
    """
    Agglomerative Hierarchical clustering.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input data.
    n_clusters : int or None
        Number of clusters to form. If None, distance_threshold must be set.
    distance_threshold : float or None
        Linkage distance threshold for forming clusters.
    linkage_method : str
        Linkage criterion: 'ward', 'complete', 'average', 'single'.
    metric : str
        Distance metric (used if linkage_method != 'ward').
    compute_full_tree : bool
        Whether to compute full linkage tree.
    
    Returns
    -------
    HierarchicalResult
        Clustering result with linkage matrix.
    """
    if n_clusters is None and distance_threshold is None:
        raise ValueError("Either n_clusters or distance_threshold must be specified")
    
    # Ward linkage requires euclidean metric
    if linkage_method == "ward" and metric != "euclidean":
        metric = "euclidean"
    
    # Compute linkage matrix
    linkage_matrix = linkage(X, method=linkage_method, metric=metric)
    
    # Extract clusters
    if n_clusters is not None:
        labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    else:
        labels = fcluster(linkage_matrix, distance_threshold, criterion='distance')
    
    # Convert to 0-indexed
    labels = labels - 1
    
    # Compute condensed distances for reference
    distances = pdist(X, metric=metric)
    
    return HierarchicalResult(
        labels=labels,
        n_clusters=len(np.unique(labels)),
        linkage_matrix=linkage_matrix,
        distances=distances
    )


def get_dendrogram_data(linkage_matrix: np.ndarray, **kwargs) -> dict:
    """
    Get dendrogram data for plotting.
    
    Returns dict with keys: 'icoord', 'dcoord', 'ivl', 'leaves', 'color_list'
    """
    return scipy_dendrogram(linkage_matrix, no_plot=True, **kwargs)


def hierarchical_predict(
    X_new: np.ndarray,
    X_train: np.ndarray,
    labels_train: np.ndarray,
    linkage_method: LinkageMethod = "ward",
    metric: str = "euclidean"
) -> np.ndarray:
    """
    Predict cluster for new points by assigning to nearest training point's cluster.
    """
    from scipy.spatial.distance import cdist
    
    distances = cdist(X_new, X_train, metric=metric)
    nearest_idx = np.argmin(distances, axis=1)
    return labels_train[nearest_idx]


def compute_cophenetic_correlation(X: np.ndarray, linkage_matrix: np.ndarray, metric: str = "euclidean") -> float:
    """
    Compute cophenetic correlation coefficient.
    Measures how well the dendrogram preserves pairwise distances.
    """
    from scipy.cluster.hierarchy import cophenet
    from scipy.spatial.distance import pdist
    
    original_distances = pdist(X, metric=metric)
    cophenetic_distances, _ = cophenet(linkage_matrix, original_distances)
    return np.corrcoef(original_distances, cophenetic_distances)[0, 1]