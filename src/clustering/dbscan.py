"""DBSCAN clustering implementation (pure NumPy/SciPy)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from typing import Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class DBSCANResult:
    """Result of DBSCAN clustering."""
    labels: np.ndarray            # Cluster labels (-1 for noise)
    n_clusters: int               # Number of clusters found (excluding noise)
    n_noise: int                  # Number of noise points
    core_sample_indices: np.ndarray  # Indices of core samples


def _get_neighbors(distances: np.ndarray, point_idx: int, eps: float) -> np.ndarray:
    """Get indices of neighbors within eps distance."""
    return np.where(distances[point_idx] <= eps)[0]


def dbscan(
    X: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 5,
    metric: str = "euclidean",
    n_jobs: int = 1
) -> DBSCANResult:
    """
    DBSCAN clustering.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input data.
    eps : float
        Maximum distance between two samples for them to be considered neighbors.
    min_samples : int
        Minimum number of samples in a neighborhood for a point to be a core point.
    metric : str
        Distance metric (passed to scipy.spatial.distance.cdist).
    n_jobs : int
        Not used (for API compatibility).
    
    Returns
    -------
    DBSCANResult
        Clustering result with labels (-1 for noise).
    """
    n_samples = X.shape[0]
    
    # Compute pairwise distances
    distances = cdist(X, X, metric=metric)
    
    # Find core samples
    neighbor_counts = np.sum(distances <= eps, axis=1)
    is_core = neighbor_counts >= min_samples
    core_sample_indices = np.where(is_core)[0]
    
    # Initialize labels: -2 = unvisited, -1 = noise, >=0 = cluster
    labels = np.full(n_samples, -2, dtype=int)
    cluster_id = 0
    
    for i in range(n_samples):
        if labels[i] != -2:
            continue
        
        if not is_core[i]:
            labels[i] = -1  # Noise
            continue
        
        # Start new cluster
        labels[i] = cluster_id
        queue = deque([i])
        
        while queue:
            current = queue.popleft()
            neighbors = _get_neighbors(distances, current, eps)
            
            for neighbor in neighbors:
                if labels[neighbor] == -1:
                    # Was noise, now part of cluster
                    labels[neighbor] = cluster_id
                elif labels[neighbor] == -2:
                    # Unvisited
                    labels[neighbor] = cluster_id
                    if is_core[neighbor]:
                        queue.append(neighbor)
        
        cluster_id += 1
    
    # Convert any remaining -2 to -1 (should not happen but safe)
    labels[labels == -2] = -1
    
    return DBSCANResult(
        labels=labels,
        n_clusters=cluster_id,
        n_noise=np.sum(labels == -1),
        core_sample_indices=core_sample_indices
    )


def dbscan_predict(
    X_new: np.ndarray,
    X_train: np.ndarray,
    labels_train: np.ndarray,
    eps: float,
    metric: str = "euclidean"
) -> np.ndarray:
    """
    Predict cluster for new points based on trained DBSCAN.
    Assigns to nearest core sample's cluster, or -1 if too far.
    """
    core_mask = labels_train >= 0
    if not np.any(core_mask):
        return np.full(X_new.shape[0], -1, dtype=int)
    
    core_points = X_train[core_mask]
    core_labels = labels_train[core_mask]
    
    distances = cdist(X_new, core_points, metric=metric)
    min_distances = np.min(distances, axis=1)
    nearest_core_idx = np.argmin(distances, axis=1)
    
    predictions = np.full(X_new.shape[0], -1, dtype=int)
    within_eps = min_distances <= eps
    predictions[within_eps] = core_labels[nearest_core_idx[within_eps]]
    
    return predictions