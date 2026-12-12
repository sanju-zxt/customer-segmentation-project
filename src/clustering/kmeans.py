"""K-Means clustering implementation (pure NumPy/SciPy)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from typing import Optional
from dataclasses import dataclass


@dataclass
class KMeansResult:
    """Result of K-Means clustering."""
    labels: np.ndarray                    # Cluster assignment for each point
    centroids: np.ndarray                 # Final centroids
    inertia: float                        # Sum of squared distances to closest centroid
    n_iter: int                           # Number of iterations run
    converged: bool                       # Whether algorithm converged


def _kmeans_plusplus_init(X: np.ndarray, k: int, random_state: np.random.Generator) -> np.ndarray:
    """K-Means++ initialization for centroids."""
    n_samples = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=X.dtype)
    
    # First centroid: random sample
    centroids[0] = X[random_state.integers(n_samples)]
    
    # Subsequent centroids: weighted by distance squared
    for i in range(1, k):
        distances = cdist(X, centroids[:i], metric='euclidean')
        min_distances = np.min(distances, axis=1)
        probabilities = min_distances ** 2
        probabilities /= probabilities.sum()
        centroids[i] = X[random_state.choice(n_samples, p=probabilities)]
    
    return centroids


def _kmeans_single_run(
    X: np.ndarray,
    k: int,
    max_iter: int,
    tol: float,
    init: str,
    random_state: np.random.Generator
) -> KMeansResult:
    """Single run of K-Means."""
    n_samples, n_features = X.shape
    
    # Initialize centroids
    if init == "kmeans++":
        centroids = _kmeans_plusplus_init(X, k, random_state)
    elif init == "random":
        indices = random_state.choice(n_samples, k, replace=False)
        centroids = X[indices]
    else:
        raise ValueError(f"Unknown init method: {init}")
    
    labels = np.zeros(n_samples, dtype=int)
    prev_inertia = np.inf
    
    for iteration in range(max_iter):
        # Assignment step
        distances = cdist(X, centroids, metric='euclidean')
        labels = np.argmin(distances, axis=1)
        
        # Update step
        new_centroids = np.zeros_like(centroids)
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                new_centroids[i] = X[mask].mean(axis=0)
            else:
                # Empty cluster: reinitialize randomly
                new_centroids[i] = X[random_state.integers(n_samples)]
        
        # Compute inertia
        inertia = np.sum((X - centroids[labels]) ** 2)
        
        # Check convergence
        if np.abs(prev_inertia - inertia) < tol:
            return KMeansResult(labels, centroids, inertia, iteration + 1, True)
        
        centroids = new_centroids
        prev_inertia = inertia
    
    return KMeansResult(labels, centroids, prev_inertia, max_iter, False)


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    init: str = "kmeans++",
    random_state: Optional[int] = None
) -> KMeansResult:
    """
    K-Means clustering with multiple initializations.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input data.
    k : int
        Number of clusters.
    n_init : int
        Number of random initializations.
    max_iter : int
        Maximum iterations per run.
    tol : float
        Convergence tolerance.
    init : str
        Initialization method: 'kmeans++' or 'random'.
    random_state : int or None
        Random seed.
    
    Returns
    -------
    KMeansResult
        Best result across all initializations (lowest inertia).
    """
    rng = np.random.default_rng(random_state)
    best_result = None
    best_inertia = np.inf
    
    for _ in range(n_init):
        run_seed = rng.integers(2**31)
        result = _kmeans_single_run(X, k, max_iter, tol, init, np.random.default_rng(run_seed))
        if result.inertia < best_inertia:
            best_inertia = result.inertia
            best_result = result
    
    return best_result


def kmeans_predict(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign points to nearest centroids."""
    distances = cdist(X, centroids, metric='euclidean')
    return np.argmin(distances, axis=1)


def compute_inertia(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    """Compute inertia (within-cluster sum of squares)."""
    return np.sum((X - centroids[labels]) ** 2)