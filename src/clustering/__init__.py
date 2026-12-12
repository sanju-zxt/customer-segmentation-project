"""Clustering package - pure Python/NumPy/SciPy implementations."""

from .kmeans import kmeans, kmeans_predict, compute_inertia, KMeansResult
from .dbscan import dbscan, dbscan_predict, DBSCANResult
from .hierarchical import hierarchical, hierarchical_predict, get_dendrogram_data, compute_cophenetic_correlation, HierarchicalResult
from .metrics import (
    silhouette_score,
    silhouette_samples,
    calinski_harabasz_score,
    davies_bouldin_score,
    inertia_score,
    evaluate_clustering,
    find_optimal_k,
    elbow_curve,
    ClusteringMetrics
)
from .preprocessing import (
    PreprocessingConfig,
    FeatureSelector,
    CategoricalEncoder,
    Scaler,
    OutlierRemover,
    handle_missing_values,
    create_preprocessing_pipeline,
    preprocess_dataframe
)

__all__ = [
    # K-Means
    "kmeans",
    "kmeans_predict",
    "compute_inertia",
    "KMeansResult",
    # DBSCAN
    "dbscan",
    "dbscan_predict",
    "DBSCANResult",
    # Hierarchical
    "hierarchical",
    "hierarchical_predict",
    "get_dendrogram_data",
    "compute_cophenetic_correlation",
    "HierarchicalResult",
    # Metrics
    "silhouette_score",
    "silhouette_samples",
    "calinski_harabasz_score",
    "davies_bouldin_score",
    "inertia_score",
    "evaluate_clustering",
    "find_optimal_k",
    "elbow_curve",
    "ClusteringMetrics",
    # Preprocessing
    "PreprocessingConfig",
    "FeatureSelector",
    "CategoricalEncoder",
    "Scaler",
    "OutlierRemover",
    "handle_missing_values",
    "create_preprocessing_pipeline",
    "preprocess_dataframe",
]