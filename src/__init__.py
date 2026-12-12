"""Customer Segmentation Project - Main package."""

from .clustering import (
    kmeans, dbscan, hierarchical,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    evaluate_clustering, find_optimal_k, elbow_curve,
    preprocess_dataframe, PreprocessingConfig
)
from .analysis import (
    SegmentProfile, SegmentationReport,
    compute_segment_profiles, generate_segmentation_report,
    Insight, generate_insights, generate_recommendations, format_insights_report
)
from .viz import (
    generate_all_static_plots, generate_all_interactive_plots
)

__version__ = "1.0.0"

__all__ = [
    # Clustering
    "kmeans", "dbscan", "hierarchical",
    "silhouette_score", "calinski_harabasz_score", "davies_bouldin_score",
    "evaluate_clustering", "find_optimal_k", "elbow_curve",
    "preprocess_dataframe", "PreprocessingConfig",
    # Analysis
    "SegmentProfile", "SegmentationReport",
    "compute_segment_profiles", "generate_segmentation_report",
    "Insight", "generate_insights", "generate_recommendations", "format_insights_report",
    # Visualization
    "generate_all_static_plots", "generate_all_interactive_plots",
]