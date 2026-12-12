"""Visualization package for customer segmentation."""

from .plots import (
    set_style,
    plot_segment_scatter_2d,
    plot_segment_scatter_3d,
    plot_feature_importance,
    plot_segment_profiles_heatmap,
    plot_rfm_distribution,
    plot_demographic_distribution,
    plot_elbow_curve,
    plot_silhouette_analysis,
    plot_dendrogram,
    generate_all_static_plots
)
from .interactive import (
    set_plotly_theme,
    plot_interactive_scatter_2d,
    plot_interactive_scatter_3d,
    plot_interactive_feature_importance,
    plot_interactive_segment_profiles,
    plot_interactive_rfm,
    plot_interactive_demographics,
    plot_interactive_elbow,
    generate_all_interactive_plots
)
from src.analysis import SegmentProfile, SegmentationReport

__all__ = [
    # Static
    "set_style",
    "plot_segment_scatter_2d",
    "plot_segment_scatter_3d",
    "plot_feature_importance",
    "plot_segment_profiles_heatmap",
    "plot_rfm_distribution",
    "plot_demographic_distribution",
    "plot_elbow_curve",
    "plot_silhouette_analysis",
    "plot_dendrogram",
    "generate_all_static_plots",
    # Interactive
    "set_plotly_theme",
    "plot_interactive_scatter_2d",
    "plot_interactive_scatter_3d",
    "plot_interactive_feature_importance",
    "plot_interactive_segment_profiles",
    "plot_interactive_rfm",
    "plot_interactive_demographics",
    "plot_interactive_elbow",
    "generate_all_interactive_plots",
    # Re-exported from analysis
    "SegmentProfile",
    "SegmentationReport",
]