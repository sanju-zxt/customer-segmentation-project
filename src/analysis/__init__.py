"""Analysis package for segment profiling and insights."""

from .segment_profiler import (
    SegmentProfile,
    SegmentationReport,
    compute_segment_profiles,
    compute_rfm_stats,
    compute_demographic_summary,
    compute_behavioral_summary,
    generate_segment_name,
    generate_segment_description,
    compute_feature_importance,
    generate_segmentation_report
)
from .insights import (
    Insight,
    generate_insights,
    generate_recommendations,
    format_insights_report
)

__all__ = [
    "SegmentProfile",
    "SegmentationReport",
    "compute_segment_profiles",
    "compute_rfm_stats",
    "compute_demographic_summary",
    "compute_behavioral_summary",
    "generate_segment_name",
    "generate_segment_description",
    "compute_feature_importance",
    "generate_segmentation_report",
    "Insight",
    "generate_insights",
    "generate_recommendations",
    "format_insights_report",
]