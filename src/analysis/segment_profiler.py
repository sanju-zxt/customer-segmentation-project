"""Segment profiling and characterization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class SegmentProfile:
    """Profile of a single segment."""
    segment_id: int
    size: int
    percentage: float
    # Feature statistics
    feature_means: dict[str, float] = field(default_factory=dict)
    feature_stds: dict[str, float] = field(default_factory=dict)
    feature_medians: dict[str, float] = field(default_factory=dict)
    # Top distinguishing features
    top_features: list[tuple[str, float]] = field(default_factory=list)
    # RFM analysis
    rfm_stats: dict = field(default_factory=dict)
    # Demographics
    demographic_summary: dict = field(default_factory=dict)
    # Behavioral summary
    behavioral_summary: dict = field(default_factory=dict)
    # Suggested name
    suggested_name: str = ""
    # Description
    description: str = ""


@dataclass
class SegmentationReport:
    """Complete segmentation report."""
    n_segments: int
    total_customers: int
    algorithm: str
    parameters: dict
    segment_profiles: list[SegmentProfile] = field(default_factory=list)
    global_stats: dict = field(default_factory=dict)
    feature_importance: dict[str, float] = field(default_factory=dict)
    silhouette_score: float = 0.0


def compute_segment_profiles(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    original_df: Optional[pd.DataFrame] = None,
    rfm_columns: Optional[dict[str, str]] = None,
    demographic_columns: Optional[list[str]] = None,
    behavioral_columns: Optional[list[str]] = None,
    top_k: int = 10,
    naming_method: str = "characteristic",
    prefix: str = "Segment"
) -> list[SegmentProfile]:
    """
    Compute detailed profiles for each segment.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Preprocessed feature matrix.
    labels : array-like, shape (n_samples,)
        Cluster labels.
    feature_names : list of str
        Names of features in X.
    original_df : DataFrame or None
        Original DataFrame with raw features for interpretation.
    rfm_columns : dict
        Mapping of 'recency', 'frequency', 'monetary' to column names in original_df.
    demographic_columns : list of str
        Demographic column names in original_df.
    behavioral_columns : list of str
        Behavioral column names in original_df.
    top_k : int
        Number of top distinguishing features per segment.
    naming_method : str
        How to name segments: 'characteristic', 'RFM', 'numeric'.
    prefix : str
        Prefix for segment names.
    
    Returns
    -------
    list of SegmentProfile
        Profiles for each segment.
    """
    unique_labels = np.sort(np.unique(labels))
    n_segments = len(unique_labels)
    total = len(labels)
    
    profiles = []
    
    for seg_id in unique_labels:
        mask = labels == seg_id
        seg_size = np.sum(mask)
        seg_pct = seg_size / total * 100
        
        profile = SegmentProfile(
            segment_id=int(seg_id),
            size=int(seg_size),
            percentage=seg_pct
        )
        
        # Feature statistics
        seg_X = X[mask]
        n_features = X.shape[1]
        # Use min of feature_names and actual columns to avoid mismatch
        n_feat = min(len(feature_names), n_features)
        global_means = np.mean(X, axis=0)
        global_stds = np.std(X, axis=0)
        global_stds[global_stds == 0] = 1.0
        
        profile.feature_means = {
            feature_names[i]: float(np.mean(seg_X[:, i]))
            for i in range(n_feat)
        }
        profile.feature_stds = {
            feature_names[i]: float(np.std(seg_X[:, i]))
            for i in range(n_feat)
        }
        profile.feature_medians = {
            feature_names[i]: float(np.median(seg_X[:, i]))
            for i in range(n_feat)
        }
        
        # Top distinguishing features (by z-score vs global)
        z_scores = {}
        for i, fname in enumerate(feature_names[:n_feat]):
            z = (profile.feature_means[fname] - global_means[i]) / global_stds[i]
            z_scores[fname] = z
        
        # Sort by absolute z-score
        top_features = sorted(z_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
        profile.top_features = top_features
        
        # RFM analysis
        if original_df is not None and rfm_columns:
            profile.rfm_stats = compute_rfm_stats(original_df, mask, rfm_columns)
        
        # Demographics
        if original_df is not None and demographic_columns:
            profile.demographic_summary = compute_demographic_summary(
                original_df, mask, demographic_columns
            )
        
        # Behavioral
        if original_df is not None and behavioral_columns:
            profile.behavioral_summary = compute_behavioral_summary(
                original_df, mask, behavioral_columns
            )
        
        # Generate name and description
        profile.suggested_name = generate_segment_name(
            profile, naming_method, prefix, feature_names
        )
        profile.description = generate_segment_description(profile, feature_names)
        
        profiles.append(profile)
    
    return profiles


def compute_rfm_stats(
    df: pd.DataFrame,
    mask: np.ndarray,
    rfm_columns: dict[str, str]
) -> dict:
    """Compute RFM statistics for a segment."""
    seg_df = df[mask]
    stats = {}
    
    for rfm_name, col_name in rfm_columns.items():
        if col_name in seg_df.columns:
            vals = pd.to_numeric(seg_df[col_name], errors='coerce').dropna()
            if len(vals) > 0:
                stats[rfm_name] = {
                    "mean": float(vals.mean()),
                    "median": float(vals.median()),
                    "std": float(vals.std()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "q25": float(vals.quantile(0.25)),
                    "q75": float(vals.quantile(0.75))
                }
    
    return stats


def compute_demographic_summary(
    df: pd.DataFrame,
    mask: np.ndarray,
    demographic_columns: list[str]
) -> dict:
    """Compute demographic summary for a segment."""
    seg_df = df[mask]
    summary = {}
    
    for col in demographic_columns:
        if col not in seg_df.columns:
            continue
        
        if pd.api.types.is_numeric_dtype(seg_df[col]):
            vals = pd.to_numeric(seg_df[col], errors='coerce').dropna()
            if len(vals) > 0:
                summary[col] = {
                    "type": "numeric",
                    "mean": float(vals.mean()),
                    "median": float(vals.median()),
                    "std": float(vals.std())
                }
        else:
            # Categorical
            vc = seg_df[col].astype(str).value_counts()
            summary[col] = {
                "type": "categorical",
                "distribution": {k: int(v) for k, v in vc.items()},
                "top": vc.index[0] if len(vc) > 0 else None,
                "top_pct": float(vc.iloc[0] / len(seg_df) * 100) if len(vc) > 0 else 0
            }
    
    return summary


def compute_behavioral_summary(
    df: pd.DataFrame,
    mask: np.ndarray,
    behavioral_columns: list[str]
) -> dict:
    """Compute behavioral summary for a segment."""
    seg_df = df[mask]
    summary = {}
    
    for col in behavioral_columns:
        if col not in seg_df.columns:
            continue
        
        vals = pd.to_numeric(seg_df[col], errors='coerce').dropna()
        if len(vals) > 0:
            summary[col] = {
                "mean": float(vals.mean()),
                "median": float(vals.median()),
                "std": float(vals.std()),
                "q25": float(vals.quantile(0.25)),
                "q75": float(vals.quantile(0.75))
            }
    
    return summary


def generate_segment_name(
    profile: SegmentProfile,
    method: str,
    prefix: str,
    feature_names: list[str]
) -> str:
    """Generate a descriptive name for the segment."""
    if method == "numeric":
        return f"{prefix} {profile.segment_id}"
    
    if method == "RFM" and profile.rfm_stats:
        # Name based on RFM characteristics
        rfm = profile.rfm_stats
        parts = []
        if "recency" in rfm:
            if rfm["recency"]["mean"] < 30:
                parts.append("Recent")
            elif rfm["recency"]["mean"] > 90:
                parts.append("Dormant")
        if "frequency" in rfm:
            if rfm["frequency"]["mean"] > 10:
                parts.append("Frequent")
            elif rfm["frequency"]["mean"] < 2:
                parts.append("Occasional")
        if "monetary" in rfm:
            if rfm["monetary"]["mean"] > 1000:
                parts.append("High-Value")
            elif rfm["monetary"]["mean"] < 100:
                parts.append("Low-Value")
        if parts:
            return f"{prefix} {profile.segment_id}: {' '.join(parts)}"
    
    # Characteristic-based naming
    if profile.top_features:
        top_feature, z_score = profile.top_features[0]
        direction = "High" if z_score > 0 else "Low"
        # Clean feature name
        clean_name = top_feature.replace("_", " ").title()
        return f"{prefix} {profile.segment_id}: {direction} {clean_name}"
    
    return f"{prefix} {profile.segment_id}"


def generate_segment_description(profile: SegmentProfile, feature_names: list[str]) -> str:
    """Generate human-readable description of segment."""
    parts = []
    
    parts.append(f"Contains {profile.size} customers ({profile.percentage:.1f}% of total).")
    
    if profile.top_features:
        top_3 = profile.top_features[:3]
        desc_parts = []
        for feat, z in top_3:
            direction = "above" if z > 0 else "below"
            clean = feat.replace("_", " ")
            desc_parts.append(f"{clean} {direction} average (z={z:.2f})")
        parts.append("Key differentiators: " + "; ".join(desc_parts) + ".")
    
    if profile.rfm_stats:
        rfm_parts = []
        if "recency" in profile.rfm_stats:
            rfm_parts.append(f"avg recency {profile.rfm_stats['recency']['mean']:.0f} days")
        if "frequency" in profile.rfm_stats:
            rfm_parts.append(f"avg frequency {profile.rfm_stats['frequency']['mean']:.1f} orders")
        if "monetary" in profile.rfm_stats:
            rfm_parts.append(f"avg monetary ${profile.rfm_stats['monetary']['mean']:.0f}")
        if rfm_parts:
            parts.append("RFM: " + ", ".join(rfm_parts) + ".")
    
    if profile.demographic_summary:
        demo_parts = []
        for col, info in profile.demographic_summary.items():
            if info["type"] == "numeric":
                demo_parts.append(f"avg {col} {info['mean']:.1f}")
            else:
                demo_parts.append(f"mostly {info['top']} ({info['top_pct']:.0f}%)")
        if demo_parts:
            parts.append("Demographics: " + ", ".join(demo_parts) + ".")
    
    return " ".join(parts)


def compute_feature_importance(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str]
) -> dict[str, float]:
    """
    Compute feature importance for segmentation (ANOVA F-score).
    Higher = more discriminative between segments.
    """
    unique_labels = np.unique(labels)
    n_features = X.shape[1]
    importance = {}
    
    for i in range(n_features):
        # Between-group variance / Within-group variance
        feature_vals = X[:, i]
        overall_mean = np.mean(feature_vals)
        overall_var = np.var(feature_vals)
        
        if overall_var == 0:
            importance[feature_names[i]] = 0.0
            continue
        
        between_var = 0.0
        within_var = 0.0
        
        for label in unique_labels:
            mask = labels == label
            group_vals = feature_vals[mask]
            group_mean = np.mean(group_vals)
            group_var = np.var(group_vals)
            n_group = len(group_vals)
            
            between_var += n_group * (group_mean - overall_mean) ** 2
            within_var += (n_group - 1) * group_var
        
        n_total = len(feature_vals)
        n_groups = len(unique_labels)
        
        if within_var > 0 and n_total > n_groups:
            f_score = (between_var / (n_groups - 1)) / (within_var / (n_total - n_groups))
        else:
            f_score = 0.0
        
        importance[feature_names[i]] = float(f_score)
    
    # Normalize to 0-1
    max_imp = max(importance.values()) if importance else 1.0
    if max_imp > 0:
        importance = {k: v / max_imp for k, v in importance.items()}
    
    return importance


def generate_segmentation_report(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    algorithm: str,
    parameters: dict,
    original_df: Optional[pd.DataFrame] = None,
    rfm_columns: Optional[dict[str, str]] = None,
    demographic_columns: Optional[list[str]] = None,
    behavioral_columns: Optional[list[str]] = None,
    silhouette: float = 0.0,
    top_k: int = 10,
    naming_method: str = "characteristic",
    prefix: str = "Segment"
) -> SegmentationReport:
    """Generate complete segmentation report."""
    
    profiles = compute_segment_profiles(
        X, labels, feature_names, original_df,
        rfm_columns, demographic_columns, behavioral_columns,
        top_k, naming_method, prefix
    )
    
    # Global stats
    unique_labels = np.unique(labels)
    global_stats = {
        "total_customers": int(len(labels)),
        "n_segments": len(unique_labels),
        "segment_sizes": {int(l): int(np.sum(labels == l)) for l in unique_labels},
        "segment_percentages": {int(l): float(np.sum(labels == l) / len(labels) * 100) for l in unique_labels}
    }
    
    feature_importance = compute_feature_importance(X, labels, feature_names)
    
    return SegmentationReport(
        n_segments=len(unique_labels),
        total_customers=len(labels),
        algorithm=algorithm,
        parameters=parameters,
        segment_profiles=profiles,
        global_stats=global_stats,
        feature_importance=feature_importance,
        silhouette_score=silhouette
    )