"""Static visualizations using Matplotlib/Seaborn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Literal
from pathlib import Path
from src.analysis import SegmentProfile, SegmentationReport


def set_style(theme: Literal["dark", "light"] = "dark", palette: str = "viridis"):
    """Configure matplotlib/seaborn style."""
    if theme == "dark":
        plt.style.use('dark_background')
        sns.set_palette(palette)
        bg_color = '#1a1a2e'
        text_color = '#eaeaea'
        grid_color = '#333344'
    else:
        plt.style.use('default')
        sns.set_palette(palette)
        bg_color = '#ffffff'
        text_color = '#1a1a2e'
        grid_color = '#dddddd'
    
    plt.rcParams.update({
        'figure.facecolor': bg_color,
        'axes.facecolor': bg_color,
        'axes.edgecolor': grid_color,
        'axes.labelcolor': text_color,
        'axes.titlecolor': text_color,
        'xtick.color': text_color,
        'ytick.color': text_color,
        'text.color': text_color,
        'grid.color': grid_color,
        'grid.alpha': 0.3,
        'figure.dpi': 150,
        'savefig.facecolor': bg_color,
        'savefig.edgecolor': 'none',
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
    })


def plot_segment_scatter_2d(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    x_idx: int = 0,
    y_idx: int = 1,
    centroids: Optional[np.ndarray] = None,
    title: str = "Segment Scatter Plot (2D)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    palette: str = "tab10"
) -> plt.Figure:
    """2D scatter plot of segments."""
    set_style(theme, palette)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    unique_labels = np.unique(labels)
    try:
        cmap = plt.colormaps[palette] if hasattr(plt, 'colormaps') else plt.get_cmap(palette)
    except AttributeError:
        cmap = plt.cm.get_cmap(palette)
    colors = cmap(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            X[mask, x_idx], X[mask, y_idx],
            c=[colors[i]], label=f'Segment {label}',
            alpha=0.6, s=30, edgecolors='none'
        )
    
    if centroids is not None:
        ax.scatter(
            centroids[:, x_idx], centroids[:, y_idx],
            c='black', marker='X', s=200, label='Centroids',
            edgecolors='white', linewidths=1.5
        )
    
    ax.set_xlabel(feature_names[x_idx])
    ax.set_ylabel(feature_names[y_idx])
    ax.set_title(title)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_segment_scatter_3d(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    x_idx: int = 0,
    y_idx: int = 1,
    z_idx: int = 2,
    title: str = "Segment Scatter Plot (3D)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    palette: str = "tab10"
) -> plt.Figure:
    """3D scatter plot of segments."""
    set_style(theme, palette)
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    unique_labels = np.unique(labels)
    try:
        cmap = plt.colormaps[palette] if hasattr(plt, 'colormaps') else plt.get_cmap(palette)
    except AttributeError:
        cmap = plt.cm.get_cmap(palette)
    colors = cmap(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            X[mask, x_idx], X[mask, y_idx], X[mask, z_idx],
            c=[colors[i]], label=f'Segment {label}',
            alpha=0.6, s=30, edgecolors='none'
        )
    
    ax.set_xlabel(feature_names[x_idx])
    ax.set_ylabel(feature_names[y_idx])
    ax.set_zlabel(feature_names[z_idx])
    ax.set_title(title)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_feature_importance(
    feature_importance: dict[str, float],
    top_n: int = 15,
    title: str = "Feature Importance for Segmentation",
    save_path: Optional[str] = None,
    theme: str = "dark",
    palette: str = "viridis"
) -> plt.Figure:
    """Horizontal bar chart of feature importance."""
    set_style(theme, palette)
    
    # Sort and take top N
    sorted_items = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, scores = zip(*sorted_items) if sorted_items else ([], [])
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.4)))
    
    y_pos = np.arange(len(features))
    try:
        cmap = plt.colormaps[palette] if hasattr(plt, 'colormaps') else plt.get_cmap(palette)
    except AttributeError:
        cmap = plt.cm.get_cmap(palette)
    colors = cmap(np.linspace(0.2, 0.8, len(features)))
    
    bars = ax.barh(y_pos, scores, color=colors, edgecolor='none')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score (normalized)')
    ax.set_title(title)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Add value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_segment_profiles_heatmap(
    profiles: list[SegmentProfile],
    feature_names: list[str],
    top_n: int = 20,
    title: str = "Segment Profiles (Z-scores)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    cmap: str = "RdBu_r"
) -> plt.Figure:
    """Heatmap of segment feature profiles (z-scores vs global)."""
    set_style(theme, "viridis")
    
    # Collect top distinguishing features across all segments
    all_top_features = set()
    for p in profiles:
        for feat, _ in p.top_features[:top_n]:
            all_top_features.add(feat)
    
    top_features = sorted(list(all_top_features))[:top_n]
    n_segments = len(profiles)
    
    # Build matrix: segments x features (z-scores)
    matrix = np.zeros((n_segments, len(top_features)))
    for i, profile in enumerate(profiles):
        for j, feat in enumerate(top_features):
            if feat in profile.feature_means:
                matrix[i, j] = profile.feature_means[feat]
    
    # Convert to z-scores per feature (column-wise)
    col_means = matrix.mean(axis=0)
    col_stds = matrix.std(axis=0)
    col_stds[col_stds == 0] = 1
    matrix_z = (matrix - col_means) / col_stds
    
    fig, ax = plt.subplots(figsize=(max(10, len(top_features) * 0.5), max(6, n_segments * 0.5)))
    
    im = ax.imshow(matrix_z, aspect='auto', cmap=cmap, vmin=-3, vmax=3)
    
    ax.set_xticks(range(len(top_features)))
    ax.set_xticklabels([f.replace('_', ' ').title() for f in top_features], rotation=45, ha='right')
    ax.set_yticks(range(n_segments))
    ax.set_yticklabels([f'Segment {p.segment_id} ({p.percentage:.1f}%)' for p in profiles])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Z-score vs Global Mean')
    
    ax.set_title(title)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_rfm_distribution(
    df: pd.DataFrame,
    labels: np.ndarray,
    rfm_columns: dict[str, str],
    save_path: Optional[str] = None,
    theme: str = "dark",
    palette: str = "tab10"
) -> plt.Figure:
    """RFM distribution by segment (box plots)."""
    set_style(theme, palette)
    
    n_metrics = len(rfm_columns)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    
    if n_metrics == 1:
        axes = [axes]
    
    unique_labels = np.sort(np.unique(labels))
    try:
        cmap = plt.colormaps[palette] if hasattr(plt, 'colormaps') else plt.get_cmap(palette)
    except AttributeError:
        cmap = plt.cm.get_cmap(palette)
    colors = cmap(np.linspace(0, 1, len(unique_labels)))
    
    for ax_idx, (rfm_name, col_name) in enumerate(rfm_columns.items()):
        ax = axes[ax_idx]
        
        if col_name not in df.columns:
            ax.set_title(f"{col_name} not found")
            continue
        
        data_by_segment = []
        segment_labels = []
        for label in unique_labels:
            mask = labels == label
            vals = pd.to_numeric(df.loc[mask, col_name], errors='coerce').dropna()
            if len(vals) > 0:
                data_by_segment.append(vals.values)
                segment_labels.append(f'Seg {label}')
        
        if data_by_segment:
            bp = ax.boxplot(data_by_segment, patch_artist=True)
            ax.set_xticklabels(segment_labels)
            for patch, color in zip(bp['boxes'], colors[:len(data_by_segment)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        ax.set_title(f'{rfm_name.title()} by Segment')
        ax.set_ylabel(col_name)
        ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_demographic_distribution(
    df: pd.DataFrame,
    labels: np.ndarray,
    demographic_columns: list[str],
    save_path: Optional[str] = None,
    theme: str = "dark",
    palette: str = "tab10"
) -> plt.Figure:
    """Demographic distributions by segment."""
    set_style(theme, palette)
    
    valid_cols = [c for c in demographic_columns if c in df.columns]
    if not valid_cols:
        return None
    
    n_cols = min(3, len(valid_cols))
    n_rows = (len(valid_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
    
    unique_labels = np.sort(np.unique(labels))
    try:
        cmap = plt.colormaps[palette] if hasattr(plt, 'colormaps') else plt.get_cmap(palette)
    except AttributeError:
        cmap = plt.cm.get_cmap(palette)
    colors = cmap(np.linspace(0, 1, len(unique_labels)))
    
    for idx, col in enumerate(valid_cols):
        ax = axes[idx]
        
        if pd.api.types.is_numeric_dtype(df[col]):
            # Histogram by segment
            for i, label in enumerate(unique_labels):
                mask = labels == label
                vals = pd.to_numeric(df.loc[mask, col], errors='coerce').dropna()
                if len(vals) > 0:
                    ax.hist(vals, bins=20, alpha=0.5, label=f'Seg {label}', color=colors[i], density=True)
            ax.set_ylabel('Density')
        else:
            # Stacked bar for categorical
            segment_data = []
            for label in unique_labels:
                mask = labels == label
                vc = df.loc[mask, col].astype(str).value_counts(normalize=True)
                segment_data.append(vc)
            
            # Plot top categories
            all_cats = set()
            for vc in segment_data:
                all_cats.update(vc.index[:5])
            
            x = np.arange(len(all_cats))
            width = 0.8 / len(unique_labels)
            for i, label in enumerate(unique_labels):
                vals = [segment_data[i].get(cat, 0) for cat in all_cats]
                ax.bar(x + i * width - 0.4 + width/2, vals, width, label=f'Seg {label}', color=colors[i], alpha=0.8)
            
            ax.set_xticks(x)
            ax.set_xticklabels(list(all_cats), rotation=45, ha='right')
            ax.set_ylabel('Proportion')
        
        ax.set_title(f'{col.replace("_", " ").title()} by Segment')
        ax.legend(fontsize=8)
        ax.grid(True, axis='y', alpha=0.3)
    
    # Hide unused axes
    for idx in range(len(valid_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_elbow_curve(
    inertias: dict[int, float],
    title: str = "Elbow Curve (Inertia vs K)",
    save_path: Optional[str] = None,
    theme: str = "dark"
) -> plt.Figure:
    """Elbow curve for K-Means."""
    set_style(theme, "viridis")
    
    ks = sorted(inertias.keys())
    values = [inertias[k] for k in ks]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, values, 'o-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Clusters (k)')
    ax.set_ylabel('Inertia (Within-Cluster Sum of Squares)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Mark elbow point (maximum curvature)
    if len(ks) >= 3:
        # Simple heuristic: point with maximum distance from line connecting first and last
        x = np.array(ks, dtype=float)
        y = np.array(values, dtype=float)
        line_vec = np.array([x[-1] - x[0], y[-1] - y[0]])
        line_vec = line_vec / np.linalg.norm(line_vec)
        
        max_dist = 0
        elbow_k = ks[0]
        for i in range(1, len(ks) - 1):
            point_vec = np.array([x[i] - x[0], y[i] - y[0]])
            proj = np.dot(point_vec, line_vec)
            perp = point_vec - proj * line_vec
            dist = np.linalg.norm(perp)
            if dist > max_dist:
                max_dist = dist
                elbow_k = ks[i]
        
        ax.axvline(x=elbow_k, color='red', linestyle='--', alpha=0.7, label=f'Suggested k={elbow_k}')
        ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_silhouette_analysis(
    X: np.ndarray,
    labels: np.ndarray,
    silhouette_avg: float,
    sample_silhouettes: np.ndarray,
    title: str = "Silhouette Analysis",
    save_path: Optional[str] = None,
    theme: str = "dark"
) -> plt.Figure:
    """Silhouette plot for cluster validation."""
    set_style(theme, "tab10")
    
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    y_lower = 10
    try:
        cmap = plt.colormaps['tab10'] if hasattr(plt, 'colormaps') else plt.get_cmap('tab10')
    except AttributeError:
        cmap = plt.cm.get_cmap('tab10')
    colors = cmap(np.linspace(0, 1, n_clusters))
    
    for i, label in enumerate(unique_labels):
        cluster_silhouettes = sample_silhouettes[labels == label]
        cluster_silhouettes.sort()
        
        size = cluster_silhouettes.shape[0]
        y_upper = y_lower + size
        
        color = colors[i]
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0, cluster_silhouettes,
            facecolor=color, edgecolor=color, alpha=0.7
        )
        
        ax.text(-0.05, y_lower + 0.5 * size, f'Segment {label}', fontsize=10)
        y_lower = y_upper + 10
    
    ax.axvline(x=silhouette_avg, color='red', linestyle='--', label=f'Average = {silhouette_avg:.3f}')
    ax.set_xlabel('Silhouette Coefficient')
    ax.set_ylabel('Cluster')
    ax.set_title(title)
    ax.set_xlim([-0.1, 1])
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    labels: Optional[list[str]] = None,
    title: str = "Hierarchical Clustering Dendrogram",
    save_path: Optional[str] = None,
    theme: str = "dark",
    max_leaves: int = 50
) -> plt.Figure:
    """Plot hierarchical clustering dendrogram."""
    set_style(theme, "viridis")
    
    from scipy.cluster.hierarchy import dendrogram
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax,
        truncate_mode='lastp' if len(linkage_matrix) > max_leaves else None,
        p=max_leaves,
        leaf_rotation=45,
        leaf_font_size=10,
        show_contracted=True
    )
    
    ax.set_title(title)
    ax.set_xlabel('Sample Index / Cluster')
    ax.set_ylabel('Distance')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_all_static_plots(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    profiles: list[SegmentProfile],
    report: SegmentationReport,
    df: Optional[pd.DataFrame] = None,
    rfm_columns: Optional[dict[str, str]] = None,
    demographic_columns: Optional[list[str]] = None,
    behavioral_columns: Optional[list[str]] = None,
    inertias: Optional[dict[int, float]] = None,
    silhouette_samples: Optional[np.ndarray] = None,
    linkage_matrix: Optional[np.ndarray] = None,
    output_dir: str = "outputs/plots",
    theme: str = "dark",
    palette: str = "tab10"
) -> list[str]:
    """Generate all static plots and return list of saved paths."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved = []
    
    # 2D scatter (first two features)
    if X.shape[1] >= 2:
        path = f"{output_dir}/segment_scatter_2d.png"
        plot_segment_scatter_2d(X, labels, feature_names, 0, 1, title="Segments: Feature 0 vs 1", save_path=path, theme=theme, palette=palette)
        saved.append(path)
    
    # 3D scatter (first three features)
    if X.shape[1] >= 3:
        path = f"{output_dir}/segment_scatter_3d.png"
        plot_segment_scatter_3d(X, labels, feature_names, 0, 1, 2, save_path=path, theme=theme, palette=palette)
        saved.append(path)
    
    # Feature importance
    if report.feature_importance:
        path = f"{output_dir}/feature_importance.png"
        plot_feature_importance(report.feature_importance, save_path=path, theme=theme, palette=palette)
        saved.append(path)
    
    # Segment profiles heatmap
    path = f"{output_dir}/segment_profiles_heatmap.png"
    plot_segment_profiles_heatmap(profiles, feature_names, save_path=path, theme=theme)
    saved.append(path)
    
    # RFM distribution
    if df is not None and rfm_columns:
        path = f"{output_dir}/rfm_distribution.png"
        plot_rfm_distribution(df, labels, rfm_columns, save_path=path, theme=theme, palette=palette)
        saved.append(path)
    
    # Demographics
    if df is not None and demographic_columns:
        path = f"{output_dir}/demographic_distribution.png"
        plot_demographic_distribution(df, labels, demographic_columns, save_path=path, theme=theme, palette=palette)
        saved.append(path)
    
    # Elbow curve
    if inertias:
        path = f"{output_dir}/elbow_curve.png"
        plot_elbow_curve(inertias, save_path=path, theme=theme)
        saved.append(path)
    
    # Silhouette analysis
    if silhouette_samples is not None:
        path = f"{output_dir}/silhouette_analysis.png"
        from src.clustering.metrics import silhouette_score
        sil_avg = silhouette_score(X, labels)
        plot_silhouette_analysis(X, labels, sil_avg, silhouette_samples, save_path=path, theme=theme)
        saved.append(path)
    
    # Dendrogram
    if linkage_matrix is not None:
        path = f"{output_dir}/dendrogram.png"
        plot_dendrogram(linkage_matrix, save_path=path, theme=theme)
        saved.append(path)
    
    return saved