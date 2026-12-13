"""Interactive visualizations using Plotly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Literal
from pathlib import Path
from src.analysis import SegmentProfile, SegmentationReport


def set_plotly_theme(theme: Literal["dark", "light"] = "dark") -> dict:
    """Return Plotly layout template for theme."""
    if theme == "dark":
        return {
            'template': 'plotly_dark',
            'paper_bgcolor': '#1a1a2e',
            'plot_bgcolor': '#1a1a2e',
            'font': {'color': '#eaeaea', 'family': 'Arial, sans-serif'},
            'xaxis': {'gridcolor': '#333344', 'zerolinecolor': '#444455'},
            'yaxis': {'gridcolor': '#333344', 'zerolinecolor': '#444455'},
            'colorway': px.colors.qualitative.Set2,
        }
    else:
        return {
            'template': 'plotly_white',
            'paper_bgcolor': '#ffffff',
            'plot_bgcolor': '#ffffff',
            'font': {'color': '#1a1a2e', 'family': 'Arial, sans-serif'},
            'xaxis': {'gridcolor': '#dddddd', 'zerolinecolor': '#cccccc'},
            'yaxis': {'gridcolor': '#dddddd', 'zerolinecolor': '#cccccc'},
            'colorway': px.colors.qualitative.Set2,
        }


def plot_interactive_scatter_2d(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    x_idx: int = 0,
    y_idx: int = 1,
    centroids: Optional[np.ndarray] = None,
    hover_data: Optional[pd.DataFrame] = None,
    title: str = "Interactive Segment Scatter (2D)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 900,
    height: int = 600
) -> go.Figure:
    """Interactive 2D scatter plot with hover details."""
    t = set_plotly_theme(theme)
    
    unique_labels = np.unique(labels)
    n_segments = len(unique_labels)
    colors = px.colors.qualitative.Set2[:n_segments] if n_segments <= len(px.colors.qualitative.Set2) else \
             px.colors.sample_colorscale('viridis', np.linspace(0, 1, n_segments))
    
    fig = go.Figure()
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        x_vals = X[mask, x_idx]
        y_vals = X[mask, y_idx]
        
        # Build hover text
        if hover_data is not None:
            hover_text = []
            for idx in np.where(mask)[0]:
                row = hover_data.iloc[idx]
                text = f"Segment: {label}<br>"
                for col in hover_data.columns[:5]:  # Limit hover fields
                    text += f"{col}: {row[col]}<br>"
                hover_text.append(text)
        else:
            hover_text = [f"Segment: {label}<br>{feature_names[x_idx]}: {x:.2f}<br>{feature_names[y_idx]}: {y:.2f}" 
                         for x, y in zip(x_vals, y_vals)]
        
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode='markers',
            name=f'Segment {label}',
            marker=dict(
                color=colors[i],
                size=8,
                opacity=0.7,
                line=dict(width=0.5, color='white')
            ),
            text=hover_text,
            hoverinfo='text',
            showlegend=True
        ))
    
    if centroids is not None:
        fig.add_trace(go.Scatter(
            x=centroids[:, x_idx],
            y=centroids[:, y_idx],
            mode='markers',
            name='Centroids',
            marker=dict(
                color='black',
                symbol='x',
                size=15,
                line=dict(width=2, color='white')
            ),
            showlegend=True
        ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis_title=feature_names[x_idx],
        yaxis_title=feature_names[y_idx],
        width=width,
        height=height,
        hovermode='closest',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
        xaxis={**t.get('xaxis', {})},
        yaxis={**t.get('yaxis', {})},
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_scatter_3d(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    x_idx: int = 0,
    y_idx: int = 1,
    z_idx: int = 2,
    title: str = "Interactive Segment Scatter (3D)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 900,
    height: int = 700
) -> go.Figure:
    """Interactive 3D scatter plot."""
    t = set_plotly_theme(theme)
    
    unique_labels = np.unique(labels)
    n_segments = len(unique_labels)
    colors = px.colors.qualitative.Set2[:n_segments] if n_segments <= len(px.colors.qualitative.Set2) else \
             px.colors.sample_colorscale('viridis', np.linspace(0, 1, n_segments))
    
    fig = go.Figure()
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        fig.add_trace(go.Scatter3d(
            x=X[mask, x_idx],
            y=X[mask, y_idx],
            z=X[mask, z_idx],
            mode='markers',
            name=f'Segment {label}',
            marker=dict(
                color=colors[i],
                size=5,
                opacity=0.7,
                line=dict(width=0.5, color='white')
            ),
            hovertemplate=f'Segment: {label}<br>{feature_names[x_idx]}: %{{x:.2f}}<br>{feature_names[y_idx]}: %{{y:.2f}}<br>{feature_names[z_idx]}: %{{z:.2f}}<extra></extra>',
            showlegend=True
        ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        scene=dict(
            xaxis_title=feature_names[x_idx],
            yaxis_title=feature_names[y_idx],
            zaxis_title=feature_names[z_idx],
            **{k: v for k, v in t.items() if k in ['xaxis', 'yaxis', 'zaxis']}
        ),
        width=width,
        height=height,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        **{k: v for k, v in t.items() if k not in ['xaxis', 'yaxis', 'zaxis', 'template']}
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_feature_importance(
    feature_importance: dict[str, float],
    top_n: int = 20,
    title: str = "Feature Importance (Interactive)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 900,
    height: int = 600
) -> go.Figure:
    """Interactive horizontal bar chart of feature importance."""
    t = set_plotly_theme(theme)
    
    sorted_items = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features = [f.replace('_', ' ').title() for f, _ in sorted_items]
    scores = [s for _, s in sorted_items]
    
    fig = go.Figure(go.Bar(
        x=scores,
        y=features,
        orientation='h',
        marker=dict(
            color=scores,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Importance')
        ),
        hovertemplate='%{y}: %{x:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis_title='Normalized Importance Score',
        yaxis=dict(autorange='reversed', **t.get('yaxis', {})),
        width=width,
        height=height,
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_segment_profiles(
    profiles: list[SegmentProfile],
    feature_names: list[str],
    top_n: int = 15,
    title: str = "Segment Profiles (Z-scores)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 1000,
    height: int = 600
) -> go.Figure:
    """Interactive heatmap of segment profiles."""
    t = set_plotly_theme(theme)
    
    # Collect top features
    all_top = set()
    for p in profiles:
        for feat, _ in p.top_features[:top_n]:
            all_top.add(feat)
    
    top_features = sorted(list(all_top))[:top_n]
    n_segments = len(profiles)
    
    # Build z-score matrix
    matrix = np.zeros((n_segments, len(top_features)))
    for i, profile in enumerate(profiles):
        for j, feat in enumerate(top_features):
            if feat in profile.feature_means:
                matrix[i, j] = profile.feature_means[feat]
    
    # Z-score per feature
    col_means = matrix.mean(axis=0)
    col_stds = matrix.std(axis=0)
    col_stds[col_stds == 0] = 1
    matrix_z = (matrix - col_means) / col_stds
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix_z,
        x=[f.replace('_', ' ').title() for f in top_features],
        y=[f'Segment {p.segment_id} ({p.percentage:.1f}%)' for p in profiles],
        colorscale='RdBu',
        zmid=0,
        zmin=-3,
        zmax=3,
        colorbar=dict(title='Z-score'),
        hovertemplate='Segment: %{y}<br>Feature: %{x}<br>Z-score: %{z:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis=dict(tickangle=45, **t.get('xaxis', {})),
        yaxis={**t.get('yaxis', {})},
        width=width,
        height=height,
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_rfm(
    df: pd.DataFrame,
    labels: np.ndarray,
    rfm_columns: dict[str, str],
    title: str = "RFM Analysis by Segment",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 1000,
    height: int = 500
) -> go.Figure:
    """Interactive RFM box plots."""
    t = set_plotly_theme(theme)
    
    n_metrics = len(rfm_columns)
    fig = make_subplots(
        rows=1, cols=n_metrics,
        subplot_titles=[rfm_name.title() for rfm_name in rfm_columns.keys()],
        horizontal_spacing=0.1
    )
    
    unique_labels = np.sort(np.unique(labels))
    colors = px.colors.qualitative.Set2[:len(unique_labels)]
    
    for col_idx, (rfm_name, col_name) in enumerate(rfm_columns.items()):
        if col_name not in df.columns:
            continue
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            vals = pd.to_numeric(df.loc[mask, col_name], errors='coerce').dropna()
            
            if len(vals) > 0:
                fig.add_trace(go.Box(
                    y=vals,
                    name=f'Segment {label}',
                    marker_color=colors[i],
                    showlegend=(col_idx == 0),
                    legendgroup=f'seg{label}',
                    boxpoints='outliers',
                    hovertemplate=f'Segment {label}<br>{col_name}: %{{y:.2f}}<extra></extra>'
                ), row=1, col=col_idx + 1)
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        width=width,
        height=height,
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_demographics(
    df: pd.DataFrame,
    labels: np.ndarray,
    demographic_columns: list[str],
    title: str = "Demographics by Segment",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 1000,
    height: int = 600
) -> go.Figure:
    """Interactive demographic distributions."""
    t = set_plotly_theme(theme)
    
    valid_cols = [c for c in demographic_columns if c in df.columns]
    if not valid_cols:
        return None
    
    n_cols = min(3, len(valid_cols))
    n_rows = (len(valid_cols) + n_cols - 1) // n_cols
    
    # Build proper specs array (2D list matching grid dimensions)
    specs = []
    for i in range(n_rows):
        row_specs = []
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < len(valid_cols):
                col = valid_cols[idx]
                row_specs.append({'type': 'histogram' if pd.api.types.is_numeric_dtype(df[col]) else 'bar'})
            else:
                row_specs.append({})  # Empty spec for padding
        specs.append(row_specs)
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[c.replace('_', ' ').title() for c in valid_cols],
        specs=specs
    )
    
    unique_labels = np.sort(np.unique(labels))
    colors = px.colors.qualitative.Set2[:len(unique_labels)]
    
    for idx, col in enumerate(valid_cols):
        row = idx // n_cols + 1
        col_pos = idx % n_cols + 1
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            
            if pd.api.types.is_numeric_dtype(df[col]):
                vals = pd.to_numeric(df.loc[mask, col], errors='coerce').dropna()
                if len(vals) > 0:
                    fig.add_trace(go.Histogram(
                        x=vals,
                        name=f'Segment {label}',
                        marker_color=colors[i],
                        opacity=0.6,
                        showlegend=(idx == 0),
                        legendgroup=f'seg{label}',
                        nbinsx=30
                    ), row=row, col=col_pos)
            else:
                vc = df.loc[mask, col].astype(str).value_counts(normalize=True).head(8)
                fig.add_trace(go.Bar(
                    x=vc.index,
                    y=vc.values,
                    name=f'Segment {label}',
                    marker_color=colors[i],
                    opacity=0.8,
                    showlegend=(idx == 0),
                    legendgroup=f'seg{label}'
                ), row=row, col=col_pos)
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        barmode='group',
        width=width,
        height=height,
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def plot_interactive_elbow(
    inertias: dict[int, float],
    title: str = "Elbow Curve (Interactive)",
    save_path: Optional[str] = None,
    theme: str = "dark",
    width: int = 800,
    height: int = 500
) -> go.Figure:
    """Interactive elbow curve."""
    t = set_plotly_theme(theme)
    
    ks = sorted(inertias.keys())
    values = [inertias[k] for k in ks]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=ks,
        y=values,
        mode='lines+markers',
        line=dict(width=3, color=px.colors.qualitative.Set2[0]),
        marker=dict(size=10, color=px.colors.qualitative.Set2[0]),
        hovertemplate='k: %{x}<br>Inertia: %{y:,.0f}<extra></extra>',
        name='Inertia'
    ))
    
    # Elbow point heuristic
    if len(ks) >= 3:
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
        
        fig.add_vline(
            x=elbow_k,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Suggested k={elbow_k}",
            annotation_position="top"
        )
    
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Inertia (WCSS)',
        width=width,
        height=height,
        template=t.get('template'),
        paper_bgcolor=t.get('paper_bgcolor'),
        plot_bgcolor=t.get('plot_bgcolor'),
        font=t.get('font'),
        colorway=t.get('colorway'),
        xaxis={**t.get('xaxis', {})},
        yaxis={**t.get('yaxis', {})},
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    
    return fig


def generate_all_interactive_plots(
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
    linkage_matrix: Optional[np.ndarray] = None,
    output_dir: str = "outputs/plots",
    theme: str = "dark",
    width: int = 900,
    height: int = 600
) -> list[str]:
    """Generate all interactive Plotly plots and return list of saved paths."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved = []
    
    # 2D scatter
    if X.shape[1] >= 2:
        path = f"{output_dir}/segment_scatter_2d.html"
        plot_interactive_scatter_2d(X, labels, feature_names, 0, 1, save_path=path, theme=theme, width=width, height=height)
        saved.append(path)
    
    # 3D scatter
    if X.shape[1] >= 3:
        path = f"{output_dir}/segment_scatter_3d.html"
        plot_interactive_scatter_3d(X, labels, feature_names, 0, 1, 2, save_path=path, theme=theme, width=width, height=height+100)
        saved.append(path)
    
    # Feature importance
    if report.feature_importance:
        path = f"{output_dir}/feature_importance.html"
        plot_interactive_feature_importance(report.feature_importance, save_path=path, theme=theme, width=width, height=height)
        saved.append(path)
    
    # Segment profiles
    path = f"{output_dir}/segment_profiles.html"
    plot_interactive_segment_profiles(profiles, feature_names, save_path=path, theme=theme, width=width+100, height=height)
    saved.append(path)
    
    # RFM
    if df is not None and rfm_columns:
        path = f"{output_dir}/rfm_interactive.html"
        plot_interactive_rfm(df, labels, rfm_columns, save_path=path, theme=theme, width=width+100, height=height-100)
        saved.append(path)
    
    # Demographics
    if df is not None and demographic_columns:
        path = f"{output_dir}/demographics_interactive.html"
        plot_interactive_demographics(df, labels, demographic_columns, save_path=path, theme=theme, width=width+100, height=height)
        saved.append(path)
    
    # Elbow
    if inertias:
        path = f"{output_dir}/elbow_curve.html"
        plot_interactive_elbow(inertias, save_path=path, theme=theme, width=width-100, height=height-100)
        saved.append(path)
    
    return saved