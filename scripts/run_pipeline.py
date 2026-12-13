"""End-to-end customer segmentation pipeline."""

from __future__ import annotations

import argparse
import pickle
import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src.clustering import (
    kmeans, dbscan, hierarchical,
    preprocess_dataframe, PreprocessingConfig,
    find_optimal_k, elbow_curve, evaluate_clustering,
    silhouette_score, silhouette_samples
)
from src.analysis import (
    generate_segmentation_report,
    generate_insights,
    generate_recommendations,
    format_insights_report
)
from src.viz import (
    generate_all_static_plots,
    generate_all_interactive_plots
)


warnings.filterwarnings("ignore", category=UserWarning)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(input_path: str) -> pd.DataFrame:
    """Load customer data from CSV or Excel."""
    path = Path(input_path)
    if path.suffix == '.csv':
        return pd.read_csv(path)
    elif path.suffix in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def prepare_features(
    df: pd.DataFrame,
    config: dict,
    target_columns: Optional[list[str]] = None
) -> tuple[np.ndarray, list[str], dict, pd.DataFrame]:
    """Prepare features for clustering."""
    prep_config = config.get('preprocessing', {})
    
    # Build PreprocessingConfig
    prep = PreprocessingConfig(
        scaling=prep_config.get('scaling', 'standard'),
        missing_strategy=prep_config.get('missing_strategy', 'median'),
        categorical_features=prep_config.get('categorical_features', []),
        feature_selection=prep_config.get('feature_selection', {}).get('enabled', True),
        variance_threshold=prep_config.get('feature_selection', {}).get('threshold', 0.01),
        remove_outliers=prep_config.get('remove_outliers', False),
        outlier_method=prep_config.get('outlier_method', 'iqr'),
        outlier_threshold=prep_config.get('outlier_threshold', 3.0)
    )
    
    # Select clustering features
    clustering_features = prep_config.get('clustering_features', [])
    if clustering_features:
        # Keep only specified features + categoricals
        keep_cols = clustering_features + prep.categorical_features
        keep_cols = [c for c in keep_cols if c in df.columns]
        df_features = df[keep_cols].copy()
    else:
        df_features = df.copy()
    
    X, feature_names, preprocessing_info = preprocess_dataframe(df_features, prep)
    
    return X, feature_names, preprocessing_info, df_features


def run_kmeans_clustering(
    X: np.ndarray,
    config: dict,
    random_state: int = 42
) -> tuple:
    """Run K-Means clustering with optimal k selection."""
    kmeans_config = config.get('clustering', {}).get('kmeans', {})
    k_range = kmeans_config.get('k_range', list(range(2, 11)))
    n_init = kmeans_config.get('n_init', 20)
    max_iter = kmeans_config.get('max_iter', 300)
    selection = kmeans_config.get('selection', {})
    primary_metric = selection.get('primary', 'silhouette')
    
    print(f"  Finding optimal k in {k_range} using {primary_metric}...")
    
    best_k, metrics_by_k = find_optimal_k(
        X, k_range, method=primary_metric,
        n_init=n_init, max_iter=max_iter, random_state=random_state
    )
    
    print(f"  Optimal k = {best_k}")
    
    # Run with best k
    result = kmeans(X, best_k, n_init=n_init, max_iter=max_iter, random_state=random_state)
    
    # Evaluate
    metrics = evaluate_clustering(X, result.labels, result.centroids)
    
    # Silhouette samples for visualization
    sil_samples = silhouette_samples(X, result.labels)
    
    # Elbow curve
    inertias = elbow_curve(X, k_range, n_init=n_init, max_iter=max_iter, random_state=random_state)
    
    return result, metrics, sil_samples, inertias, best_k, metrics_by_k


def run_dbscan_clustering(
    X: np.ndarray,
    config: dict
) -> tuple:
    """Run DBSCAN clustering with parameter search."""
    from src.clustering.metrics import silhouette_score
    
    dbscan_config = config.get('clustering', {}).get('dbscan', {})
    eps_range = dbscan_config.get('eps_range', [0.3, 0.5, 0.7, 1.0, 1.2, 1.5])
    min_samples_range = dbscan_config.get('min_samples_range', [3, 5, 7, 10, 15])
    metric = dbscan_config.get('metric', 'euclidean')
    
    print(f"  Searching DBSCAN parameters...")
    
    best_score = -1
    best_result = None
    best_params = None
    
    for eps in eps_range:
        for min_samples in min_samples_range:
            result = dbscan(X, eps=eps, min_samples=min_samples, metric=metric)
            if result.n_clusters >= 2:
                score = silhouette_score(X, result.labels)
                if score > best_score:
                    best_score = score
                    best_result = result
                    best_params = {'eps': eps, 'min_samples': min_samples}
    
    if best_result is None:
        # Fallback
        print("  No valid DBSCAN clustering found, using fallback")
        best_result = dbscan(X, eps=0.5, min_samples=5, metric=metric)
        best_params = {'eps': 0.5, 'min_samples': 5}
        best_score = silhouette_score(X, best_result.labels) if best_result.n_clusters >= 2 else 0
    
    print(f"  Best DBSCAN: eps={best_params['eps']}, min_samples={best_params['min_samples']}, clusters={best_result.n_clusters}, silhouette={best_score:.4f}")
    
    metrics = evaluate_clustering(X, best_result.labels)
    
    return best_result, metrics, best_params, best_score


def run_hierarchical_clustering(
    X: np.ndarray,
    config: dict
) -> tuple:
    """Run Hierarchical clustering."""
    from src.clustering.metrics import silhouette_score
    
    hier_config = config.get('clustering', {}).get('hierarchical', {})
    n_clusters_range = hier_config.get('n_clusters_range', list(range(2, 11)))
    linkage = hier_config.get('linkage', 'ward')
    metric = hier_config.get('metric', 'euclidean')
    
    print(f"  Running Hierarchical clustering...")
    
    best_score = -1
    best_result = None
    best_n = None
    linkage_matrix = None
    
    for n_clusters in n_clusters_range:
        result = hierarchical(X, n_clusters=n_clusters, linkage_method=linkage, metric=metric)
        if result.n_clusters >= 2:
            score = silhouette_score(X, result.labels)
            if score > best_score:
                best_score = score
                best_result = result
                best_n = n_clusters
                linkage_matrix = result.linkage_matrix
    
    if best_result is None:
        print("  No valid hierarchical clustering found, using fallback")
        best_result = hierarchical(X, n_clusters=3, linkage=linkage, metric=metric)
        best_n = 3
        linkage_matrix = best_result.linkage_matrix
        best_score = silhouette_score(X, best_result.labels) if best_result.n_clusters >= 2 else 0
    
    print(f"  Best Hierarchical: n_clusters={best_n}, silhouette={best_score:.4f}")
    
    metrics = evaluate_clustering(X, best_result.labels)
    
    return best_result, metrics, best_n, linkage_matrix, best_score


def save_model_artifacts(
    output_dir: Path,
    algorithm: str,
    result,
    preprocessing_info: dict,
    feature_names: list[str],
    config: dict,
    metrics
):
    """Save model artifacts."""
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    artifact = {
        'algorithm': algorithm,
        'labels': result.labels,
        'feature_names': feature_names,
        'preprocessing_info': preprocessing_info,
        'config': config,
        'metrics': {
            'silhouette': metrics.silhouette,
            'calinski_harabasz': metrics.calinski_harabasz,
            'davies_bouldin': metrics.davies_bouldin,
            'inertia': metrics.inertia,
            'n_clusters': metrics.n_clusters,
            'cluster_sizes': metrics.cluster_sizes.tolist()
        }
    }
    
    # Algorithm-specific data
    if hasattr(result, 'centroids'):
        artifact['centroids'] = result.centroids
    if hasattr(result, 'linkage_matrix'):
        artifact['linkage_matrix'] = result.linkage_matrix
    if hasattr(result, 'core_sample_indices'):
        artifact['core_sample_indices'] = result.core_sample_indices
    
    with open(models_dir / f"{algorithm}_model.pkl", 'wb') as f:
        pickle.dump(artifact, f)
    
    print(f"  Saved model: {models_dir / f'{algorithm}_model.pkl'}")


def main():
    parser = argparse.ArgumentParser(description="Run customer segmentation pipeline")
    parser.add_argument("--config", default="config.yaml", help="Config file")
    parser.add_argument("--input", default="data/sample/customers.csv", help="Input data file")
    parser.add_argument("--output", default="outputs", help="Output directory")
    parser.add_argument("--algorithms", nargs='+', default=['kmeans', 'dbscan', 'hierarchical'],
                        choices=['kmeans', 'dbscan', 'hierarchical'],
                        help="Algorithms to run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action='store_true', help="Verbose output")
    args = parser.parse_args()
    
    print("=" * 60)
    print("CUSTOMER SEGMENTATION PIPELINE")
    print("=" * 60)
    
    # Load config
    config = load_config(args.config)
    if args.seed:
        config['random_seed'] = args.seed
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"\n1. Loading data from {args.input}...")
    df = load_data(args.input)
    print(f"   Loaded {len(df)} customers with {len(df.columns)} features")
    
    # Prepare features
    print("\n2. Preparing features...")
    X, feature_names, preprocessing_info, df_features = prepare_features(df, config)
    print(f"   Feature matrix: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"   Features: {feature_names}")
    
    # Track results for comparison
    all_results = {}
    
    # Run clustering algorithms
    print("\n3. Running clustering algorithms...")
    
    if 'kmeans' in args.algorithms:
        print("  [K-Means]")
        km_result, km_metrics, km_sil_samples, km_inertias, best_k, km_metrics_by_k = run_kmeans_clustering(X, config, args.seed)
        all_results['kmeans'] = {
            'result': km_result,
            'metrics': km_metrics,
            'sil_samples': km_sil_samples,
            'inertias': km_inertias,
            'best_k': best_k,
            'metrics_by_k': km_metrics_by_k
        }
        save_model_artifacts(output_dir, 'kmeans', km_result, preprocessing_info, feature_names, config, km_metrics)
    
    if 'dbscan' in args.algorithms:
        print("  [DBSCAN]")
        db_result, db_metrics, db_params, db_score = run_dbscan_clustering(X, config)
        all_results['dbscan'] = {
            'result': db_result,
            'metrics': db_metrics,
            'params': db_params,
            'score': db_score
        }
        save_model_artifacts(output_dir, 'dbscan', db_result, preprocessing_info, feature_names, config, db_metrics)
    
    if 'hierarchical' in args.algorithms:
        print("  [Hierarchical]")
        hr_result, hr_metrics, hr_n, hr_linkage, hr_score = run_hierarchical_clustering(X, config)
        all_results['hierarchical'] = {
            'result': hr_result,
            'metrics': hr_metrics,
            'n_clusters': hr_n,
            'linkage_matrix': hr_linkage,
            'score': hr_score
        }
        save_model_artifacts(output_dir, 'hierarchical', hr_result, preprocessing_info, feature_names, config, hr_metrics)
    
    # Select best algorithm by silhouette
    print("\n4. Selecting best model...")
    best_algo = max(all_results.keys(), key=lambda k: all_results[k]['metrics'].silhouette)
    best_result = all_results[best_algo]['result']
    best_metrics = all_results[best_algo]['metrics']
    print(f"   Best: {best_algo} (silhouette={best_metrics.silhouette:.4f})")
    
    # Generate segment profiles and report
    print("\n5. Generating segment profiles and insights...")
    
    # Column mappings for profiling
    rfm_columns = {
        'recency': 'recency_days',
        'frequency': 'frequency',
        'monetary': 'monetary'
    }
    demographic_columns = ['age', 'gender', 'income', 'location', 'family_size']
    behavioral_columns = [
        'avg_order_value', 'categories_count', 'email_open_rate', 
        'click_rate', 'app_sessions_per_month', 'support_tickets_per_order',
        'customer_lifetime_value', 'churn_risk_score'
    ]
    
    report = generate_segmentation_report(
        X=X,
        labels=best_result.labels,
        feature_names=feature_names,
        algorithm=best_algo,
        parameters=all_results[best_algo].get('params', {'k': best_metrics.n_clusters}),
        original_df=df,
        rfm_columns=rfm_columns,
        demographic_columns=demographic_columns,
        behavioral_columns=behavioral_columns,
        silhouette=best_metrics.silhouette,
        top_k=config.get('profiling', {}).get('top_features', 10),
        naming_method=config.get('profiling', {}).get('naming', {}).get('method', 'characteristic'),
        prefix=config.get('profiling', {}).get('naming', {}).get('prefix', 'Segment')
    )
    
    # Generate insights
    insights = generate_insights(report)
    recommendations = generate_recommendations(insights)
    
    # Save report
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    with open(reports_dir / "segmentation_report.json", 'w') as f:
        json.dump({
            'algorithm': report.algorithm,
            'parameters': report.parameters,
            'n_segments': report.n_segments,
            'total_customers': report.total_customers,
            'silhouette_score': report.silhouette_score,
            'global_stats': report.global_stats,
            'feature_importance': report.feature_importance,
            'segment_profiles': [
                {
                    'segment_id': p.segment_id,
                    'size': p.size,
                    'percentage': p.percentage,
                    'suggested_name': p.suggested_name,
                    'description': p.description,
                    'top_features': p.top_features,
                    'rfm_stats': p.rfm_stats,
                    'demographic_summary': p.demographic_summary,
                    'behavioral_summary': p.behavioral_summary
                }
                for p in report.segment_profiles
            ],
            'insights': [
                {
                    'type': i.type,
                    'segment_id': i.segment_id,
                    'title': i.title,
                    'description': i.description,
                    'priority': i.priority,
                    'metric_value': i.metric_value
                }
                for i in insights
            ],
            'recommendations': recommendations
        }, f, indent=2)
    
    # Save markdown report
    md_report = format_insights_report(insights, recommendations)
    with open(reports_dir / "insights_report.md", 'w') as f:
        f.write(md_report)
    
    print(f"   Saved reports to {reports_dir}")
    
    # Generate visualizations
    print("\n6. Generating visualizations...")
    
    plots_config = config.get('visualization', {})
    theme = plots_config.get('theme', 'dark')
    palette = plots_config.get('color_palette', 'viridis')
    static_enabled = True
    interactive_enabled = plots_config.get('interactive', {}).get('enabled', True)
    
    # Static plots
    if static_enabled:
        inertias = all_results.get('kmeans', {}).get('inertias')
        sil_samples = all_results.get('kmeans', {}).get('sil_samples')
        linkage = all_results.get('hierarchical', {}).get('linkage_matrix')
        
        static_paths = generate_all_static_plots(
            X=X,
            labels=best_result.labels,
            feature_names=feature_names,
            profiles=report.segment_profiles,
            report=report,
            df=df,
            rfm_columns=rfm_columns,
            demographic_columns=demographic_columns,
            behavioral_columns=behavioral_columns,
            inertias=inertias,
            silhouette_samples=sil_samples,
            linkage_matrix=linkage,
            output_dir=str(output_dir / "plots"),
            theme=theme,
            palette=palette
        )
        print(f"   Generated {len(static_paths)} static plots")
    
    # Interactive plots
    if interactive_enabled:
        inertias = all_results.get('kmeans', {}).get('inertias')
        linkage = all_results.get('hierarchical', {}).get('linkage_matrix')
        
        interactive_paths = generate_all_interactive_plots(
            X=X,
            labels=best_result.labels,
            feature_names=feature_names,
            profiles=report.segment_profiles,
            report=report,
            df=df,
            rfm_columns=rfm_columns,
            demographic_columns=demographic_columns,
            behavioral_columns=behavioral_columns,
            inertias=inertias,
            linkage_matrix=linkage,
            output_dir=str(output_dir / "plots"),
            theme=theme
        )
        print(f"   Generated {len(interactive_paths)} interactive plots")
    
    # Export segment assignments
    print("\n7. Exporting segment assignments...")
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    segments_df = pd.DataFrame({
        'customer_id': df['customer_id'],
        'segment': best_result.labels,
        'segment_name': [next(p.suggested_name for p in report.segment_profiles if p.segment_id == l) for l in best_result.labels]
    })
    
    # Add probabilities if available (for K-Means: inverse distance)
    if hasattr(best_result, 'centroids'):
        from scipy.spatial.distance import cdist
        distances = cdist(X, best_result.centroids)
        # Convert to probabilities (softmax of negative distances)
        exp_neg_dist = np.exp(-distances)
        probs = exp_neg_dist / exp_neg_dist.sum(axis=1, keepdims=True)
        for i in range(probs.shape[1]):
            segments_df[f'segment_{i}_prob'] = probs[:, i]
    
    segments_df.to_csv(processed_dir / "segments.csv", index=False)
    print(f"   Saved segment assignments: {processed_dir / 'segments.csv'}")
    
    # Generate web dashboard
    print("\n8. Generating web dashboard...")
    try:
        from scripts.generate_dashboard import generate_dashboard
        dashboard_path = generate_dashboard(str(output_dir), "web/dashboard_template.html")
        print(f"   Dashboard: {dashboard_path}")
        print(f"   View at: python -m http.server 8765 --directory {output_dir} → http://127.0.0.1:8765/dashboard.html")
    except Exception as e:
        print(f"   Dashboard generation skipped: {e}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Best algorithm: {best_algo}")
    print(f"Segments found: {best_metrics.n_clusters}")
    print(f"Silhouette score: {best_metrics.silhouette:.4f}")
    print(f"Outputs in: {output_dir.absolute()}")
    print("\nKey files:")
    print(f"  - Segment assignments: {processed_dir / 'segments.csv'}")
    print(f"  - Model artifacts: {output_dir / 'models'}")
    print(f"  - Reports: {reports_dir}")
    print(f"  - Plots: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()