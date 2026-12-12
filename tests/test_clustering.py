"""Tests for clustering algorithms."""

import numpy as np
import pandas as pd
import pytest
from src.clustering import (
    kmeans, dbscan, hierarchical,
    kmeans_predict, dbscan_predict, hierarchical_predict,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    evaluate_clustering, find_optimal_k, elbow_curve,
    preprocess_dataframe, PreprocessingConfig,
    FeatureSelector, CategoricalEncoder, Scaler, OutlierRemover, handle_missing_values
)


class TestKMeans:
    """Tests for K-Means clustering."""
    
    def test_kmeans_basic(self):
        """Basic K-Means on simple data."""
        X = np.array([
            [1, 2], [1, 4], [1, 0],
            [10, 2], [10, 4], [10, 0]
        ], dtype=float)
        
        result = kmeans(X, k=2, n_init=5, random_state=42)
        
        assert result.labels.shape == (6,)
        assert result.centroids.shape == (2, 2)
        assert result.n_iter > 0
        assert result.inertia >= 0
        assert set(result.labels) == {0, 1}
    
    def test_kmeans_convergence(self):
        """K-Means should converge on well-separated data."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2))
        ])
        
        result = kmeans(X, k=2, n_init=10, random_state=42)
        assert result.converged
        assert result.n_iter < 300
    
    def test_kmeans_predict(self):
        """Test prediction on new data."""
        X_train = np.array([[1, 1], [1, 2], [10, 10], [10, 11]], dtype=float)
        result = kmeans(X_train, k=2, n_init=5, random_state=42)
        
        X_new = np.array([[1.5, 1.5], [9.5, 9.5]], dtype=float)
        pred = kmeans_predict(X_new, result.centroids)
        
        assert pred.shape == (2,)
        assert pred[0] != pred[1]  # Different clusters
    
    def test_kmeans_inertia(self):
        """Inertia should be non-negative and decrease with more clusters."""
        X = np.random.default_rng(42).normal(0, 1, (100, 5))
        
        result1 = kmeans(X, k=2, n_init=5, random_state=42)
        result2 = kmeans(X, k=3, n_init=5, random_state=42)
        
        assert result1.inertia >= 0
        assert result2.inertia >= 0
        assert result2.inertia <= result1.inertia  # More clusters = lower inertia


class TestDBSCAN:
    """Tests for DBSCAN clustering."""
    
    def test_dbscan_basic(self):
        """Basic DBSCAN on simple data."""
        X = np.array([
            [1, 2], [1, 2.1], [1, 1.9],
            [10, 10], [10, 10.1], [10, 9.9],
            [5, 5]  # Noise point
        ], dtype=float)
        
        result = dbscan(X, eps=0.5, min_samples=2)
        
        assert result.labels.shape == (7,)
        assert result.n_clusters == 2
        assert result.n_noise >= 1
        assert len(result.core_sample_indices) >= 4
    
    def test_dbscan_all_noise(self):
        """DBSCAN with all points as noise."""
        X = np.array([
            [0, 0], [10, 10], [20, 20]
        ], dtype=float)
        
        result = dbscan(X, eps=1.0, min_samples=2)
        
        assert result.n_clusters == 0
        assert result.n_noise == 3
        assert np.all(result.labels == -1)
    
    def test_dbscan_predict(self):
        """Test prediction on new data."""
        X_train = np.array([
            [1, 1], [1, 1.1], [1, 0.9],
            [10, 10], [10, 10.1], [10, 9.9]
        ], dtype=float)
        result = dbscan(X_train, eps=0.5, min_samples=2)
        
        X_new = np.array([[1.05, 1.05], [10.05, 10.05], [5, 5]], dtype=float)
        pred = dbscan_predict(X_new, X_train, result.labels, eps=0.5)
        
        assert pred.shape == (3,)
        assert pred[0] >= 0  # Close to cluster 0
        assert pred[1] >= 0  # Close to cluster 1
        assert pred[2] == -1  # Far from both (noise)


class TestHierarchical:
    """Tests for Hierarchical clustering."""
    
    def test_hierarchical_basic(self):
        """Basic hierarchical clustering."""
        X = np.array([
            [1, 2], [1, 4], [1, 0],
            [10, 2], [10, 4], [10, 0]
        ], dtype=float)
        
        result = hierarchical(X, n_clusters=2, linkage_method='ward')
        
        assert result.labels.shape == (6,)
        assert result.n_clusters == 2
        assert result.linkage_matrix.shape == (5, 4)
        assert set(result.labels) == {0, 1}
    
    def test_hierarchical_distance_threshold(self):
        """Hierarchical with distance threshold."""
        X = np.array([
            [1, 1], [1, 1.1], [1, 0.9],
            [10, 10], [10, 10.1], [10, 9.9]
        ], dtype=float)
        
        result = hierarchical(X, distance_threshold=5.0, linkage_method='ward')
        
        assert result.n_clusters == 2
        assert result.linkage_matrix.shape == (5, 4)
    
    def test_hierarchical_predict(self):
        """Test prediction on new data."""
        X_train = np.array([
            [1, 1], [1, 1.1], [10, 10], [10, 10.1]
        ], dtype=float)
        result = hierarchical(X_train, n_clusters=2, linkage_method='ward')
        
        X_new = np.array([[1.05, 1.05], [10.05, 10.05]], dtype=float)
        pred = hierarchical_predict(X_new, X_train, result.labels, linkage_method='ward')
        
        assert pred.shape == (2,)
        assert pred[0] != pred[1]


class TestMetrics:
    """Tests for clustering evaluation metrics."""
    
    def test_silhouette_score(self):
        """Silhouette score for well-separated clusters."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2))
        ])
        labels = np.array([0]*50 + [1]*50)
        
        score = silhouette_score(X, labels)
        assert score > 0.5  # Well separated
    
    def test_silhouette_score_overlapping(self):
        """Silhouette score for overlapping clusters."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 2, (50, 2)),
            np.random.default_rng(0).normal([2, 2], 2, (50, 2))
        ])
        labels = np.array([0]*50 + [1]*50)
        
        score = silhouette_score(X, labels)
        assert 0 <= score <= 1
    
    def test_silhouette_single_cluster(self):
        """Silhouette score for single cluster."""
        X = np.random.default_rng(0).normal(0, 1, (50, 2))
        labels = np.zeros(50, dtype=int)
        
        score = silhouette_score(X, labels)
        assert score == 0.0
    
    def test_calinski_harabasz(self):
        """Calinski-Harabasz index."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2))
        ])
        labels = np.array([0]*50 + [1]*50)
        
        score = calinski_harabasz_score(X, labels)
        assert score > 0
    
    def test_davies_bouldin(self):
        """Davies-Bouldin index."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2))
        ])
        labels = np.array([0]*50 + [1]*50)
        
        score = davies_bouldin_score(X, labels)
        assert score >= 0
        # Lower is better for well-separated clusters
        assert score < 1.0
    
    def test_evaluate_clustering(self):
        """Full evaluation returns all metrics."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2))
        ])
        labels = np.array([0]*50 + [1]*50)
        centroids = np.array([[0, 0], [10, 10]])
        
        metrics = evaluate_clustering(X, labels, centroids)
        
        assert hasattr(metrics, 'silhouette')
        assert hasattr(metrics, 'calinski_harabasz')
        assert hasattr(metrics, 'davies_bouldin')
        assert hasattr(metrics, 'inertia')
        assert hasattr(metrics, 'n_clusters')
        assert hasattr(metrics, 'cluster_sizes')
        assert metrics.n_clusters == 2
        assert len(metrics.cluster_sizes) == 2


class TestOptimalK:
    """Tests for optimal k selection."""
    
    def test_find_optimal_k_silhouette(self):
        """Find optimal k using silhouette."""
        X = np.vstack([
            np.random.default_rng(0).normal([0, 0], 0.5, (50, 2)),
            np.random.default_rng(0).normal([10, 10], 0.5, (50, 2)),
            np.random.default_rng(0).normal([5, 15], 0.5, (50, 2))
        ])
        
        best_k, metrics_by_k = find_optimal_k(X, [2, 3, 4], method='silhouette', random_state=42)
        
        assert best_k in [2, 3, 4]
        assert len(metrics_by_k) == 3
        assert all(hasattr(m, 'silhouette') for m in metrics_by_k.values())
    
    def test_elbow_curve(self):
        """Elbow curve returns inertias for each k."""
        X = np.random.default_rng(42).normal(0, 1, (100, 5))
        
        inertias = elbow_curve(X, [2, 3, 4, 5], random_state=42)
        
        assert len(inertias) == 4
        assert all(v > 0 for v in inertias.values())
        assert inertias[2] >= inertias[3] >= inertias[4] >= inertias[5]


class TestPreprocessing:
    """Tests for preprocessing utilities."""
    
    def test_preprocess_dataframe(self):
        """Full preprocessing pipeline on DataFrame."""
        df = pd.DataFrame({
            'age': [25, 30, 35, 40, 45],
            'income': [50000, 60000, 70000, 80000, 90000],
            'gender': ['M', 'F', 'M', 'F', 'M'],
            'location': ['North', 'South', 'East', 'West', 'Central'],
            'frequency': [1, 2, 3, 4, 5],
            'monetary': [100, 200, 300, 400, 500]
        })
        
        config = PreprocessingConfig(
            scaling='standard',
            categorical_features=['gender', 'location'],
            feature_selection=True,
            variance_threshold=0.0
        )
        
        X, feature_names, info = preprocess_dataframe(df, config)
        
        assert X.shape[0] == 5
        assert X.shape[1] > 5  # Original 4 numeric + one-hot encoded categoricals
        assert 'gender' not in feature_names  # Original categorical replaced
        assert any(f.startswith('gender_') for f in feature_names)
        assert any(f.startswith('location_') for f in feature_names)
        assert 'scaler' in info
    
    def test_handle_missing_values(self):
        """Missing value handling."""
        from src.clustering.preprocessing import handle_missing_values
        
        df = pd.DataFrame({
            'a': [1, 2, np.nan, 4],
            'b': ['x', np.nan, 'y', 'z']
        })
        
        # Mean imputation
        df_filled = handle_missing_values(df, strategy='mean', columns=['a'])
        assert df_filled['a'].isna().sum() == 0
        # mean of [1, 2, 4] = 7/3 = 2.333...
        assert abs(df_filled['a'].iloc[2] - 7/3) < 1e-10
        
        # Mode imputation
        df_filled = handle_missing_values(df, strategy='mode', columns=['b'])
        assert df_filled['b'].isna().sum() == 0
    
    def test_feature_selector(self):
        """Variance-based feature selection."""
        from src.clustering.preprocessing import FeatureSelector
        
        X = np.array([
            [1, 2, 1],  # Feature 2 is constant
            [2, 3, 1],
            [3, 4, 1],
            [4, 5, 1]
        ], dtype=float)
        
        selector = FeatureSelector(threshold=0.01)
        X_selected = selector.fit_transform(X)
        
        assert X_selected.shape[1] == 2  # Constant feature removed
        assert selector.get_support(indices=True).tolist() == [0, 1]


class TestIntegration:
    """Integration tests for full pipeline."""
    
    def test_kmeans_pipeline(self):
        """Full K-Means pipeline: preprocess -> cluster -> evaluate."""
        # Generate synthetic data
        rng = np.random.default_rng(42)
        X = np.vstack([
            rng.normal([0, 0], 0.5, (30, 2)),
            rng.normal([5, 5], 0.5, (30, 2)),
            rng.normal([0, 10], 0.5, (30, 2))
        ])
        
        # Preprocess
        config = PreprocessingConfig(scaling='standard')
        # No categoricals in this test
        scaler = Scaler('standard')
        X_scaled = scaler.fit_transform(X)
        
        # Cluster
        result = kmeans(X_scaled, k=3, n_init=10, random_state=42)
        
        # Evaluate
        metrics = evaluate_clustering(X_scaled, result.labels, result.centroids)
        
        assert metrics.n_clusters == 3
        assert metrics.silhouette > 0.5
        assert len(np.unique(result.labels)) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])