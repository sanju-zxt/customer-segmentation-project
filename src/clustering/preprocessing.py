"""Preprocessing utilities for customer segmentation (no sklearn dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Literal
from dataclasses import dataclass, field


# Minimal sklearn-compatible base classes (no compiled extensions)
class BaseEstimator:
    """Minimal BaseEstimator for compatibility."""
    def get_params(self, deep=True):
        return {}
    
    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


class TransformerMixin:
    """Minimal TransformerMixin for compatibility."""
    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y, **fit_params).transform(X)


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    scaling: Literal["standard", "minmax", "robust"] = "standard"
    missing_strategy: Literal["drop", "mean", "median", "mode"] = "median"
    categorical_features: list[str] = field(default_factory=list)
    feature_selection: bool = True
    variance_threshold: float = 0.01
    remove_outliers: bool = False
    outlier_method: Literal["iqr", "zscore"] = "iqr"
    outlier_threshold: float = 3.0


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Select features based on variance threshold."""
    
    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold
        self.selected_features_ = None
    
    def fit(self, X: np.ndarray, y=None):
        variances = np.var(X, axis=0)
        self.selected_features_ = np.where(variances >= self.threshold)[0]
        return self
    
    def transform(self, X: np.ndarray):
        return X[:, self.selected_features_]
    
    def get_support(self, indices: bool = False):
        if indices:
            return self.selected_features_
        mask = np.zeros(X.shape[1], dtype=bool)
        mask[self.selected_features_] = True
        return mask


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """One-hot encode categorical features."""
    
    def __init__(self, categorical_features: list[str], handle_unknown: str = "ignore"):
        self.categorical_features = categorical_features
        self.handle_unknown = handle_unknown
        self.categories_ = {}
        self.feature_names_ = []
    
    def fit(self, X: pd.DataFrame, y=None):
        for col in self.categorical_features:
            if col in X.columns:
                # Convert to string first, then sort
                vals = X[col].astype(str).unique()
                try:
                    self.categories_[col] = sorted(vals)
                except TypeError:
                    # Fallback: sort by string representation
                    self.categories_[col] = sorted(vals, key=str)
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_encoded = X.copy()
        for col in self.categorical_features:
            if col in X_encoded.columns:
                dummies = pd.get_dummies(X_encoded[col].astype(str), prefix=col, dtype=float)
                # Ensure all categories present
                for cat in self.categories_.get(col, []):
                    dummy_col = f"{col}_{cat}"
                    if dummy_col not in dummies.columns:
                        dummies[dummy_col] = 0.0
                # Reorder columns consistently
                dummies = dummies[sorted(dummies.columns)]
                X_encoded = X_encoded.drop(columns=[col])
                X_encoded = pd.concat([X_encoded, dummies], axis=1)
        
        self.feature_names_ = list(X_encoded.columns)
        return X_encoded.values.astype(float)
    
    def get_feature_names_out(self):
        return self.feature_names_


class Scaler(BaseEstimator, TransformerMixin):
    """Feature scaling (standard, minmax, robust)."""
    
    def __init__(self, method: Literal["standard", "minmax", "robust"] = "standard"):
        self.method = method
        self.params_ = {}
    
    def fit(self, X: np.ndarray, y=None):
        if self.method == "standard":
            self.params_["mean"] = np.mean(X, axis=0)
            self.params_["std"] = np.std(X, axis=0)
            self.params_["std"][self.params_["std"] == 0] = 1.0
        elif self.method == "minmax":
            self.params_["min"] = np.min(X, axis=0)
            self.params_["max"] = np.max(X, axis=0)
            range_ = self.params_["max"] - self.params_["min"]
            range_[range_ == 0] = 1.0
        elif self.method == "robust":
            self.params_["median"] = np.median(X, axis=0)
            q75 = np.percentile(X, 75, axis=0)
            q25 = np.percentile(X, 25, axis=0)
            iqr = q75 - q25
            iqr[iqr == 0] = 1.0
            self.params_["iqr"] = iqr
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.method == "standard":
            return (X - self.params_["mean"]) / self.params_["std"]
        elif self.method == "minmax":
            return (X - self.params_["min"]) / (self.params_["max"] - self.params_["min"])
        elif self.method == "robust":
            return (X - self.params_["median"]) / self.params_["iqr"]
        return X
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.method == "standard":
            return X * self.params_["std"] + self.params_["mean"]
        elif self.method == "minmax":
            return X * (self.params_["max"] - self.params_["min"]) + self.params_["min"]
        elif self.method == "robust":
            return X * self.params_["iqr"] + self.params_["median"]
        return X


class OutlierRemover(BaseEstimator, TransformerMixin):
    """Remove outliers using IQR or Z-score method."""
    
    def __init__(self, method: Literal["iqr", "zscore"] = "iqr", threshold: float = 3.0):
        self.method = method
        self.threshold = threshold
        self.bounds_ = {}
    
    def fit(self, X: np.ndarray, y=None):
        if self.method == "iqr":
            q75 = np.percentile(X, 75, axis=0)
            q25 = np.percentile(X, 25, axis=0)
            iqr = q75 - q25
            self.bounds_["lower"] = q25 - 1.5 * iqr
            self.bounds_["upper"] = q75 + 1.5 * iqr
        elif self.method == "zscore":
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            std[std == 0] = 1.0
            self.bounds_["lower"] = mean - self.threshold * std
            self.bounds_["upper"] = mean + self.threshold * std
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        mask = np.all((X >= self.bounds_["lower"]) & (X <= self.bounds_["upper"]), axis=1)
        return X[mask]
    
    def get_mask(self, X: np.ndarray) -> np.ndarray:
        return np.all((X >= self.bounds_["lower"]) & (X <= self.bounds_["upper"]), axis=1)


def handle_missing_values(
    df: pd.DataFrame,
    strategy: Literal["drop", "mean", "median", "mode"] = "median",
    columns: Optional[list[str]] = None
) -> pd.DataFrame:
    """Handle missing values in DataFrame."""
    df = df.copy()
    cols = columns or df.columns.tolist()
    
    for col in cols:
        if col not in df.columns:
            continue
        if df[col].isna().sum() == 0:
            continue
        
        if strategy == "drop":
            df = df.dropna(subset=[col])
        elif strategy == "mean" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == "median" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        elif strategy == "mode":
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "")
    
    return df


def create_preprocessing_pipeline(config: PreprocessingConfig) -> list[tuple[str, BaseEstimator]]:
    """Create preprocessing pipeline steps."""
    steps = []
    
    # Feature selection
    if config.feature_selection:
        steps.append(("variance_filter", FeatureSelector(threshold=config.variance_threshold)))
    
    # Scaling
    steps.append(("scaler", Scaler(method=config.scaling)))
    
    # Outlier removal
    if config.remove_outliers:
        steps.append(("outlier_remover", OutlierRemover(
            method=config.outlier_method, 
            threshold=config.outlier_threshold
        )))
    
    return steps


def preprocess_dataframe(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    target_columns: Optional[list[str]] = None
) -> tuple[np.ndarray, list[str], dict]:
    """
    Full preprocessing pipeline for DataFrame.
    
    Returns (X_processed, feature_names, preprocessing_info).
    """
    df = df.copy()
    preprocessing_info = {}
    
    # Handle missing values
    df = handle_missing_values(df, config.missing_strategy)
    preprocessing_info["missing_handled"] = True
    
    # Separate categorical and numerical
    cat_cols = [c for c in config.categorical_features if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    # Encode categoricals
    if cat_cols:
        encoder = CategoricalEncoder(cat_cols)
        X_cat = encoder.fit_transform(df[cat_cols])
        cat_feature_names = encoder.get_feature_names_out()
    else:
        X_cat = np.empty((len(df), 0))
        cat_feature_names = []
    
    # Numerical features
    X_num = df[num_cols].values.astype(float)
    num_feature_names = num_cols
    
    # Combine
    if X_cat.size > 0:
        X = np.hstack([X_num, X_cat])
        feature_names = num_feature_names + cat_feature_names
    else:
        X = X_num
        feature_names = num_feature_names
    
    # Apply pipeline
    pipeline_steps = create_preprocessing_pipeline(config)
    for name, transformer in pipeline_steps:
        X = transformer.fit_transform(X)
        preprocessing_info[name] = transformer
    
    return X, feature_names, preprocessing_info