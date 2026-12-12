"""Export segment assignments and model artifacts."""

from __future__ import annotations

import argparse
import pickle
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def load_model(model_path: Path) -> dict:
    """Load pickled model artifact."""
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def export_segments_csv(
    model_path: Path,
    input_data: Path,
    output_path: Path,
    include_probabilities: bool = True
):
    """Export segment assignments to CSV."""
    model = load_model(model_path)
    labels = model['labels']
    feature_names = model['feature_names']
    
    # Load original data to get customer IDs
    df = pd.read_csv(input_data) if input_data.suffix == '.csv' else pd.read_excel(input_data)
    
    # Build output
    out_df = pd.DataFrame({
        'customer_id': df['customer_id'] if 'customer_id' in df.columns else range(len(labels)),
        'segment': labels
    })
    
    # Add segment name if available
    if 'segment_names' in model:
        out_df['segment_name'] = out_df['segment'].map(model['segment_names'])
    
    # Add probabilities
    if include_probabilities and 'centroids' in model:
        from scipy.spatial.distance import cdist
        # Need to reconstruct features - load preprocessing info
        # For simplicity, skip if preprocessing not available
        pass
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Exported {len(out_df)} segment assignments to {output_path}")


def export_segment_profiles(
    model_path: Path,
    output_path: Path
):
    """Export segment profiles as JSON."""
    model = load_model(model_path)
    
    # This would need the full report - for now export what we have
    profiles = {
        'algorithm': model.get('algorithm'),
        'n_clusters': len(np.unique(model['labels'])),
        'cluster_sizes': pd.Series(model['labels']).value_counts().to_dict(),
        'feature_names': model['feature_names']
    }
    
    if 'centroids' in model:
        profiles['centroids'] = model['centroids'].tolist()
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(profiles, f, indent=2)
    print(f"Exported segment profiles to {output_path}")


def export_for_powerbi(
    model_path: Path,
    input_data: Path,
    output_dir: Path
):
    """Export files optimized for Power BI import."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model = load_model(model_path)
    labels = model['labels']
    
    df = pd.read_csv(input_data) if input_data.suffix == '.csv' else pd.read_excel(input_data)
    
    # Fact table: customer + segment
    fact_segments = pd.DataFrame({
        'customer_id': df['customer_id'] if 'customer_id' in df.columns else range(len(labels)),
        'segment_id': labels
    })
    fact_segments.to_csv(output_dir / 'Fact_CustomerSegments.csv', index=False)
    
    # Dimension table: segment profiles
    dim_segments = pd.DataFrame({
        'segment_id': range(len(np.unique(labels))),
        'segment_name': [f'Segment {i}' for i in range(len(np.unique(labels)))]
    })
    dim_segments.to_csv(output_dir / 'Dim_Segments.csv', index=False)
    
    # Customer attributes for slicing
    customer_attrs = df[['customer_id'] + [c for c in df.columns if c != 'customer_id']].copy()
    customer_attrs['segment_id'] = labels
    customer_attrs.to_csv(output_dir / 'Customer_Attributes.csv', index=False)
    
    print(f"Exported Power BI files to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Export segmentation results")
    parser.add_argument("--model", required=True, help="Path to model pickle file")
    parser.add_argument("--input", required=True, help="Original input data file")
    parser.add_argument("--output", default="outputs/exports", help="Output directory")
    parser.add_argument("--format", choices=['csv', 'json', 'powerbi', 'all'], default='all',
                        help="Export format")
    args = parser.parse_args()
    
    model_path = Path(args.model)
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.format in ('csv', 'all'):
        export_segments_csv(model_path, input_path, output_dir / "segments.csv")
    
    if args.format in ('json', 'all'):
        export_segment_profiles(model_path, output_dir / "segment_profiles.json")
    
    if args.format in ('powerbi', 'all'):
        export_for_powerbi(model_path, input_path, output_dir / "powerbi")
    
    print("Export complete!")


if __name__ == "__main__":
    main()