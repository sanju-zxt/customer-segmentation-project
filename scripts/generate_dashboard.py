"""Generate a self-contained web dashboard from pipeline outputs."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd


def generate_dashboard(output_dir: str = "outputs", template_path: str = "web/dashboard_template.html"):
    """Build outputs/dashboard.html from the latest pipeline run."""
    output_path = Path(output_dir)
    report_path = output_path / "reports" / "segmentation_report.json"
    segments_path = output_path / "processed" / "segments.csv"
    models_dir = output_path / "models"

    with open(report_path) as f:
        report = json.load(f)

    segments_df = pd.read_csv(segments_path)

    # Load all 3 models for comparison
    models = {}
    for algo in ['kmeans', 'dbscan', 'hierarchical']:
        p = models_dir / f"{algo}_model.pkl"
        if p.exists():
            with open(p, 'rb') as f:
                m = pickle.load(f)
            models[algo] = {
                'metrics': m.get('metrics', {}),
                'n_clusters': int(len(set(m['labels']))),
                'sizes': pd.Series(m['labels']).value_counts().sort_index().to_dict()
            }

    # Read template
    with open(template_path, encoding='utf-8') as f:
        html = f.read()

    # Inject data as JSON
    data_payload = {
        'report': report,
        'models': models,
        'segments_sample': segments_df.head(100).to_dict('records'),
        'segment_counts': segments_df['segment'].value_counts().sort_index().to_dict(),
        'plots': [p.name for p in (output_path / 'plots').glob('*.html')],
    }

    data_json = json.dumps(data_payload)
    html = html.replace('/*__DATA__*/', f'const DATA = {data_json};')

    out_path = output_path / "dashboard.html"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Dashboard written to {out_path} ({out_path.stat().st_size:,} bytes)")
    return str(out_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate web dashboard from outputs")
    parser.add_argument("--output", default="outputs", help="Outputs directory")
    parser.add_argument("--template", default="web/dashboard_template.html", help="HTML template")
    args = parser.parse_args()
    generate_dashboard(args.output, args.template)