# Customer Segmentation Project

Segment customers based on behavior and demographics using clustering algorithms.

## Project Structure

```
customer-segmentation-project/
├── config.yaml                 # Project configuration
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   ├── raw/                    # Raw input data
│   ├── processed/              # Cleaned/transformed data
│   └── sample/                 # Sample datasets
├── notebooks/
│   ├── 01_explore.ipynb        # Data exploration
│   ├── 02_preprocess.ipynb     # Feature engineering
│   ├── 03_cluster.ipynb        # Clustering experiments
│   └── 04_visualize.ipynb      # Segment visualization
├── src/
│   ├── __init__.py
│   ├── clustering/             # Pure-Python clustering implementations
│   │   ├── __init__.py
│   │   ├── kmeans.py           # K-Means clustering
│   │   ├── dbscan.py           # DBSCAN clustering
│   │   ├── hierarchical.py     # Agglomerative clustering
│   │   ├── metrics.py          # Evaluation metrics (silhouette, inertia, etc.)
│   │   └── preprocessing.py    # Scaling, encoding, feature selection
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── segment_profiler.py # Segment profiling & characterization
│   │   └── insights.py         # Automated insight generation
│   └── viz/
│       ├── __init__.py
│       ├── plots.py            # Matplotlib/Seaborn plots
│       └── interactive.py      # Plotly interactive visualizations
├── scripts/
│   ├── generate_sample_data.py # Synthetic customer data generator
│   ├── run_pipeline.py         # End-to-end pipeline
│   └── export_results.py       # Export segment assignments
├── outputs/
│   ├── models/                 # Saved cluster models
│   ├── plots/                  # Generated visualizations
│   └── reports/                # Segment reports
└── tests/
    ├── test_clustering.py
    ├── test_preprocessing.py
    └── test_metrics.py
```

## Quick Start

### Windows (PowerShell)

```powershell
cd C:\Users\Sanju\Projects\customer-segmentation-project
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\generate_sample_data.py
.\.venv\Scripts\python.exe scripts\run_pipeline.py
```

### macOS / Linux (bash)

```bash
cd /path/to/customer-segmentation-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_sample_data.py
python scripts/run_pipeline.py
```

## What It Does

1. **Data Generation** - Creates realistic synthetic customer data with demographics, purchase behavior, engagement metrics
2. **Preprocessing** - Handles missing values, encodes categoricals, scales features, selects relevant features
3. **Clustering** - Runs multiple algorithms (K-Means, DBSCAN, Hierarchical) with automatic k-selection via elbow/silhouette
4. **Profiling** - Characterizes each segment with statistics, naming, and business interpretation
5. **Visualization** - Generates static (matplotlib/seaborn) and interactive (plotly) charts
6. **Insights** - Produces automated segment insights for marketing/actions
6. **Export** - Saves segment assignments, model artifacts, and reports

## Algorithms Implemented (Pure Python/NumPy/SciPy)

| Algorithm | File | Key Features |
|-----------|------|--------------|
| K-Means | `src/clustering/kmeans.py` | K-Means++, elbow method, silhouette optimization, multiple restarts |
| DBSCAN | `src/clustering/dbscan.py` | Epsilon/MinPts tuning, noise handling, cluster extraction |
| Agglomerative | `src/clustering/hierarchical.py` | Ward/complete/average linkage, dendrogram support |
| Metrics | `src/clustering/metrics.py` | Silhouette, Calinski-Harabasz, Davies-Bouldin, inertia |

All implementations use only NumPy/SciPy - no compiled extensions required.

## Sample Data

The generator creates ~10,000 customers with features:
- **Demographics**: age, gender, income, location, family_size
- **Behavioral**: recency, frequency, monetary (RFM), avg_order_value, categories_purchased
- **Engagement**: email_opens, clicks, app_sessions, support_tickets
- **Derived**: customer_lifetime_value, churn_risk_score, loyalty_tier

## Outputs

- `outputs/models/` - Pickled cluster models + preprocessing pipelines
- `outputs/plots/` - PNG/HTML visualizations (segment scatter, profiles, dendrograms)
- `outputs/reports/` - Markdown segment profiles with business recommendations
- `data/processed/segments.csv` - Customer ID + segment assignment + probabilities

## Requirements

- Python 3.10+
- numpy, pandas, scipy, matplotlib, seaborn, plotly, pyyaml
- No compiled extensions (works under Application Control policies)

## Configuration

Edit `config.yaml` to customize:
- Clustering algorithms and hyperparameter ranges
- Feature selection / weighting
- Visualization themes and output paths
- Segment naming conventions