import pickle
import numpy as np
import pandas as pd

# K-Means model (found 7 clusters - better separation)
with open('outputs/models/kmeans_model.pkl', 'rb') as f:
    km = pickle.load(f)

labels = km['labels']
sizes = pd.Series(labels).value_counts().sort_index()
m = km['metrics']
print('K-MEANS RESULTS (k=7, best silhouette among k=2..10):')
print(f'  Metrics: silhouette={m["silhouette"]:.4f}, CH={m["calinski_harabasz"]:.1f}, DB={m["davies_bouldin"]:.3f}, inertia={m["inertia"]:,.0f}')
print()
print('  Cluster sizes:')
for label, size in sizes.items():
    print(f'    Cluster {label}: {size} customers ({size/len(labels)*100:.1f}%)')
print()
print('  Centroids shape:', km['centroids'].shape)
print('  Features used:', len(km['feature_names']))

print()
print('DBSCAN RESULTS:')
with open('outputs/models/dbscan_model.pkl', 'rb') as f:
    db = pickle.load(f)
m = db['metrics']
print(f'  eps=1.5, min_samples=10, clusters={m["n_clusters"]}, noise={len(db["labels"][db["labels"]==-1])}, silhouette={m["silhouette"]:.4f}')

print()
print('ALL GENERATED OUTPUT FILES:')
import os
for root, dirs, files in os.walk('outputs'):
    for file in sorted(files):
        path = os.path.join(root, file)
        size = os.path.getsize(path)
        print(f'  {path} ({size:,} bytes)')