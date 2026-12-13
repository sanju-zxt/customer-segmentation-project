import json

with open('outputs/reports/segmentation_report.json') as f:
    report = json.load(f)

print('=' * 70)
print('SEGMENTATION REPORT')
print('=' * 70)
print(f'Algorithm: {report["algorithm"]}')
print(f'Total customers: {report["total_customers"]}')
print(f'Segments found: {report["n_segments"]}')
print(f'Silhouette score: {report["silhouette_score"]:.4f}')
print()
print('SEGMENT SIZES:')
for sid, size in report['global_stats']['segment_sizes'].items():
    pct = report['global_stats']['segment_percentages'][sid]
    print(f'  Segment {sid}: {size} customers ({pct:.1f}%)')
print()
print('TOP 5 FEATURE DRIVERS:')
for feat, score in sorted(report['feature_importance'].items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f'  {feat}: {score:.4f}')
print()
print('SEGMENT PROFILES:')
for p in report['segment_profiles']:
    print(f'\n--- {p["suggested_name"]} ({p["size"]} customers, {p["percentage"]:.1f}%) ---')
    print(f'  {p["description"][:200]}')
    if p['rfm_stats']:
        rfm = p['rfm_stats']
        r = rfm.get('recency', {}).get('mean', 0)
        f_ = rfm.get('frequency', {}).get('mean', 0)
        m = rfm.get('monetary', {}).get('mean', 0)
        print(f'  RFM: recency={r:.0f}d, frequency={f_:.1f}, monetary=${m:,.0f}')
    print('  Top distinguishing features:')
    for feat, z in p['top_features'][:3]:
        print(f'    {feat}: z={z:.2f}')

print()
print('=' * 70)
print('INSIGHTS SUMMARY')
print('=' * 70)
for ins in report['insights']:
    seg = f' (Segment {ins["segment_id"]})' if ins['segment_id'] is not None else ' (Global)'
    print(f'[{ins["type"].upper()}] {ins["title"]}{seg}')
    print(f'  {ins["description"][:150]}')
    print()