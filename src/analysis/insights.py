"""Automated insight generation for customer segments."""

from __future__ import annotations

from typing import Optional
from dataclasses import dataclass, field
from .segment_profiler import SegmentationReport, SegmentProfile


@dataclass
class Insight:
    """Single insight about a segment or the overall segmentation."""
    type: str                    # 'opportunity', 'risk', 'characteristic', 'recommendation'
    segment_id: Optional[int]    # None for global insights
    title: str
    description: str
    priority: int                # 1=high, 2=medium, 3=low
    metric_value: Optional[float] = None
    supporting_data: dict = field(default_factory=dict)


def generate_insights(report: SegmentationReport) -> list[Insight]:
    """Generate automated insights from segmentation report."""
    insights = []
    
    # Global insights
    insights.extend(_global_insights(report))
    
    # Per-segment insights
    for profile in report.segment_profiles:
        insights.extend(_segment_insights(profile, report))
    
    # Sort by priority
    insights.sort(key=lambda x: (x.priority, -x.metric_value if x.metric_value else 0))
    
    return insights


def _global_insights(report: SegmentationReport) -> list[Insight]:
    """Generate global insights about the segmentation."""
    insights = []
    
    # Segmentation quality
    if report.silhouette_score > 0.5:
        insights.append(Insight(
            type="characteristic",
            segment_id=None,
            title="Well-separated segments",
            description=f"Silhouette score of {report.silhouette_score:.3f} indicates good cluster separation.",
            priority=2,
            metric_value=report.silhouette_score
        ))
    elif report.silhouette_score < 0.2:
        insights.append(Insight(
            type="risk",
            segment_id=None,
            title="Poor segment separation",
            description=f"Silhouette score of {report.silhouette_score:.3f} suggests overlapping segments. Consider different features or algorithms.",
            priority=1,
            metric_value=report.silhouette_score
        ))
    
    # Segment balance
    sizes = [p.size for p in report.segment_profiles]
    total = report.total_customers
    max_pct = max(sizes) / total * 100
    min_pct = min(sizes) / total * 100
    
    if max_pct > 50:
        insights.append(Insight(
            type="risk",
            segment_id=None,
            title="Imbalanced segments",
            description=f"Largest segment contains {max_pct:.1f}% of customers. Consider adjusting clustering parameters.",
            priority=2,
            metric_value=max_pct
        ))
    
    if min_pct < 2:
        insights.append(Insight(
            type="risk",
            segment_id=None,
            title="Very small segment detected",
            description=f"Smallest segment contains only {min_pct:.1f}% of customers ({min(sizes)} customers). May not be actionable.",
            priority=2,
            metric_value=min_pct
        ))
    
    # Feature importance
    if report.feature_importance:
        top_features = sorted(report.feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
        insights.append(Insight(
            type="characteristic",
            segment_id=None,
            title="Key segmentation drivers",
            description=f"Top drivers: {', '.join([f'{f} ({s:.2f})' for f, s in top_features])}. These features most differentiate segments.",
            priority=2,
            supporting_data={"top_features": dict(top_features)}
        ))
    
    return insights


def _segment_insights(profile: SegmentProfile, report: SegmentationReport) -> list[Insight]:
    """Generate insights for a specific segment."""
    insights = []
    seg_id = profile.segment_id
    
    # Size-based insights
    if profile.percentage > 30:
        insights.append(Insight(
            type="opportunity",
            segment_id=seg_id,
            title="Large addressable segment",
            description=f"This segment represents {profile.percentage:.1f}% of customers. Prioritize marketing resources here.",
            priority=1,
            metric_value=profile.percentage
        ))
    elif profile.percentage < 5:
        insights.append(Insight(
            type="risk",
            segment_id=seg_id,
            title="Small niche segment",
            description=f"Only {profile.percentage:.1f}% of customers. Evaluate if targeted campaigns are cost-effective.",
            priority=2,
            metric_value=profile.percentage
        ))
    
    # RFM-based insights
    rfm = profile.rfm_stats
    if rfm:
        # High value
        if "monetary" in rfm and rfm["monetary"]["mean"] > 500:
            insights.append(Insight(
                type="opportunity",
                segment_id=seg_id,
                title="High-value customers",
                description=f"Average spend ${rfm['monetary']['mean']:.0f}. Focus on retention and upselling.",
                priority=1,
                metric_value=rfm["monetary"]["mean"]
            ))
        
        # At risk (high recency, low frequency)
        if "recency" in rfm and "frequency" in rfm:
            if rfm["recency"]["mean"] > 90 and rfm["frequency"]["mean"] < 3:
                insights.append(Insight(
                    type="risk",
                    segment_id=seg_id,
                    title="Churn risk",
                    description=f"High recency ({rfm['recency']['mean']:.0f} days) and low frequency ({rfm['frequency']['mean']:.1f}). Implement win-back campaigns.",
                    priority=1,
                    metric_value=rfm["recency"]["mean"]
                ))
        
        # Loyal/engaged
        if "frequency" in rfm and rfm["frequency"]["mean"] > 10:
            insights.append(Insight(
                type="opportunity",
                segment_id=seg_id,
                title="Loyal customers",
                description=f"High purchase frequency ({rfm['frequency']['mean']:.1f} orders). Ideal for loyalty programs and referrals.",
                priority=2,
                metric_value=rfm["frequency"]["mean"]
            ))
    
    # Distinguishing features
    if profile.top_features:
        top_feature, z_score = profile.top_features[0]
        clean_name = top_feature.replace("_", " ").title()
        if abs(z_score) > 2:
            direction = "significantly higher" if z_score > 0 else "significantly lower"
            insights.append(Insight(
                type="characteristic",
                segment_id=seg_id,
                title=f"Distinctive: {clean_name}",
                description=f"This segment has {direction} {clean_name} (z-score: {z_score:.2f}).",
                priority=2,
                metric_value=z_score
            ))
    
    # Demographics
    demo = profile.demographic_summary
    if demo:
        for col, info in demo.items():
            if info["type"] == "categorical" and info["top_pct"] > 70:
                insights.append(Insight(
                    type="characteristic",
                    segment_id=seg_id,
                    title=f"Homogeneous {col}",
                    description=f"{info['top_pct']:.0f%} are {info['top']}. Tailor messaging accordingly.",
                    priority=3,
                    metric_value=info["top_pct"]
                ))
    
    return insights


def generate_recommendations(insights: list[Insight]) -> list[dict]:
    """Convert insights to actionable recommendations."""
    recommendations = []
    
    for insight in insights:
        if insight.type == "opportunity":
            if insight.segment_id is not None:
                if "High-value" in insight.title:
                    recommendations.append({
                        "segment": insight.segment_id,
                        "action": "Retention & Upsell",
                        "description": "Implement VIP program, personalized offers, early access to new products",
                        "priority": "High"
                    })
                elif "Churn risk" in insight.title:
                    recommendations.append({
                        "segment": insight.segment_id,
                        "action": "Win-back Campaign",
                        "description": "Send re-engagement emails, special discounts, request feedback",
                        "priority": "High"
                    })
                elif "Loyal" in insight.title:
                    recommendations.append({
                        "segment": insight.segment_id,
                        "action": "Loyalty Program",
                        "description": "Points system, referral rewards, exclusive content",
                        "priority": "Medium"
                    })
                elif "Large" in insight.title:
                    recommendations.append({
                        "segment": insight.segment_id,
                        "action": "Mass Marketing",
                        "description": "Broad channel campaigns, brand awareness, seasonal promotions",
                        "priority": "Medium"
                    })
            else:
                recommendations.append({
                    "segment": "All",
                    "action": "Segmentation Strategy",
                    "description": "Use segment profiles to design targeted campaigns per segment",
                    "priority": "High"
                })
        
        elif insight.type == "risk":
            if insight.segment_id is not None:
                if "Small" in insight.title:
                    recommendations.append({
                        "segment": insight.segment_id,
                        "action": "Evaluate Viability",
                        "description": "Assess ROI of targeted campaigns; consider merging with similar segment",
                        "priority": "Low"
                    })
                elif "Imbalanced" in insight.title:
                    recommendations.append({
                        "segment": "All",
                        "action": "Rebalance Clustering",
                        "description": "Adjust algorithm parameters or feature weighting for more balanced segments",
                        "priority": "Medium"
                    })
    
    return recommendations


def format_insights_report(insights: list[Insight], recommendations: list[dict]) -> str:
    """Format insights and recommendations as Markdown report."""
    lines = ["# Customer Segmentation Insights\n"]
    
    # Group by type
    by_type = {}
    for ins in insights:
        by_type.setdefault(ins.type, []).append(ins)
    
    for type_name in ["opportunity", "risk", "characteristic", "recommendation"]:
        if type_name not in by_type:
            continue
        lines.append(f"## {type_name.title()}s\n")
        for ins in by_type[type_name]:
            seg_ref = f" (Segment {ins.segment_id})" if ins.segment_id is not None else " (Global)"
            lines.append(f"### {ins.title}{seg_ref}")
            lines.append(f"*Priority: {ins.priority}*  ")
            lines.append(f"{ins.description}\n")
    
    lines.append("---\n")
    lines.append("## Recommendations\n")
    for rec in recommendations:
        lines.append(f"**Segment {rec['segment']}**: {rec['action']}")
        lines.append(f"- {rec['description']}")
        lines.append(f"- Priority: {rec['priority']}\n")
    
    return "\n".join(lines)