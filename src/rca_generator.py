"""
Root Cause Analysis (RCA) Generator Module

Generates comprehensive root cause analysis for win rate issues.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from pathlib import Path
import json
from datetime import datetime

from src.metrics import calculate_win_rate_by_dimension


def generate_root_cause_analysis(
    df: pd.DataFrame,
    df_prepared: pd.DataFrame,
    trained_models: Dict,
    best_model_name: str,
    feature_cols: List[str],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_test_scaled: np.ndarray,
    comparison_df: pd.DataFrame
) -> Dict:
    """Generate comprehensive root cause analysis."""
    
    rca = {
        'analysis_date': datetime.now().isoformat(),
        'best_model': best_model_name,
        'feature_level_analysis': {},
        'segment_level_analysis': {},
        'temporal_analysis': {},
        'top_contributors_to_decline': [],
        'actionable_recommendations': []
    }
    
    # Get best model
    best_model_obj = trained_models[best_model_name]['model']
    
    # Feature-level analysis using feature importance
    feature_importance_dict = {}
    
    # Get feature importance from best model
    if hasattr(best_model_obj, 'feature_importances_'):
        importances = best_model_obj.feature_importances_
        feature_importance_dict = dict(zip(feature_cols, importances))
    elif hasattr(best_model_obj, 'coef_'):
        # For linear models, use absolute coefficients
        coef = np.abs(best_model_obj.coef_[0])
        feature_importance_dict = dict(zip(feature_cols, coef))
    
    # Sort by importance
    sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Analyze each top feature
    for feature_name, importance_score in sorted_features[:15]:
        if feature_name not in df_prepared.columns:
            continue
            
        feature_analysis = {
            'feature': feature_name,
            'importance_score': float(importance_score),
            'win_rate_by_value': {},
            'impact_on_outcome': 'unknown',
            'recommendation': ''
        }
        
        # Calculate win rate by feature value
        if feature_name in df.columns:
            wr_by_value = calculate_win_rate_by_dimension(df, feature_name, min_samples=5)
            if len(wr_by_value) > 0:
                feature_analysis['win_rate_by_value'] = wr_by_value.to_dict('records')
                
                # Identify worst performing values
                worst_value = wr_by_value.iloc[-1]
                best_value = wr_by_value.iloc[0]
                
                feature_analysis['worst_performing_value'] = {
                    'value': worst_value[feature_name],
                    'win_rate': float(worst_value['win_rate']),
                    'deals': int(worst_value['total_deals'])
                }
                feature_analysis['best_performing_value'] = {
                    'value': best_value[feature_name],
                    'win_rate': float(best_value['win_rate']),
                    'deals': int(best_value['total_deals'])
                }
                
                # Calculate impact
                wr_diff = worst_value['win_rate'] - best_value['win_rate']
                if wr_diff < -0.15:
                    feature_analysis['impact_on_outcome'] = 'high_negative'
                    feature_analysis['recommendation'] = f"Critical: {worst_value[feature_name]} shows {worst_value['win_rate']*100:.1f}% win rate vs {best_value['win_rate']*100:.1f}% for {best_value[feature_name]}. Immediate action required."
                elif wr_diff < -0.10:
                    feature_analysis['impact_on_outcome'] = 'medium_negative'
                    feature_analysis['recommendation'] = f"Significant: {worst_value[feature_name]} underperforms by {abs(wr_diff)*100:.1f}pp. Review and optimize."
                else:
                    feature_analysis['impact_on_outcome'] = 'low_negative'
                    feature_analysis['recommendation'] = f"Monitor: {worst_value[feature_name]} shows lower performance. Investigate root causes."
        
        rca['feature_level_analysis'][feature_name] = feature_analysis
    
    # Segment-level analysis
    print("  Analyzing segment combinations...")
    for dim1, dim2 in [('industry', 'region'), ('product_type', 'lead_source')]:
        if dim1 in df.columns and dim2 in df.columns:
            segment_wr = df.groupby([dim1, dim2]).agg({
                'outcome': ['count', lambda x: (x == 'Won').sum()]
            }).reset_index()
            segment_wr.columns = [dim1, dim2, 'total', 'won']
            segment_wr['win_rate'] = segment_wr['won'] / segment_wr['total']
            segment_wr = segment_wr[segment_wr['total'] >= 10].sort_values('win_rate')
            
            if len(segment_wr) > 0:
                worst_segment = segment_wr.iloc[0]
                best_segment = segment_wr.iloc[-1]
                
                rca['segment_level_analysis'][f'{dim1}_{dim2}'] = {
                    'worst_segment': {
                        dim1: worst_segment[dim1],
                        dim2: worst_segment[dim2],
                        'win_rate': float(worst_segment['win_rate']),
                        'deals': int(worst_segment['total'])
                    },
                    'best_segment': {
                        dim1: best_segment[dim1],
                        dim2: best_segment[dim2],
                        'win_rate': float(best_segment['win_rate']),
                        'deals': int(best_segment['total'])
                    },
                    'recommendation': f"Focus on improving {worst_segment[dim1]} + {worst_segment[dim2]} segment (WR: {worst_segment['win_rate']*100:.1f}%)"
                }
    
    # Temporal analysis
    print("  Analyzing temporal trends...")
    if 'created_year_quarter' in df.columns:
        quarters = sorted(df['created_year_quarter'].unique())
        if len(quarters) >= 2:
            recent_q = quarters[-2:]
            earlier_q = quarters[:-2] if len(quarters) > 2 else [quarters[0]]
            
            recent_df = df[df['created_year_quarter'].isin(recent_q)]
            earlier_df = df[df['created_year_quarter'].isin(earlier_q)]
            
            recent_wr = (recent_df['outcome'] == 'Won').mean()
            earlier_wr = (earlier_df['outcome'] == 'Won').mean()
            wr_change = recent_wr - earlier_wr
            
            rca['temporal_analysis'] = {
                'recent_periods': recent_q,
                'earlier_periods': earlier_q,
                'recent_win_rate': float(recent_wr),
                'earlier_win_rate': float(earlier_wr),
                'win_rate_change': float(wr_change),
                'win_rate_change_pct': float(wr_change / earlier_wr * 100) if earlier_wr > 0 else 0,
                'trend': 'declining' if wr_change < 0 else 'improving'
            }
            
            # Identify which features changed most
            feature_changes = {}
            for feature in ['industry', 'region', 'product_type', 'lead_source']:
                if feature in df.columns:
                    recent_dist = recent_df[feature].value_counts(normalize=True)
                    earlier_dist = earlier_df[feature].value_counts(normalize=True)
                    
                    common_values = set(recent_dist.index) & set(earlier_dist.index)
                    if common_values:
                        max_change = max([
                            abs(recent_dist.get(v, 0) - earlier_dist.get(v, 0))
                            for v in common_values
                        ])
                        feature_changes[feature] = float(max_change)
            
            rca['temporal_analysis']['feature_distribution_changes'] = feature_changes
    
    # Top contributors to decline
    print("  Identifying top contributors to decline...")
    contributors = []
    
    for feature_name, importance_score in sorted_features[:10]:
        if feature_name in rca['feature_level_analysis']:
            fa = rca['feature_level_analysis'][feature_name]
            if 'worst_performing_value' in fa:
                worst = fa['worst_performing_value']
                best = fa['best_performing_value']
                impact = (worst['win_rate'] - best['win_rate']) * importance_score
                
                contributors.append({
                    'feature': feature_name,
                    'worst_value': worst['value'],
                    'worst_win_rate': worst['win_rate'],
                    'best_win_rate': best['win_rate'],
                    'impact_score': float(impact),
                    'deals_affected': worst['deals'],
                    'reason': f"{worst['value']} has {worst['win_rate']*100:.1f}% win rate (vs {best['win_rate']*100:.1f}% best)"
                })
    
    contributors.sort(key=lambda x: abs(x['impact_score']), reverse=True)
    rca['top_contributors_to_decline'] = contributors[:10]
    
    # Generate actionable recommendations
    print("  Generating actionable recommendations...")
    recommendations = []
    
    if rca['top_contributors_to_decline']:
        top_contributor = rca['top_contributors_to_decline'][0]
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Feature Optimization',
            'issue': f"{top_contributor['feature']} = {top_contributor['worst_value']}",
            'impact': f"Win rate {top_contributor['worst_win_rate']*100:.1f}% (vs {top_contributor['best_win_rate']*100:.1f}% best)",
            'action': f"Immediate review of {top_contributor['feature']} = {top_contributor['worst_value']} deals. Analyze why this segment underperforms.",
            'expected_improvement': f"Improving this segment to average could increase overall win rate by ~{abs(top_contributor['impact_score'])*100:.2f}pp"
        })
    
    for segment_key, segment_data in rca['segment_level_analysis'].items():
        worst = segment_data['worst_segment']
        if worst['win_rate'] < 0.45:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Segment Optimization',
                'issue': f"{segment_key}: {worst.get('industry', worst.get('product_type', ''))} + {worst.get('region', worst.get('lead_source', ''))}",
                'impact': f"Win rate {worst['win_rate']*100:.1f}% with {worst['deals']} deals",
                'action': f"Develop targeted strategy for {segment_key} segment. Review competitive positioning, pricing, and sales approach.",
                'expected_improvement': f"Improving this segment to 50% win rate would add ~{worst['deals'] * 0.05:.0f} more wins"
            })
    
    if rca['temporal_analysis'].get('trend') == 'declining':
        wr_change = rca['temporal_analysis']['win_rate_change']
        recommendations.append({
            'priority': 'CRITICAL',
            'category': 'Temporal Trend',
            'issue': f"Win rate declined by {abs(wr_change)*100:.1f}pp from {rca['temporal_analysis']['earlier_periods']} to {rca['temporal_analysis']['recent_periods']}",
            'impact': f"Current win rate: {rca['temporal_analysis']['recent_win_rate']*100:.1f}%",
            'action': "Urgent: Investigate what changed. Review competitive landscape, product-market fit, sales process, and rep training.",
            'expected_improvement': f"Reversing this trend could restore {abs(wr_change)*100:.1f}pp win rate"
        })
    
    rca['actionable_recommendations'] = recommendations
    
    return rca


def generate_rca_markdown_report(rca_results: Dict, output_path: Path, best_model_name: str):
    """Generate a markdown report from RCA results."""
    
    md_content = f"""# Root Cause Analysis (RCA) Report

**Generated:** {rca_results['analysis_date']}  
**Best Model:** {best_model_name}

---

## Executive Summary

This report identifies the root causes of win rate decline and provides actionable recommendations.

### Key Findings

"""
    
    if 'temporal_analysis' in rca_results and rca_results['temporal_analysis']:
        ta = rca_results['temporal_analysis']
        md_content += f"""
**Win Rate Trend:**
- Recent Periods ({', '.join(ta['recent_periods'])}): {ta['recent_win_rate']*100:.1f}%
- Earlier Periods ({', '.join(ta['earlier_periods'])}): {ta['earlier_win_rate']*100:.1f}%
- **Change:** {ta['win_rate_change']*100:+.1f} percentage points ({ta['win_rate_change_pct']:+.1f}%)
- **Trend:** {'🔴 DECLINING' if ta['trend'] == 'declining' else '🟢 IMPROVING'}

"""
    
    if rca_results['top_contributors_to_decline']:
        md_content += "\n## Top 10 Contributors to Win Rate Decline\n\n"
        md_content += "| Rank | Feature | Worst Value | Win Rate | Impact Score | Deals Affected |\n"
        md_content += "|------|---------|-------------|----------|--------------|----------------|\n"
        
        for idx, contrib in enumerate(rca_results['top_contributors_to_decline'][:10], 1):
            md_content += f"| {idx} | {contrib['feature']} | {contrib['worst_value']} | {contrib['worst_win_rate']*100:.1f}% | {contrib['impact_score']:.4f} | {contrib['deals_affected']} |\n"
    
    md_content += "\n## Feature-Level Root Cause Analysis\n\n"
    
    sorted_features = sorted(
        rca_results['feature_level_analysis'].items(),
        key=lambda x: x[1]['importance_score'],
        reverse=True
    )[:15]
    
    for feature_name, analysis in sorted_features:
        md_content += f"### {feature_name}\n\n"
        md_content += f"**Importance Score:** {analysis['importance_score']:.4f}\n\n"
        
        if 'worst_performing_value' in analysis:
            worst = analysis['worst_performing_value']
            best = analysis['best_performing_value']
            md_content += f"- **Worst Performing:** {worst['value']} (Win Rate: {worst['win_rate']*100:.1f}%, Deals: {worst['deals']})\n"
            md_content += f"- **Best Performing:** {best['value']} (Win Rate: {best['win_rate']*100:.1f}%, Deals: {best['deals']})\n"
            md_content += f"- **Impact:** {analysis['impact_on_outcome']}\n\n"
            md_content += f"**Recommendation:** {analysis['recommendation']}\n\n"
    
    if rca_results['segment_level_analysis']:
        md_content += "\n## Segment-Level Analysis\n\n"
        for segment_key, segment_data in rca_results['segment_level_analysis'].items():
            worst = segment_data['worst_segment']
            best = segment_data['best_segment']
            md_content += f"### {segment_key}\n\n"
            md_content += f"**Worst Segment:** {worst}\n"
            md_content += f"**Best Segment:** {best}\n"
            md_content += f"**Recommendation:** {segment_data['recommendation']}\n\n"
    
    if rca_results['actionable_recommendations']:
        md_content += "\n## Actionable Recommendations\n\n"
        
        for idx, rec in enumerate(rca_results['actionable_recommendations'], 1):
            priority_emoji = {'CRITICAL': '🔴', 'HIGH': '🟠', 'MEDIUM': '🟡', 'LOW': '🟢'}.get(rec['priority'], '⚪')
            md_content += f"### {idx}. {priority_emoji} [{rec['priority']}] {rec['category']}\n\n"
            md_content += f"**Issue:** {rec['issue']}\n\n"
            md_content += f"**Impact:** {rec['impact']}\n\n"
            md_content += f"**Action:** {rec['action']}\n\n"
            md_content += f"**Expected Improvement:** {rec['expected_improvement']}\n\n"
            md_content += "---\n\n"
    
    with open(output_path, 'w') as f:
        f.write(md_content)
