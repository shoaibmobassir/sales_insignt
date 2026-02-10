#!/usr/bin/env python3
"""
Script to run the complete analysis and display results.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_sales_data, get_data_summary, load_config
from src.metrics import (
    calculate_pipeline_health_score,
    calculate_stage_conversion_efficiency,
    calculate_win_rate_by_dimension,
    calculate_deal_velocity_metrics
)
from src.win_rate_analyzer import WinRateAnalyzer

def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def main():
    print_section("PART 2: EXPLORATORY DATA ANALYSIS")
    
    # Load data
    config = load_config()
    df = load_sales_data()
    
    print(f"\nData loaded: {len(df)} deals")
    print(f"Date range: {df['created_date'].min()} to {df['created_date'].max()}")
    
    # Data quality summary
    summary = get_data_summary(df)
    print_section("DATA QUALITY SUMMARY")
    print(f"\nTotal Deals: {summary['total_deals']}")
    print(f"Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")
    print(f"\nOutcomes:")
    for outcome, count in summary['outcomes'].items():
        print(f"  {outcome}: {count} ({count/summary['total_deals']*100:.1f}%)")
    print(f"\nOverall Win Rate: {summary['win_rate']*100:.2f}%")
    
    # Quarterly win rates
    print_section("QUARTERLY WIN RATE TREND")
    quarterly_win_rates = df.groupby('created_year_quarter').agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    quarterly_win_rates.columns = ['Quarter', 'Total_Deals', 'Won_Deals']
    quarterly_win_rates['Win_Rate'] = quarterly_win_rates['Won_Deals'] / quarterly_win_rates['Total_Deals']
    quarterly_win_rates['Win_Rate_Pct'] = quarterly_win_rates['Win_Rate'] * 100
    print(quarterly_win_rates.to_string(index=False))
    
    if len(quarterly_win_rates) >= 2:
        first_q = quarterly_win_rates.iloc[0]['Win_Rate_Pct']
        last_q = quarterly_win_rates.iloc[-1]['Win_Rate_Pct']
        change = last_q - first_q
        print(f"\nChange from first to last quarter: {change:+.1f} percentage points")
    
    # Win rate by dimension
    print_section("WIN RATE BY INDUSTRY")
    industry_wr = calculate_win_rate_by_dimension(df, 'industry', min_samples=20)
    print(industry_wr[['industry', 'total_deals', 'win_rate']].to_string(index=False))
    
    print_section("WIN RATE BY REGION")
    region_wr = calculate_win_rate_by_dimension(df, 'region', min_samples=20)
    print(region_wr[['region', 'total_deals', 'win_rate']].to_string(index=False))
    
    print_section("WIN RATE BY PRODUCT TYPE")
    product_wr = calculate_win_rate_by_dimension(df, 'product_type', min_samples=20)
    print(product_wr[['product_type', 'total_deals', 'win_rate']].to_string(index=False))
    
    print_section("WIN RATE BY LEAD SOURCE")
    source_wr = calculate_win_rate_by_dimension(df, 'lead_source', min_samples=20)
    print(source_wr[['lead_source', 'total_deals', 'win_rate']].to_string(index=False))
    
    # Rep performance
    print_section("TOP 10 SALES REPS (by win rate)")
    rep_perf = calculate_win_rate_by_dimension(df, 'sales_rep_id', min_samples=20)
    print(rep_perf.head(10)[['sales_rep_id', 'total_deals', 'win_rate']].to_string(index=False))
    
    # Velocity metrics
    print_section("DEAL VELOCITY METRICS")
    velocity_metrics = calculate_deal_velocity_metrics(df)
    for metric, value in velocity_metrics.items():
        if 'days' in metric.lower():
            print(f"{metric}: {value:.1f} days")
        else:
            print(f"{metric}: {value:.2f}")
    
    # Business Insights
    print_section("INSIGHT 1: SEGMENT PERFORMANCE ANALYSIS")
    recent_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[-2:]
    )].copy()
    earlier_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[:-2]
    )].copy()
    
    recent_segments = recent_quarters.groupby(['industry', 'region']).agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    recent_segments.columns = ['industry', 'region', 'total', 'won']
    recent_segments['win_rate'] = recent_segments['won'] / recent_segments['total']
    recent_segments = recent_segments[recent_segments['total'] >= 10]
    
    earlier_segments = earlier_quarters.groupby(['industry', 'region']).agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    earlier_segments.columns = ['industry', 'region', 'total', 'won']
    earlier_segments['win_rate'] = earlier_segments['won'] / earlier_segments['total']
    earlier_segments = earlier_segments[earlier_segments['total'] >= 10]
    
    segment_comparison = recent_segments.merge(
        earlier_segments,
        on=['industry', 'region'],
        suffixes=('_recent', '_earlier'),
        how='inner'
    )
    segment_comparison['win_rate_change'] = (
        segment_comparison['win_rate_recent'] - segment_comparison['win_rate_earlier']
    ) * 100
    segment_comparison = segment_comparison.sort_values('win_rate_change')
    
    print("\nTop 5 Segments with Largest Win Rate Decline:")
    print(segment_comparison.head(5)[['industry', 'region', 'win_rate_recent', 
                                     'win_rate_earlier', 'win_rate_change']].to_string(index=False))
    
    print_section("INSIGHT 2: SALES CYCLE ELONGATION")
    cycle_by_quarter = df.groupby('created_year_quarter').agg({
        'sales_cycle_days': 'mean',
        'outcome': 'count'
    }).reset_index()
    cycle_by_quarter.columns = ['Quarter', 'Avg_Cycle_Days', 'Deal_Count']
    cycle_by_quarter = cycle_by_quarter[cycle_by_quarter['Deal_Count'] >= 20]
    
    if len(cycle_by_quarter) >= 2:
        first_cycle = cycle_by_quarter.iloc[0]['Avg_Cycle_Days']
        last_cycle = cycle_by_quarter.iloc[-1]['Avg_Cycle_Days']
        cycle_change = last_cycle - first_cycle
        cycle_change_pct = (cycle_change / first_cycle) * 100
        print(f"\nAverage Sales Cycle:")
        print(f"  First Quarter: {first_cycle:.1f} days")
        print(f"  Last Quarter: {last_cycle:.1f} days")
        print(f"  Change: {cycle_change:+.1f} days ({cycle_change_pct:+.1f}%)")
    
    print_section("INSIGHT 3: REP PERFORMANCE DISPARITIES")
    recent_rep_perf = calculate_win_rate_by_dimension(recent_quarters, 'sales_rep_id', min_samples=10)
    earlier_rep_perf = calculate_win_rate_by_dimension(earlier_quarters, 'sales_rep_id', min_samples=10)
    
    rep_comparison = recent_rep_perf.merge(
        earlier_rep_perf,
        on='sales_rep_id',
        suffixes=('_recent', '_earlier'),
        how='inner'
    )
    rep_comparison['win_rate_change'] = (
        rep_comparison['win_rate_recent'] - rep_comparison['win_rate_earlier']
    ) * 100
    rep_comparison = rep_comparison.sort_values('win_rate_change')
    
    print("\nTop 5 Reps with Largest Win Rate Decline:")
    print(rep_comparison.head(5)[['sales_rep_id', 'win_rate_recent', 
                                  'win_rate_earlier', 'win_rate_change']].to_string(index=False))
    
    # Custom Metrics
    print_section("CUSTOM METRIC 1: PIPELINE HEALTH SCORE")
    overall_health = calculate_pipeline_health_score(df)
    print(f"\nOverall Pipeline Health Score: {overall_health:.1f}/100")
    
    health_by_quarter = []
    for quarter in df['created_year_quarter'].unique():
        quarter_df = df[df['created_year_quarter'] == quarter]
        if len(quarter_df) >= 20:
            health = calculate_pipeline_health_score(quarter_df)
            health_by_quarter.append({
                'Quarter': quarter,
                'Health_Score': health,
                'Deal_Count': len(quarter_df)
            })
    
    health_trend = pd.DataFrame(health_by_quarter)
    if len(health_trend) > 0:
        print("\nPipeline Health Score by Quarter:")
        print(health_trend.to_string(index=False))
        if len(health_trend) >= 2:
            first_health = health_trend.iloc[0]['Health_Score']
            last_health = health_trend.iloc[-1]['Health_Score']
            health_change = last_health - first_health
            print(f"\nChange: {health_change:+.1f} points")
    
    print_section("CUSTOM METRIC 2: STAGE CONVERSION EFFICIENCY")
    overall_efficiency = calculate_stage_conversion_efficiency(df, 'deal_stage')
    print(f"\nOverall Stage Conversion Efficiency: {overall_efficiency.get('overall', 0)*100:.1f}%")
    print("\nStage-by-Stage Efficiency:")
    for stage_transition, efficiency in overall_efficiency.items():
        if stage_transition != 'overall':
            print(f"  {stage_transition}: {efficiency*100:.1f}%")
    
    # Part 3: Win Rate Driver Analysis
    print_section("PART 3: WIN RATE DRIVER ANALYSIS")
    
    analyzer = WinRateAnalyzer(random_seed=config['modeling']['random_seed'])
    df_prepared = analyzer.prepare_features(df)
    
    print("\nRunning statistical analysis...")
    stats_results = analyzer.statistical_analysis(df_prepared)
    
    print_section("STATISTICAL ANALYSIS RESULTS")
    print("\n### Significant Categorical Variables (p < 0.05) ###")
    for var, result in stats_results['categorical_tests'].items():
        if result['significant']:
            print(f"{var}: Chi-square={result['chi2']:.2f}, p={result['p_value']:.4f}")
    
    print("\n### Significant Continuous Variables (p < 0.05) ###")
    for var, result in stats_results['continuous_tests'].items():
        if result['significant']:
            print(f"{var}: Difference={result['difference']:.2f}, p={result['p_value']:.4f}")
    
    print("\nTraining models...")
    feature_cols = [
        'industry', 'region', 'product_type', 'lead_source',
        'sales_rep_id', 'deal_stage', 'deal_size_category',
        'sales_cycle_category', 'deal_amount', 'sales_cycle_days',
        'quarter', 'month', 'industry_region', 'product_lead_source'
    ]
    feature_cols = [col for col in feature_cols if col in df_prepared.columns]
    
    df_encoded = analyzer.encode_categorical_features(
        df_prepared[feature_cols + ['outcome']], 
        fit=True
    )
    
    X = df_encoded[feature_cols]
    y = (df_prepared['outcome'] == 'Won').astype(int)
    
    model_results = analyzer.train_models(X, y, test_size=config['modeling']['test_size'])
    
    print_section("MODEL PERFORMANCE")
    for model_name, metrics in model_results.items():
        print(f"\n### {model_name.upper().replace('_', ' ')} ###")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.3f}")
    
    print_section("TOP 15 FEATURE IMPORTANCE")
    feature_importance = analyzer.get_feature_importance()
    print(feature_importance.head(15).to_string(index=False))
    
    print_section("ACTIONABLE INSIGHTS")
    try:
        analysis_results = analyzer.analyze_drivers(df)
        insights = analyzer.generate_actionable_insights(analysis_results, df)
    except Exception as e:
        print(f"Note: Full analysis encountered an issue: {e}")
        print("Generating basic insights...")
        # Fallback to basic insights
        insights = analyzer.generate_actionable_insights({
            'feature_importance': feature_importance,
            'statistical_tests': stats_results
        }, df)
    
    print("\n### TOP 5 WIN RATE KILLERS ###")
    for i, killer in enumerate(insights['top_win_rate_killers'][:5], 1):
        print(f"\n{i}. {killer['factor']}: {killer['value']}")
        print(f"   Win Rate: {killer['win_rate']:.1f}%")
        print(f"   Impact: {killer['impact']}")
    
    print("\n### TOP 5 WIN RATE DRIVERS ###")
    for i, driver in enumerate(insights['top_win_rate_drivers'][:5], 1):
        print(f"\n{i}. {driver['factor']}: {driver['value']}")
        print(f"   Win Rate: {driver['win_rate']:.1f}%")
        print(f"   Impact: {driver['impact']}")
    
    print("\n### SALES REP COACHING RECOMMENDATIONS ###")
    for i, rec in enumerate(insights['rep_recommendations'][:5], 1):
        print(f"\n{i}. {rec['rep_id']}")
        print(f"   Win Rate: {rec['win_rate']:.1f}%")
        print(f"   Total Deals: {rec['deals']}")
        print(f"   Recommendation: {rec['recommendation']}")
    
    print_section("ANALYSIS COMPLETE")
    print("\nAll analyses have been completed successfully!")

if __name__ == "__main__":
    main()
