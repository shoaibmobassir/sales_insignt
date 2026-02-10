#!/usr/bin/env python3
"""
Script to run all notebooks and save outputs to the outputs folder.
"""

import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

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

# Create output directories
output_base = Path("outputs")
output_base.mkdir(exist_ok=True)
insights_dir = output_base / "insights"
visualizations_dir = output_base / "visualizations"
models_dir = output_base / "models"
insights_dir.mkdir(exist_ok=True)
visualizations_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)

def save_dataframe(df, filename, description=""):
    """Save dataframe to CSV in insights folder."""
    filepath = insights_dir / filename
    df.to_csv(filepath, index=False)
    print(f"  ✓ Saved {description} to {filepath}")

def save_json(data, filename, description=""):
    """Save data to JSON in insights folder."""
    filepath = insights_dir / filename
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif pd.isna(obj):
            return None
        return obj
    
    serializable_data = convert_to_serializable(data)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_data, f, indent=2, default=str)
    print(f"  ✓ Saved {description} to {filepath}")

def main():
    print("=" * 80)
    print("RUNNING ALL NOTEBOOKS AND GENERATING OUTPUTS")
    print("=" * 80)
    
    # Load data
    print("\n[1/5] Loading data...")
    config = load_config()
    df = load_sales_data()
    print(f"  ✓ Loaded {len(df)} deals")
    
    # Part 2: EDA Analysis
    print("\n[2/5] Running EDA Analysis (Part 2)...")
    
    # Data quality summary
    summary = get_data_summary(df)
    save_json(summary, "01_data_quality_summary.json", "Data quality summary")
    
    # Quarterly win rates
    quarterly_win_rates = df.groupby('created_year_quarter').agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    quarterly_win_rates.columns = ['Quarter', 'Total_Deals', 'Won_Deals']
    quarterly_win_rates['Win_Rate'] = quarterly_win_rates['Won_Deals'] / quarterly_win_rates['Total_Deals']
    quarterly_win_rates['Win_Rate_Pct'] = quarterly_win_rates['Win_Rate'] * 100
    save_dataframe(quarterly_win_rates, "02_quarterly_win_rates.csv", "Quarterly win rates")
    
    # Win rate by dimension
    for dimension in ['industry', 'region', 'product_type', 'lead_source']:
        wr_df = calculate_win_rate_by_dimension(df, dimension, min_samples=20)
        if len(wr_df) > 0:
            save_dataframe(wr_df, f"03_win_rate_by_{dimension}.csv", f"Win rate by {dimension}")
    
    # Rep performance
    rep_perf = calculate_win_rate_by_dimension(df, 'sales_rep_id', min_samples=20)
    save_dataframe(rep_perf, "04_sales_rep_performance.csv", "Sales rep performance")
    
    # Velocity metrics
    velocity_metrics = calculate_deal_velocity_metrics(df)
    save_json(velocity_metrics, "05_deal_velocity_metrics.json", "Deal velocity metrics")
    
    # Business Insights
    print("\n[3/5] Generating Business Insights...")
    
    recent_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[-2:]
    )].copy()
    earlier_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[:-2]
    )].copy()
    
    # Insight 1: Segment performance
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
    save_dataframe(segment_comparison, "06_segment_performance_comparison.csv", 
                   "Segment performance comparison")
    
    # Insight 2: Sales cycle
    cycle_by_quarter = df.groupby('created_year_quarter').agg({
        'sales_cycle_days': 'mean',
        'outcome': 'count'
    }).reset_index()
    cycle_by_quarter.columns = ['Quarter', 'Avg_Cycle_Days', 'Deal_Count']
    cycle_by_quarter = cycle_by_quarter[cycle_by_quarter['Deal_Count'] >= 20]
    save_dataframe(cycle_by_quarter, "07_sales_cycle_by_quarter.csv", 
                   "Sales cycle by quarter")
    
    # Insight 3: Rep performance disparities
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
    save_dataframe(rep_comparison, "08_rep_performance_comparison.csv", 
                   "Rep performance comparison")
    
    # Custom Metrics
    print("\n[4/5] Calculating Custom Metrics...")
    
    overall_health = calculate_pipeline_health_score(df)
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
    save_dataframe(health_trend, "09_pipeline_health_score.csv", "Pipeline health score")
    
    stage_efficiency = calculate_stage_conversion_efficiency(df, 'deal_stage')
    save_json(stage_efficiency, "10_stage_conversion_efficiency.json", 
              "Stage conversion efficiency")
    
    # Part 3: Win Rate Driver Analysis
    print("\n[5/5] Running Win Rate Driver Analysis (Part 3)...")
    
    analyzer = WinRateAnalyzer(random_seed=config['modeling']['random_seed'])
    df_prepared = analyzer.prepare_features(df)
    
    # Statistical analysis
    stats_results = analyzer.statistical_analysis(df_prepared)
    save_json(stats_results, "11_statistical_analysis_results.json", 
              "Statistical analysis results")
    
    # Prepare features for modeling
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
    
    # Train models
    model_results = analyzer.train_models(X, y, test_size=config['modeling']['test_size'])
    save_json(model_results, "12_model_performance.json", "Model performance metrics")
    
    # Feature importance
    feature_importance = analyzer.get_feature_importance()
    save_dataframe(feature_importance, "13_feature_importance.csv", "Feature importance")
    
    # Generate actionable insights
    try:
        analysis_results = analyzer.analyze_drivers(df)
        insights = analyzer.generate_actionable_insights(analysis_results, df)
    except Exception as e:
        print(f"  Note: Full analysis encountered an issue: {e}")
        insights = analyzer.generate_actionable_insights({
            'feature_importance': feature_importance,
            'statistical_tests': stats_results
        }, df)
    
    save_json(insights, "14_actionable_insights.json", "Actionable insights")
    
    # Create summary report
    print("\n[6/6] Creating Summary Report...")
    summary_report = {
        "analysis_date": datetime.now().isoformat(),
        "data_summary": {
            "total_deals": len(df),
            "date_range": {
                "start": str(df['created_date'].min()),
                "end": str(df['created_date'].max())
            },
            "overall_win_rate": float((df['outcome'] == 'Won').mean()),
            "win_rate_pct": float((df['outcome'] == 'Won').mean() * 100)
        },
        "key_insights": {
            "top_declining_segment": {
                "industry": segment_comparison.iloc[0]['industry'] if len(segment_comparison) > 0 else None,
                "region": segment_comparison.iloc[0]['region'] if len(segment_comparison) > 0 else None,
                "win_rate_change": float(segment_comparison.iloc[0]['win_rate_change']) if len(segment_comparison) > 0 else None
            },
            "pipeline_health_score": float(overall_health),
            "stage_conversion_efficiency": float(stage_efficiency.get('overall', 0) * 100),
            "top_driver": feature_importance.iloc[0]['feature'] if len(feature_importance) > 0 else None
        },
        "model_performance": {
            "logistic_regression_accuracy": float(model_results['logistic_regression']['accuracy']),
            "random_forest_accuracy": float(model_results['random_forest']['accuracy'])
        },
        "output_files": {
            "insights": [f.name for f in insights_dir.glob("*")],
            "visualizations": [f.name for f in visualizations_dir.glob("*")],
            "models": [f.name for f in models_dir.glob("*")]
        }
    }
    save_json(summary_report, "00_summary_report.json", "Summary report")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {output_base.absolute()}")
    print(f"  - Insights: {insights_dir.absolute()}")
    print(f"  - Visualizations: {visualizations_dir.absolute()}")
    print(f"  - Models: {models_dir.absolute()}")
    print(f"\nTotal files generated: {len(list(insights_dir.glob('*')))}")

if __name__ == "__main__":
    main()
