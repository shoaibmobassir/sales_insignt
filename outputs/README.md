# SkyGeni Analysis Outputs

This folder contains all generated outputs from running the complete analysis pipeline.

## Folder Structure

- `insights/` - All analysis results, metrics, and insights (CSV and JSON files)
- `visualizations/` - Generated charts and plots (PNG files)
- `models/` - Trained model artifacts (when saved)

## Key Files

### Summary & Overview
- `00_summary_report.json` - Complete analysis summary with key findings

### Data Quality & Basic Metrics
- `01_data_quality_summary.json` - Data quality assessment
- `02_quarterly_win_rates.csv` - Win rate trends by quarter
- `05_deal_velocity_metrics.json` - Sales cycle and velocity metrics

### Win Rate Analysis by Dimension
- `03_win_rate_by_industry.csv` - Win rates by industry
- `03_win_rate_by_region.csv` - Win rates by region
- `03_win_rate_by_product_type.csv` - Win rates by product type
- `03_win_rate_by_lead_source.csv` - Win rates by lead source
- `04_sales_rep_performance.csv` - Individual rep performance

### Business Insights
- `06_segment_performance_comparison.csv` - Segment performance changes (recent vs earlier)
- `07_sales_cycle_by_quarter.csv` - Sales cycle trends
- `08_rep_performance_comparison.csv` - Rep performance changes

### Custom Metrics
- `09_pipeline_health_score.csv` - Pipeline Health Score by quarter
- `10_stage_conversion_efficiency.json` - Stage conversion efficiency metrics

### Machine Learning Results
- `11_statistical_analysis_results.json` - Statistical test results
- `12_model_performance.json` - Model accuracy and performance metrics
- `13_feature_importance.csv` - Feature importance rankings
- `14_actionable_insights.json` - Actionable recommendations

## How to Use

1. **Quick Overview**: Start with `00_summary_report.json` for key findings
2. **Detailed Analysis**: Review CSV files for specific dimensions
3. **Action Items**: Check `14_actionable_insights.json` for recommendations
4. **Model Insights**: Review `13_feature_importance.csv` for driver analysis

## Generated On

$(date)

## Analysis Coverage

- ✅ Part 2: EDA & Insights (Complete)
- ✅ Part 3: Win Rate Driver Analysis (Complete)
- ✅ Custom Metrics (Pipeline Health Score, Stage Conversion Efficiency)
- ✅ Business Insights (3 key insights identified)
- ✅ Actionable Recommendations (Top killers, drivers, rep coaching)

