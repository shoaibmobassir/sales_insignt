#!/usr/bin/env python3
"""
Main entry point for SkyGeni Sales Intelligence Analysis

Usage:
    python main.py [command] [options]

Commands:
    eda              Run exploratory data analysis
    models           Train and compare models
    visualizations   Generate all visualizations
    rca              Generate root cause analysis
    notebooks        Execute all notebooks
    all              Run complete analysis pipeline
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_sales_data, load_config
from src.win_rate_analyzer import WinRateAnalyzer
from src.model_trainer import ModelTrainer
from src.rca_generator import generate_root_cause_analysis, generate_rca_markdown_report
from src.visualization_generator import (
    generate_all_visualizations,
    generate_model_comparison_visualizations,
    generate_rca_visualizations
)
from src.notebook_executor import execute_notebooks
from src.metrics import (
    calculate_pipeline_health_score,
    calculate_stage_conversion_efficiency,
    calculate_win_rate_by_dimension,
    calculate_deal_velocity_metrics
)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def run_eda(output_dir: Path):
    """Run exploratory data analysis."""
    print("=" * 80)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    config = load_config()
    df = load_sales_data()
    
    print(f"\nData loaded: {len(df)} deals")
    print(f"Date range: {df['created_date'].min()} to {df['created_date'].max()}")
    
    # Generate visualizations
    vis_dir = output_dir / "visualizations"
    generate_all_visualizations(df, vis_dir)
    
    print("\n✓ EDA complete!")


def run_models(output_dir: Path):
    """Train and compare models."""
    print("=" * 80)
    print("MODEL TRAINING AND COMPARISON")
    print("=" * 80)
    
    config = load_config()
    df = load_sales_data()
    
    print(f"\n[1/4] Loading data...")
    print(f"  ✓ Loaded {len(df)} deals")
    
    print("\n[2/4] Preparing data...")
    analyzer = WinRateAnalyzer(random_seed=config['modeling']['random_seed'])
    df_prepared = analyzer.prepare_features(df)
    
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
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['modeling']['test_size'], 
        random_state=config['modeling']['random_seed'], 
        stratify=y
    )
    
    print(f"  ✓ Prepared data: {X_train.shape[0]} training, {X_test.shape[0]} test samples")
    
    print("\n[3/4] Training models...")
    trainer = ModelTrainer(random_seed=config['modeling']['random_seed'])
    results, trained_models, best_model_name = trainer.train_and_compare(
        X_train, y_train, X_test, y_test, feature_cols
    )
    
    print("\n[4/4] Saving models and results...")
    models_dir = output_dir / "models"
    insights_dir = output_dir / "insights"
    trainer.save_models(models_dir, best_model_name)
    comparison_df = trainer.save_comparison_results(insights_dir, best_model_name)
    
    # Generate model comparison visualizations
    vis_dir = output_dir / "visualizations"
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    generate_model_comparison_visualizations(
        comparison_df, trained_models, best_model_name,
        feature_cols, X_test, y_test, X_test_scaled, vis_dir
    )
    
    print("\n✓ Model training complete!")
    
    return df, df_prepared, trained_models, best_model_name, feature_cols, X_test, y_test, X_test_scaled, comparison_df


def run_rca(output_dir: Path, df=None, df_prepared=None, trained_models=None,
            best_model_name=None, feature_cols=None, X_test=None, y_test=None,
            X_test_scaled=None, comparison_df=None):
    """Generate root cause analysis."""
    print("=" * 80)
    print("ROOT CAUSE ANALYSIS")
    print("=" * 80)
    
    # If not provided, load and train
    if df is None:
        config = load_config()
        df = load_sales_data()
        analyzer = WinRateAnalyzer(random_seed=config['modeling']['random_seed'])
        df_prepared = analyzer.prepare_features(df)
        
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
        
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        trainer = ModelTrainer(random_seed=42)
        results, trained_models, best_model_name = trainer.train_and_compare(
            X_train, y_train, X_test, y_test, feature_cols
        )
        comparison_df = pd.DataFrame(results).T
    
    print("\n[1/3] Generating RCA...")
    insights_dir = output_dir / "insights"
    rca_results = generate_root_cause_analysis(
        df, df_prepared, trained_models, best_model_name,
        feature_cols, X_test, y_test, X_test_scaled, comparison_df
    )
    
    print("\n[2/3] Saving RCA reports...")
    rca_report_path = insights_dir / "17_root_cause_analysis.json"
    import json
    with open(rca_report_path, 'w') as f:
        json.dump(rca_results, f, indent=2, default=str)
    print(f"  ✓ Saved RCA report to {rca_report_path}")
    
    rca_md_path = insights_dir / "18_root_cause_analysis_report.md"
    generate_rca_markdown_report(rca_results, rca_md_path, best_model_name)
    print(f"  ✓ Saved RCA markdown report to {rca_md_path}")
    
    print("\n[3/3] Generating RCA visualizations...")
    vis_dir = output_dir / "visualizations"
    generate_rca_visualizations(rca_results, feature_cols, trained_models, best_model_name, vis_dir)
    
    print("\n✓ RCA complete!")


def run_notebooks(notebooks_dir: Path):
    """Execute all notebooks."""
    print("=" * 80)
    print("EXECUTING NOTEBOOKS")
    print("=" * 80)
    
    results = execute_notebooks(notebooks_dir)
    
    success_count = sum(results)
    total_count = len(results)
    
    print(f"\n✓ Executed {success_count}/{total_count} notebooks successfully")
    
    return success_count == total_count


def run_all(output_dir: Path, notebooks_dir: Path):
    """Run complete analysis pipeline."""
    print("=" * 80)
    print("COMPLETE ANALYSIS PIPELINE")
    print("=" * 80)
    
    # 1. EDA
    run_eda(output_dir)
    
    # 2. Models
    model_results = run_models(output_dir)
    
    # 3. RCA (using model results)
    run_rca(output_dir, *model_results)
    
    # 4. Notebooks
    run_notebooks(notebooks_dir)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nAll outputs saved to: {output_dir.absolute()}")


def main():
    parser = argparse.ArgumentParser(
        description='SkyGeni Sales Intelligence Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        'command',
        choices=['eda', 'models', 'visualizations', 'rca', 'notebooks', 'all'],
        help='Command to execute'
    )
    
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('outputs'),
        help='Output directory (default: outputs)'
    )
    
    parser.add_argument(
        '--notebooks-dir',
        type=Path,
        default=Path('notebooks'),
        help='Notebooks directory (default: notebooks)'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(exist_ok=True)
    
    # Execute command
    if args.command == 'eda':
        run_eda(args.output_dir)
    elif args.command == 'models':
        run_models(args.output_dir)
    elif args.command == 'visualizations':
        run_eda(args.output_dir)  # Visualizations are part of EDA
    elif args.command == 'rca':
        run_rca(args.output_dir)
    elif args.command == 'notebooks':
        run_notebooks(args.notebooks_dir)
    elif args.command == 'all':
        run_all(args.output_dir, args.notebooks_dir)


if __name__ == '__main__':
    main()
