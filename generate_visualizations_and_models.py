#!/usr/bin/env python3
"""
Generate visualizations, save models, and compare different modeling approaches.
"""

import sys
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set_palette("husl")
except:
    pass

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: Plotly not available, will use matplotlib only")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_sales_data, load_config
from src.metrics import (
    calculate_pipeline_health_score,
    calculate_stage_conversion_efficiency,
    calculate_win_rate_by_dimension,
    calculate_deal_velocity_metrics
)
from src.win_rate_analyzer import WinRateAnalyzer
from src.visualizations import (
    plot_win_rate_trend,
    plot_win_rate_by_dimension,
    plot_win_rate_heatmap,
    plot_sales_cycle_distribution,
    plot_rep_performance
)

# Import additional models for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

# Create output directories
output_base = Path("outputs")
visualizations_dir = output_base / "visualizations"
models_dir = output_base / "models"
insights_dir = output_base / "insights"
visualizations_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)

# Set style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')

def save_plotly_fig(fig, filename, description=""):
    """Save Plotly figure to PNG only."""
    if not PLOTLY_AVAILABLE:
        print(f"  ⚠ Skipped {description} (Plotly not available)")
        return
    
    png_path = visualizations_dir / f"{filename}.png"
    
    try:
        fig.write_image(str(png_path), width=1200, height=800, scale=2)
        print(f"  ✓ Saved {description} to {png_path}")
    except Exception as e:
        print(f"  ⚠ Error saving {description}: {e}")

def save_matplotlib_fig(fig, filename, description=""):
    """Save matplotlib figure."""
    png_path = visualizations_dir / f"{filename}.png"
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ Saved {description} to {png_path}")

def main():
    print("=" * 80)
    print("GENERATING VISUALIZATIONS, MODELS, AND COMPARISONS")
    print("=" * 80)
    
    # Load data
    print("\n[1/6] Loading data...")
    config = load_config()
    df = load_sales_data()
    print(f"  ✓ Loaded {len(df)} deals")
    
    # Part 1: Generate Visualizations
    print("\n[2/6] Generating Visualizations...")
    
    # 1. Win Rate Trend
    fig = plot_win_rate_trend(df, period='quarter', title='Win Rate Trend by Quarter')
    save_plotly_fig(fig, "01_win_rate_trend", "Win rate trend")
    
    # 2. Win Rate by Industry
    fig = plot_win_rate_by_dimension(df, 'industry', title='Win Rate by Industry')
    save_plotly_fig(fig, "02_win_rate_by_industry", "Win rate by industry")
    
    # 3. Win Rate by Region
    fig = plot_win_rate_by_dimension(df, 'region', title='Win Rate by Region')
    save_plotly_fig(fig, "03_win_rate_by_region", "Win rate by region")
    
    # 4. Win Rate Heatmap
    fig = plot_win_rate_heatmap(df, 'industry', 'region', 
                                title='Win Rate Heatmap: Industry × Region')
    save_plotly_fig(fig, "04_win_rate_heatmap_industry_region", "Win rate heatmap")
    
    # 5. Sales Cycle Distribution
    fig = plot_sales_cycle_distribution(df, by_outcome=True, 
                                       title='Sales Cycle Distribution: Won vs Lost')
    save_plotly_fig(fig, "05_sales_cycle_distribution", "Sales cycle distribution")
    
    # 6. Rep Performance
    fig = plot_rep_performance(df, min_deals=20, title='Sales Rep Performance Analysis')
    save_plotly_fig(fig, "06_rep_performance", "Rep performance")
    
    # 7. Deal Amount Distribution
    fig = px.histogram(df, x='deal_amount', color='outcome', nbins=50,
                       title='Deal Amount Distribution by Outcome',
                       labels={'deal_amount': 'Deal Amount (ACV)', 'count': 'Number of Deals'})
    fig.update_layout(template='plotly_white', height=500)
    save_plotly_fig(fig, "07_deal_amount_distribution", "Deal amount distribution")
    
    # 8. Pipeline Health Score Trend
    health_by_quarter = []
    for quarter in df['created_year_quarter'].unique():
        quarter_df = df[df['created_year_quarter'] == quarter]
        if len(quarter_df) >= 20:
            health = calculate_pipeline_health_score(quarter_df)
            health_by_quarter.append({
                'Quarter': quarter,
                'Health_Score': health
            })
    
    health_df = pd.DataFrame(health_by_quarter)
    fig = px.line(health_df, x='Quarter', y='Health_Score', 
                  title='Pipeline Health Score Trend',
                  markers=True)
    fig.update_layout(template='plotly_white', height=500)
    save_plotly_fig(fig, "08_pipeline_health_trend", "Pipeline health trend")
    
    # 9. Win Rate by Deal Stage
    stage_wr = calculate_win_rate_by_dimension(df, 'deal_stage', min_samples=5)
    fig = px.bar(stage_wr, x='deal_stage', y='win_rate',
                 title='Win Rate by Deal Stage',
                 labels={'win_rate': 'Win Rate', 'deal_stage': 'Deal Stage'})
    fig.update_layout(template='plotly_white', height=500)
    save_plotly_fig(fig, "09_win_rate_by_stage", "Win rate by stage")
    
    # 10. Comparison: Recent vs Earlier Quarters
    recent_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[-2:]
    )].copy()
    earlier_quarters = df[df['created_year_quarter'].isin(
        df['created_year_quarter'].unique()[:-2]
    )].copy()
    
    comparison_data = []
    for dimension in ['industry', 'region', 'product_type', 'lead_source']:
        recent_wr = calculate_win_rate_by_dimension(recent_quarters, dimension, min_samples=10)
        earlier_wr = calculate_win_rate_by_dimension(earlier_quarters, dimension, min_samples=10)
        
        merged = recent_wr.merge(earlier_wr, on=dimension, suffixes=('_recent', '_earlier'), how='inner')
        merged['change'] = (merged['win_rate_recent'] - merged['win_rate_earlier']) * 100
        merged['dimension'] = dimension
        
        comparison_data.append(merged)
    
    comparison_df = pd.concat(comparison_data, ignore_index=True)
    fig = px.bar(comparison_df, x=comparison_df[comparison_df.columns[0]], y='change',
                 color='dimension', facet_col='dimension',
                 title='Win Rate Change: Recent vs Earlier Quarters',
                 labels={'change': 'Win Rate Change (pp)'})
    fig.update_layout(template='plotly_white', height=600)
    save_plotly_fig(fig, "10_win_rate_comparison", "Win rate comparison")
    
    # Part 2: Prepare Data for Modeling
    print("\n[3/6] Preparing Data for Multiple Model Comparison...")
    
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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['modeling']['test_size'], 
        random_state=config['modeling']['random_seed'], 
        stratify=y
    )
    
    # Scale features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"  ✓ Prepared data: {X_train.shape[0]} training, {X_test.shape[0]} test samples")
    
    # Part 3: Train Multiple Models
    print("\n[4/6] Training Multiple Models for Comparison...")
    
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42, class_weight='balanced'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=20,
            random_state=42, class_weight='balanced'
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            random_state=42, eval_metric='logloss', use_label_encoder=False
        ) if XGBOOST_AVAILABLE else None,
        'AdaBoost': AdaBoostClassifier(
            n_estimators=100, random_state=42
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=10, min_samples_split=20, random_state=42, class_weight='balanced'
        ),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(
            probability=True, random_state=42, class_weight='balanced'
        )
    }
    
    # Remove None models (e.g., XGBoost if not available)
    models = {k: v for k, v in models.items() if v is not None}
    
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        
        # Use scaled data for models that need it
        if name in ['Logistic Regression', 'SVM', 'Naive Bayes']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        if name in ['Logistic Regression', 'SVM', 'Naive Bayes']:
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
        else:
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'accuracy': float(accuracy),
            'roc_auc': float(roc_auc),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std())
        }
        
        trained_models[name] = {
            'model': model,
            'scaler': scaler if name in ['Logistic Regression', 'SVM', 'Naive Bayes'] else None,
            'feature_names': feature_cols,
            'needs_scaling': name in ['Logistic Regression', 'SVM', 'Naive Bayes']
        }
        
        print(f"    Accuracy: {accuracy:.3f}, ROC-AUC: {roc_auc:.3f}")
    
    # Save model comparison results
    comparison_df = pd.DataFrame(results).T
    comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
    comparison_df.to_csv(insights_dir / "15_model_comparison.csv")
    print(f"  ✓ Saved model comparison to {insights_dir / '15_model_comparison.csv'}")
    
    # Save best models
    print("\n[5/6] Saving Models...")
    best_model_name = comparison_df.index[0]
    best_model = trained_models[best_model_name]
    
    model_save_path = models_dir / f"best_model_{best_model_name.lower().replace(' ', '_')}.pkl"
    with open(model_save_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"  ✓ Saved best model ({best_model_name}) to {model_save_path}")
    
    # Save all models
    all_models_path = models_dir / "all_models.pkl"
    with open(all_models_path, 'wb') as f:
        pickle.dump(trained_models, f)
    print(f"  ✓ Saved all models to {all_models_path}")
    
    # Save scaler
    scaler_path = models_dir / "scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  ✓ Saved scaler to {scaler_path}")
    
    # Part 4: Create Comparison Visualizations
    print("\n[6/6] Creating Model Comparison Visualizations...")
    
    # Model Performance Comparison
    fig = go.Figure()
    
    metrics = ['accuracy', 'roc_auc', 'precision', 'recall', 'f1_score']
    for metric in metrics:
        fig.add_trace(go.Bar(
            name=metric.replace('_', ' ').title(),
            x=comparison_df.index,
            y=comparison_df[metric],
            text=[f'{v:.3f}' for v in comparison_df[metric]],
            textposition='outside'
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Score',
        barmode='group',
        template='plotly_white',
        height=600
    )
    save_plotly_fig(fig, "11_model_comparison", "Model comparison")
    
    # ROC-AUC Comparison
    fig = px.bar(
        comparison_df.reset_index(),
        x='index',
        y='roc_auc',
        title='ROC-AUC Score by Model',
        labels={'index': 'Model', 'roc_auc': 'ROC-AUC Score'},
        text='roc_auc'
    )
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig.update_layout(template='plotly_white', height=500)
    save_plotly_fig(fig, "12_roc_auc_comparison", "ROC-AUC comparison")
    
    # Cross-Validation Scores
    fig = go.Figure()
    
    for model_name in comparison_df.index:
        fig.add_trace(go.Bar(
            name=model_name,
            x=[model_name],
            y=[comparison_df.loc[model_name, 'cv_mean']],
            error_y=dict(
                type='data',
                array=[comparison_df.loc[model_name, 'cv_std']]
            ),
            text=f"{comparison_df.loc[model_name, 'cv_mean']:.3f}",
            textposition='outside'
        ))
    
    fig.update_layout(
        title='Cross-Validation ROC-AUC Scores (Mean ± Std)',
        xaxis_title='Model',
        yaxis_title='ROC-AUC Score',
        template='plotly_white',
        height=500
    )
    save_plotly_fig(fig, "13_cv_scores_comparison", "Cross-validation comparison")
    
    # Confusion Matrix for Best Model
    best_model_obj = trained_models[best_model_name]['model']
    if best_model_obj.__class__.__name__ in ['LogisticRegression', 'SVC', 'GaussianNB']:
        y_pred_best = best_model_obj.predict(X_test_scaled)
    else:
        y_pred_best = best_model_obj.predict(X_test)
    
    cm = confusion_matrix(y_test, y_pred_best)
    
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Lost', 'Won'],
        y=['Lost', 'Won'],
        title=f'Confusion Matrix: {best_model_name}',
        text_auto=True,
        aspect="auto"
    )
    save_plotly_fig(fig, "14_confusion_matrix", "Confusion matrix")
    
    # Feature Importance Comparison (for tree-based models)
    tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'Decision Tree', 'AdaBoost']
    tree_models = [m for m in tree_models if m in trained_models]
    
    # Create subplots - adjust grid based on number of models
    n_models = len(tree_models)
    if n_models > 0:
        n_cols = 2
        n_rows = (n_models + 1) // 2
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=tree_models,
            vertical_spacing=0.15
        )
        
        for idx, model_name in enumerate(tree_models):
            model_obj = trained_models[model_name]['model']
            if hasattr(model_obj, 'feature_importances_'):
                importances = model_obj.feature_importances_
                top_10_idx = np.argsort(importances)[-10:][::-1]
                
                row = (idx // n_cols) + 1
                col = (idx % n_cols) + 1
                
                fig.add_trace(
                    go.Bar(
                        x=[feature_cols[i] for i in top_10_idx],
                        y=importances[top_10_idx],
                        name=model_name,
                        showlegend=False
                    ),
                    row=row, col=col
                )
        
        fig.update_layout(
            title='Feature Importance Comparison (Top 10)',
            height=400 * n_rows,
            template='plotly_white'
        )
        save_plotly_fig(fig, "15_feature_importance_comparison", "Feature importance comparison")
    
    # Create comprehensive comparison report
    comparison_report = {
        "comparison_date": datetime.now().isoformat(),
        "best_model": best_model_name,
        "best_model_metrics": results[best_model_name],
        "all_model_results": results,
        "recommendations": {
            "best_overall": best_model_name,
            "best_accuracy": comparison_df['accuracy'].idxmax(),
            "best_roc_auc": comparison_df['roc_auc'].idxmax(),
            "most_stable": comparison_df['cv_std'].idxmin()
        },
        "summary": {
            "total_models_tested": len(models),
            "best_accuracy": float(comparison_df['accuracy'].max()),
            "best_roc_auc": float(comparison_df['roc_auc'].max()),
            "average_roc_auc": float(comparison_df['roc_auc'].mean())
        }
    }
    
    with open(insights_dir / "16_model_comparison_report.json", 'w') as f:
        json.dump(comparison_report, f, indent=2, default=str)
    print(f"  ✓ Saved comparison report to {insights_dir / '16_model_comparison_report.json'}")
    
    # Part 5: Root Cause Analysis (RCA)
    print("\n[7/7] Generating Root Cause Analysis (RCA)...")
    
    rca_results = generate_root_cause_analysis(
        df, df_prepared, trained_models, best_model_name, 
        feature_cols, X_test, y_test, X_test_scaled, comparison_df
    )
    
    # Save RCA report
    rca_report_path = insights_dir / "17_root_cause_analysis.json"
    with open(rca_report_path, 'w') as f:
        json.dump(rca_results, f, indent=2, default=str)
    print(f"  ✓ Saved RCA report to {rca_report_path}")
    
    # Generate RCA markdown report
    rca_md_path = insights_dir / "18_root_cause_analysis_report.md"
    generate_rca_markdown_report(rca_results, rca_md_path, best_model_name)
    print(f"  ✓ Saved RCA markdown report to {rca_md_path}")
    
    # Generate RCA visualizations
    generate_rca_visualizations(rca_results, feature_cols, trained_models, best_model_name)
    
    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)
    print(f"\n✅ Visualizations: {len(list(visualizations_dir.glob('*.png')))} files")
    print(f"✅ Models: {len(list(models_dir.glob('*.pkl')))} files")
    print(f"✅ Best Model: {best_model_name} (ROC-AUC: {results[best_model_name]['roc_auc']:.3f})")
    print(f"✅ RCA Reports: Generated comprehensive root cause analysis")
    print(f"\nAll outputs saved to: {output_base.absolute()}")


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
    needs_scaling = trained_models[best_model_name].get('needs_scaling', False)
    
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
                avg_wr = wr_by_value['win_rate'].mean()
                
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
    
    # Segment-level analysis (industry × region, product × lead source)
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
    
    # Temporal analysis - compare recent vs earlier periods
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
                    
                    # Calculate KL divergence or simple difference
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
    
    # From feature importance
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
    
    # Recommendation 1: Top feature issue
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
    
    # Recommendation 2: Segment issues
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
    
    # Recommendation 3: Temporal trends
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
    
    # Temporal analysis summary
    if 'temporal_analysis' in rca_results and rca_results['temporal_analysis']:
        ta = rca_results['temporal_analysis']
        md_content += f"""
**Win Rate Trend:**
- Recent Periods ({', '.join(ta['recent_periods'])}): {ta['recent_win_rate']*100:.1f}%
- Earlier Periods ({', '.join(ta['earlier_periods'])}): {ta['earlier_win_rate']*100:.1f}%
- **Change:** {ta['win_rate_change']*100:+.1f} percentage points ({ta['win_rate_change_pct']:+.1f}%)
- **Trend:** {'🔴 DECLINING' if ta['trend'] == 'declining' else '🟢 IMPROVING'}

"""
    
    # Top contributors
    if rca_results['top_contributors_to_decline']:
        md_content += "\n## Top 10 Contributors to Win Rate Decline\n\n"
        md_content += "| Rank | Feature | Worst Value | Win Rate | Impact Score | Deals Affected |\n"
        md_content += "|------|---------|-------------|----------|--------------|----------------|\n"
        
        for idx, contrib in enumerate(rca_results['top_contributors_to_decline'][:10], 1):
            md_content += f"| {idx} | {contrib['feature']} | {contrib['worst_value']} | {contrib['worst_win_rate']*100:.1f}% | {contrib['impact_score']:.4f} | {contrib['deals_affected']} |\n"
    
    # Feature-level analysis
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
    
    # Segment analysis
    if rca_results['segment_level_analysis']:
        md_content += "\n## Segment-Level Analysis\n\n"
        for segment_key, segment_data in rca_results['segment_level_analysis'].items():
            worst = segment_data['worst_segment']
            best = segment_data['best_segment']
            md_content += f"### {segment_key}\n\n"
            md_content += f"**Worst Segment:** {worst}\n"
            md_content += f"**Best Segment:** {best}\n"
            md_content += f"**Recommendation:** {segment_data['recommendation']}\n\n"
    
    # Actionable recommendations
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


def generate_rca_visualizations(
    rca_results: Dict,
    feature_cols: List[str],
    trained_models: Dict,
    best_model_name: str
):
    """Generate visualizations for RCA."""
    
    # 1. Top contributors visualization
    if rca_results['top_contributors_to_decline']:
        contributors_df = pd.DataFrame(rca_results['top_contributors_to_decline'][:10])
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=contributors_df['feature'] + ': ' + contributors_df['worst_value'].astype(str),
            y=contributors_df['impact_score'],
            marker_color=['red' if x < 0 else 'green' for x in contributors_df['impact_score']],
            text=[f"{x['worst_win_rate']*100:.1f}% WR" for _, x in contributors_df.iterrows()],
            textposition='outside'
        ))
        
        fig.update_layout(
            title='Top 10 Contributors to Win Rate Decline (Impact Score)',
            xaxis_title='Feature: Value',
            yaxis_title='Impact Score',
            template='plotly_white',
            height=600,
            xaxis_tickangle=-45
        )
        save_plotly_fig(fig, "16_rca_top_contributors", "RCA top contributors")
    
    # 2. Feature importance from best model
    best_model_obj = trained_models[best_model_name]['model']
    if hasattr(best_model_obj, 'feature_importances_'):
        importances = best_model_obj.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importances
        }).sort_values('importance', ascending=False).head(15)
        
        fig = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title=f'Top 15 Feature Importance ({best_model_name})',
            labels={'importance': 'Importance Score', 'feature': 'Feature'}
        )
        fig.update_layout(template='plotly_white', height=600)
        save_plotly_fig(fig, "17_rca_feature_importance", "RCA feature importance")
    
    # 3. Win rate by top features
    if rca_results['feature_level_analysis']:
        top_features = sorted(
            rca_results['feature_level_analysis'].items(),
            key=lambda x: x[1]['importance_score'],
            reverse=True
        )[:6]
        
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=[f[0] for f in top_features],
            vertical_spacing=0.15
        )
        
        for idx, (feature_name, analysis) in enumerate(top_features):
            if 'win_rate_by_value' in analysis and analysis['win_rate_by_value']:
                wr_df = pd.DataFrame(analysis['win_rate_by_value'])
                if len(wr_df) > 0:
                    row = (idx // 3) + 1
                    col = (idx % 3) + 1
                    
                    fig.add_trace(
                        go.Bar(
                            x=wr_df[feature_name],
                            y=wr_df['win_rate'] * 100,
                            name=feature_name,
                            showlegend=False,
                            marker_color='steelblue'
                        ),
                        row=row, col=col
                    )
        
        fig.update_layout(
            title='Win Rate by Top 6 Features',
            template='plotly_white',
            height=800
        )
        fig.update_yaxes(title_text="Win Rate (%)", row=1, col=1)
        fig.update_yaxes(title_text="Win Rate (%)", row=2, col=1)
        save_plotly_fig(fig, "18_rca_win_rate_by_features", "RCA win rate by features")

if __name__ == "__main__":
    main()
