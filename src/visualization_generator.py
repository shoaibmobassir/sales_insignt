"""
Visualization Generator Module

Generates all visualizations for the analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

from src.visualizations import (
    plot_win_rate_trend,
    plot_win_rate_by_dimension,
    plot_win_rate_heatmap,
    plot_sales_cycle_distribution,
    plot_rep_performance
)
from src.metrics import (
    calculate_pipeline_health_score,
    calculate_win_rate_by_dimension
)


def save_plotly_fig(fig, output_path: Path, description: str = ""):
    """Save Plotly figure to PNG."""
    if not PLOTLY_AVAILABLE:
        print(f"  ⚠ Skipped {description} (Plotly not available)")
        return False
    
    try:
        fig.write_image(str(output_path), width=1200, height=800, scale=2)
        print(f"  ✓ Saved {description} to {output_path}")
        return True
    except Exception as e:
        print(f"  ⚠ Error saving {description}: {e}")
        return False


def generate_all_visualizations(df: pd.DataFrame, output_dir: Path):
    """
    Generate all visualizations for the analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data
    output_dir : Path
        Directory to save visualizations
    """
    output_dir.mkdir(exist_ok=True)
    
    print("\n[2/6] Generating Visualizations...")
    
    # 1. Win Rate Trend
    fig = plot_win_rate_trend(df, period='quarter', title='Win Rate Trend by Quarter')
    save_plotly_fig(fig, output_dir / "01_win_rate_trend.png", "Win rate trend")
    
    # 2. Win Rate by Industry
    fig = plot_win_rate_by_dimension(df, 'industry', title='Win Rate by Industry')
    save_plotly_fig(fig, output_dir / "02_win_rate_by_industry.png", "Win rate by industry")
    
    # 3. Win Rate by Region
    fig = plot_win_rate_by_dimension(df, 'region', title='Win Rate by Region')
    save_plotly_fig(fig, output_dir / "03_win_rate_by_region.png", "Win rate by region")
    
    # 4. Win Rate Heatmap
    fig = plot_win_rate_heatmap(df, 'industry', 'region', 
                                title='Win Rate Heatmap: Industry × Region')
    save_plotly_fig(fig, output_dir / "04_win_rate_heatmap_industry_region.png", "Win rate heatmap")
    
    # 5. Sales Cycle Distribution
    fig = plot_sales_cycle_distribution(df, by_outcome=True, 
                                       title='Sales Cycle Distribution: Won vs Lost')
    save_plotly_fig(fig, output_dir / "05_sales_cycle_distribution.png", "Sales cycle distribution")
    
    # 6. Rep Performance
    fig = plot_rep_performance(df, min_deals=20, title='Sales Rep Performance Analysis')
    save_plotly_fig(fig, output_dir / "06_rep_performance.png", "Rep performance")
    
    # 7. Deal Amount Distribution
    if PLOTLY_AVAILABLE:
        fig = px.histogram(df, x='deal_amount', color='outcome', nbins=50,
                           title='Deal Amount Distribution by Outcome',
                           labels={'deal_amount': 'Deal Amount (ACV)', 'count': 'Number of Deals'})
        fig.update_layout(template='plotly_white', height=500)
        save_plotly_fig(fig, output_dir / "07_deal_amount_distribution.png", "Deal amount distribution")
    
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
    
    if PLOTLY_AVAILABLE and health_by_quarter:
        health_df = pd.DataFrame(health_by_quarter)
        fig = px.line(health_df, x='Quarter', y='Health_Score', 
                      title='Pipeline Health Score Trend',
                      markers=True)
        fig.update_layout(template='plotly_white', height=500)
        save_plotly_fig(fig, output_dir / "08_pipeline_health_trend.png", "Pipeline health trend")
    
    # 9. Win Rate by Deal Stage
    stage_wr = calculate_win_rate_by_dimension(df, 'deal_stage', min_samples=5)
    if PLOTLY_AVAILABLE and len(stage_wr) > 0:
        fig = px.bar(stage_wr, x='deal_stage', y='win_rate',
                     title='Win Rate by Deal Stage',
                     labels={'win_rate': 'Win Rate', 'deal_stage': 'Deal Stage'})
        fig.update_layout(template='plotly_white', height=500)
        save_plotly_fig(fig, output_dir / "09_win_rate_by_stage.png", "Win rate by stage")
    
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
    
    if PLOTLY_AVAILABLE and comparison_data:
        comparison_df = pd.concat(comparison_data, ignore_index=True)
        fig = px.bar(comparison_df, x=comparison_df[comparison_df.columns[0]], y='change',
                     color='dimension', facet_col='dimension',
                     title='Win Rate Change: Recent vs Earlier Quarters',
                     labels={'change': 'Win Rate Change (pp)'})
        fig.update_layout(template='plotly_white', height=600)
        save_plotly_fig(fig, output_dir / "10_win_rate_comparison.png", "Win rate comparison")


def generate_model_comparison_visualizations(
    comparison_df: pd.DataFrame,
    trained_models: dict,
    best_model_name: str,
    feature_cols: list,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_test_scaled: np.ndarray,
    output_dir: Path
):
    """Generate model comparison visualizations."""
    if not PLOTLY_AVAILABLE:
        return
    
    from sklearn.metrics import confusion_matrix
    
    output_dir.mkdir(exist_ok=True)
    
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
    save_plotly_fig(fig, output_dir / "11_model_comparison.png", "Model comparison")
    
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
    save_plotly_fig(fig, output_dir / "12_roc_auc_comparison.png", "ROC-AUC comparison")
    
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
    save_plotly_fig(fig, output_dir / "13_cv_scores_comparison.png", "Cross-validation comparison")
    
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
    save_plotly_fig(fig, output_dir / "14_confusion_matrix.png", "Confusion matrix")
    
    # Feature Importance Comparison
    tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'Decision Tree', 'AdaBoost']
    tree_models = [m for m in tree_models if m in trained_models]
    
    if tree_models:
        n_cols = 2
        n_rows = (len(tree_models) + 1) // 2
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
        save_plotly_fig(fig, output_dir / "15_feature_importance_comparison.png", "Feature importance comparison")


def generate_rca_visualizations(
    rca_results: dict,
    feature_cols: list,
    trained_models: dict,
    best_model_name: str,
    output_dir: Path
):
    """Generate RCA visualizations."""
    if not PLOTLY_AVAILABLE:
        return
    
    output_dir.mkdir(exist_ok=True)
    
    # 1. Top contributors visualization
    if rca_results.get('top_contributors_to_decline'):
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
        save_plotly_fig(fig, output_dir / "16_rca_top_contributors.png", "RCA top contributors")
    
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
        save_plotly_fig(fig, output_dir / "17_rca_feature_importance.png", "RCA feature importance")
    
    # 3. Win rate by top features
    if rca_results.get('feature_level_analysis'):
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
        save_plotly_fig(fig, output_dir / "18_rca_win_rate_by_features.png", "RCA win rate by features")
