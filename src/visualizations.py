"""
Visualization utilities for SkyGeni Sales Intelligence.
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict, Any
import numpy as np


def plot_win_rate_trend(df: pd.DataFrame, period: str = 'quarter', title: Optional[str] = None) -> go.Figure:
    """
    Plot win rate trend over time.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with created_year_quarter or created_year_month column
    period : str
        'quarter' or 'month'
    title : str, optional
        Plot title
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if period == 'quarter':
        time_col = 'created_year_quarter'
    else:
        time_col = 'created_year_month'
    
    if time_col not in df.columns:
        raise ValueError(f"Time column {time_col} not found in dataframe")
    
    # Calculate win rate by period
    win_rate_by_period = df.groupby(time_col).agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    win_rate_by_period.columns = [time_col, 'total_deals', 'won_deals']
    win_rate_by_period['win_rate'] = win_rate_by_period['won_deals'] / win_rate_by_period['total_deals']
    win_rate_by_period = win_rate_by_period.sort_values(time_col)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=win_rate_by_period[time_col],
        y=win_rate_by_period['win_rate'] * 100,
        mode='lines+markers',
        name='Win Rate',
        line=dict(color='#2E86AB', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title=title or f'Win Rate Trend by {period.capitalize()}',
        xaxis_title=period.capitalize(),
        yaxis_title='Win Rate (%)',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_win_rate_by_dimension(
    df: pd.DataFrame,
    dimension: str,
    title: Optional[str] = None,
    min_samples: int = 10
) -> go.Figure:
    """
    Plot win rate by a given dimension (e.g., industry, region).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data
    dimension : str
        Column name to group by
    title : str, optional
        Plot title
    min_samples : int
        Minimum samples required
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    from src.metrics import calculate_win_rate_by_dimension
    
    win_rate_df = calculate_win_rate_by_dimension(df, dimension, min_samples)
    
    if len(win_rate_df) == 0:
        raise ValueError(f"No data available for dimension {dimension}")
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=win_rate_df[dimension],
        y=win_rate_df['win_rate'] * 100,
        name='Win Rate',
        marker_color='#2E86AB',
        text=[f"{x:.1f}%" for x in win_rate_df['win_rate'] * 100],
        textposition='outside'
    ))
    
    fig.update_layout(
        title=title or f'Win Rate by {dimension}',
        xaxis_title=dimension,
        yaxis_title='Win Rate (%)',
        template='plotly_white',
        height=500,
        xaxis={'categoryorder': 'total descending'}
    )
    
    return fig


def plot_win_rate_heatmap(
    df: pd.DataFrame,
    dimension1: str,
    dimension2: str,
    title: Optional[str] = None
) -> go.Figure:
    """
    Create a heatmap of win rates across two dimensions.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data
    dimension1 : str
        First dimension (rows)
    dimension2 : str
        Second dimension (columns)
    title : str, optional
        Plot title
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Calculate win rate by both dimensions
    win_rate_matrix = df.groupby([dimension1, dimension2]).agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    win_rate_matrix.columns = [dimension1, dimension2, 'total', 'won']
    win_rate_matrix['win_rate'] = win_rate_matrix['won'] / win_rate_matrix['total']
    
    # Filter out low sample sizes
    win_rate_matrix = win_rate_matrix[win_rate_matrix['total'] >= 10]
    
    # Pivot for heatmap
    heatmap_data = win_rate_matrix.pivot(
        index=dimension1,
        columns=dimension2,
        values='win_rate'
    )
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values * 100,
        x=heatmap_data.columns,
        y=heatmap_data.index,
        colorscale='RdYlGn',
        text=heatmap_data.values,
        texttemplate='%{text:.1f}%',
        textfont={"size": 10},
        colorbar=dict(title="Win Rate (%)")
    ))
    
    fig.update_layout(
        title=title or f'Win Rate Heatmap: {dimension1} × {dimension2}',
        xaxis_title=dimension2,
        yaxis_title=dimension1,
        template='plotly_white',
        height=600
    )
    
    return fig


def plot_sales_cycle_distribution(
    df: pd.DataFrame,
    by_outcome: bool = True,
    title: Optional[str] = None
) -> go.Figure:
    """
    Plot distribution of sales cycle days.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with sales_cycle_days column
    by_outcome : bool
        Whether to separate by outcome
    title : str, optional
        Plot title
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if 'sales_cycle_days' not in df.columns:
        raise ValueError("sales_cycle_days column not found")
    
    fig = go.Figure()
    
    if by_outcome and 'outcome' in df.columns:
        for outcome in ['Won', 'Lost']:
            subset = df[df['outcome'] == outcome]['sales_cycle_days']
            fig.add_trace(go.Histogram(
                x=subset,
                name=outcome,
                opacity=0.7,
                nbinsx=30
            ))
    else:
        fig.add_trace(go.Histogram(
            x=df['sales_cycle_days'],
            name='All Deals',
            opacity=0.7,
            nbinsx=30
        ))
    
    fig.update_layout(
        title=title or 'Sales Cycle Distribution',
        xaxis_title='Sales Cycle (Days)',
        yaxis_title='Number of Deals',
        template='plotly_white',
        height=500,
        barmode='overlay'
    )
    
    return fig


def plot_rep_performance(
    df: pd.DataFrame,
    min_deals: int = 20,
    title: Optional[str] = None
) -> go.Figure:
    """
    Plot sales rep performance (win rate vs. deal volume).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with sales_rep_id column
    min_deals : int
        Minimum deals required to include a rep
    title : str, optional
        Plot title
    
    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if 'sales_rep_id' not in df.columns:
        raise ValueError("sales_rep_id column not found")
    
    from src.metrics import calculate_win_rate_by_dimension
    
    rep_perf = calculate_win_rate_by_dimension(df, 'sales_rep_id', min_deals)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=rep_perf['total_deals'],
        y=rep_perf['win_rate'] * 100,
        mode='markers+text',
        text=rep_perf['sales_rep_id'],
        textposition='top center',
        marker=dict(
            size=10,
            color=rep_perf['win_rate'] * 100,
            colorscale='RdYlGn',
            showscale=True,
            colorbar=dict(title="Win Rate (%)")
        ),
        name='Sales Reps'
    ))
    
    # Add average lines
    avg_win_rate = rep_perf['win_rate'].mean() * 100
    avg_deals = rep_perf['total_deals'].mean()
    
    fig.add_hline(y=avg_win_rate, line_dash="dash", line_color="gray",
                  annotation_text=f"Avg Win Rate: {avg_win_rate:.1f}%")
    fig.add_vline(x=avg_deals, line_dash="dash", line_color="gray",
                  annotation_text=f"Avg Deals: {avg_deals:.0f}")
    
    fig.update_layout(
        title=title or 'Sales Rep Performance: Win Rate vs. Deal Volume',
        xaxis_title='Total Deals',
        yaxis_title='Win Rate (%)',
        template='plotly_white',
        height=600
    )
    
    return fig
