"""
Custom business metrics for SkyGeni Sales Intelligence.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional


def calculate_pipeline_health_score(
    df: pd.DataFrame,
    win_rate_weight: float = 0.4,
    velocity_weight: float = 0.3,
    deal_size_weight: float = 0.3
) -> float:
    """
    Calculate Pipeline Health Score - a composite metric combining:
    - Win rate (normalized)
    - Deal velocity (inverse of sales cycle, normalized)
    - Deal size trend (normalized)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with required columns: outcome, sales_cycle_days, deal_amount
    win_rate_weight : float
        Weight for win rate component (default 0.4)
    velocity_weight : float
        Weight for velocity component (default 0.3)
    deal_size_weight : float
        Weight for deal size component (default 0.3)
    
    Returns:
    --------
    float
        Pipeline Health Score (0-100 scale)
    
    Business Interpretation:
    -----------------------
    Higher scores indicate healthier pipeline with good win rates,
    fast cycles, and strong deal sizes. Scores below 50 suggest
    pipeline quality issues that need attention.
    """
    # Win rate component (0-1 scale)
    win_rate = (df['outcome'] == 'Won').mean() if 'outcome' in df.columns else 0.5
    win_rate_score = win_rate  # Already 0-1
    
    # Velocity component (inverse of average sales cycle, normalized)
    if 'sales_cycle_days' in df.columns:
        avg_cycle = df['sales_cycle_days'].mean()
        # Normalize: assume 90 days is "average" (score = 0.5), 30 days is excellent (score = 1.0)
        # Inverse relationship: shorter cycles = higher score
        velocity_score = max(0, min(1, 1 - (avg_cycle - 30) / 120))
    else:
        velocity_score = 0.5
    
    # Deal size component (normalized by percentiles)
    if 'deal_amount' in df.columns:
        median_deal = df['deal_amount'].median()
        p75_deal = df['deal_amount'].quantile(0.75)
        # Score based on how close median is to 75th percentile
        deal_size_score = min(1, median_deal / p75_deal) if p75_deal > 0 else 0.5
    else:
        deal_size_score = 0.5
    
    # Weighted combination
    health_score = (
        win_rate_weight * win_rate_score +
        velocity_weight * velocity_score +
        deal_size_weight * deal_size_score
    ) * 100
    
    return round(health_score, 2)


def calculate_stage_conversion_efficiency(
    df: pd.DataFrame,
    stage_column: str = 'deal_stage'
) -> Dict[str, float]:
    """
    Calculate Stage Conversion Efficiency - ratio of deals progressing
    through stages vs. deals stalling.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with deal_stage column
    stage_column : str
        Name of the stage column
    
    Returns:
    --------
    dict
        Dictionary with efficiency metrics for each stage transition
    
    Business Interpretation:
    -----------------------
    Higher efficiency indicates smooth progression through pipeline.
    Low efficiency at a stage suggests bottlenecks or qualification issues.
    """
    if stage_column not in df.columns:
        return {}
    
    # Define stage order (from early to late)
    stage_order = ['Qualified', 'Demo', 'Proposal', 'Negotiation', 'Closed']
    
    # Count deals at each stage
    stage_counts = df[stage_column].value_counts().to_dict()
    
    # Calculate progression rates
    efficiency = {}
    
    for i in range(len(stage_order) - 1):
        current_stage = stage_order[i]
        next_stage = stage_order[i + 1]
        
        current_count = stage_counts.get(current_stage, 0)
        next_count = stage_counts.get(next_stage, 0)
        
        # Efficiency = deals that progressed / total deals that could progress
        # For closed deals, we look at won vs lost
        if next_stage == 'Closed':
            won_count = len(df[(df[stage_column] == 'Closed') & (df['outcome'] == 'Won')])
            total_closed = stage_counts.get('Closed', 0)
            efficiency[f'{current_stage}_to_{next_stage}'] = (
                won_count / total_closed if total_closed > 0 else 0
            )
        else:
            # For intermediate stages, calculate how many deals made it to next stage
            # This is a simplified calculation - in reality, we'd track stage transitions
            total_eligible = current_count + next_count
            efficiency[f'{current_stage}_to_{next_stage}'] = (
                next_count / total_eligible if total_eligible > 0 else 0
            )
    
    # Overall efficiency (weighted average)
    if efficiency:
        efficiency['overall'] = np.mean(list(efficiency.values()))
    
    return efficiency


def calculate_win_rate_by_dimension(
    df: pd.DataFrame,
    dimension: str,
    min_samples: int = 10
) -> pd.DataFrame:
    """
    Calculate win rate by a given dimension with statistical confidence.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data
    dimension : str
        Column name to group by
    min_samples : int
        Minimum number of deals required to include a group
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with win rate statistics by dimension
    """
    if dimension not in df.columns or 'outcome' not in df.columns:
        return pd.DataFrame()
    
    grouped = df.groupby(dimension).agg({
        'outcome': ['count', lambda x: (x == 'Won').sum()]
    }).reset_index()
    
    grouped.columns = [dimension, 'total_deals', 'won_deals']
    grouped = grouped[grouped['total_deals'] >= min_samples]
    grouped['win_rate'] = grouped['won_deals'] / grouped['total_deals']
    grouped['loss_rate'] = 1 - grouped['win_rate']
    grouped = grouped.sort_values('win_rate', ascending=False)
    
    return grouped


def calculate_deal_velocity_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate deal velocity metrics including average cycle time
    and time spent in each stage.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data with sales_cycle_days column
    
    Returns:
    --------
    dict
        Dictionary with velocity metrics
    """
    metrics = {}
    
    if 'sales_cycle_days' in df.columns:
        metrics['avg_sales_cycle_days'] = df['sales_cycle_days'].mean()
        metrics['median_sales_cycle_days'] = df['sales_cycle_days'].median()
        metrics['p25_sales_cycle_days'] = df['sales_cycle_days'].quantile(0.25)
        metrics['p75_sales_cycle_days'] = df['sales_cycle_days'].quantile(0.75)
    
    # Velocity by outcome
    if 'sales_cycle_days' in df.columns and 'outcome' in df.columns:
        for outcome in ['Won', 'Lost']:
            subset = df[df['outcome'] == outcome]
            if len(subset) > 0:
                metrics[f'avg_cycle_{outcome.lower()}'] = subset['sales_cycle_days'].mean()
    
    return metrics
