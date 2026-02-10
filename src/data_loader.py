"""
Data loading and preprocessing utilities for SkyGeni Sales Intelligence.
"""

import pandas as pd
import yaml
from pathlib import Path
from typing import Optional, Dict, Any


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        # Try to find config file relative to project root
        from pathlib import Path
        current_dir = Path.cwd()
        # Check if we're in notebooks directory
        if current_dir.name == 'notebooks':
            config_path = current_dir.parent / 'config' / 'config.yaml'
        else:
            config_path = current_dir / 'config' / 'config.yaml'
        config_path = str(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_sales_data(data_path: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Load and preprocess sales data.
    
    Parameters:
    -----------
    data_path : str, optional
        Path to the CSV file. If None, uses config.
    config : dict, optional
        Configuration dictionary. If None, loads from default config file.
    
    Returns:
    --------
    pd.DataFrame
        Preprocessed sales data with proper data types.
    """
    from pathlib import Path
    
    if config is None:
        config = load_config()
    
    if data_path is None:
        data_path = config['data']['input_file']
        # Handle relative paths
        if not Path(data_path).is_absolute():
            current_dir = Path.cwd()
            if current_dir.name == 'notebooks':
                data_path = current_dir.parent / data_path
            else:
                data_path = current_dir / data_path
            data_path = str(data_path)
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Convert date columns
    date_columns = config['data']['date_columns']
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Create derived columns
    df = create_derived_features(df, config)
    
    return df


def create_derived_features(df: pd.DataFrame, config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Create derived features for analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw sales data
    config : dict, optional
        Configuration dictionary
    
    Returns:
    --------
    pd.DataFrame
        Data with derived features
    """
    if config is None:
        config = load_config()
    
    df = df.copy()
    
    # Create quarter and year columns
    if 'created_date' in df.columns:
        df['created_year'] = df['created_date'].dt.year
        df['created_quarter'] = df['created_date'].dt.quarter
        df['created_year_quarter'] = df['created_year'].astype(str) + '-Q' + df['created_quarter'].astype(str)
        df['created_month'] = df['created_date'].dt.month
        df['created_year_month'] = df['created_date'].dt.to_period('M').astype(str)
    
    # Create deal size categories
    if 'deal_amount' in df.columns:
        buckets = config['analysis']['deal_size_buckets']
        df['deal_size_category'] = pd.cut(
            df['deal_amount'],
            bins=[0, buckets['small'], buckets['medium'], buckets['large'], float('inf')],
            labels=['Small', 'Medium', 'Large', 'Very Large']
        )
    
    # Create sales cycle categories
    if 'sales_cycle_days' in df.columns:
        buckets = config['analysis']['sales_cycle_buckets']
        df['sales_cycle_category'] = pd.cut(
            df['sales_cycle_days'],
            bins=[0, buckets['fast'], buckets['medium'], buckets['slow'], float('inf')],
            labels=['Fast', 'Medium', 'Slow', 'Very Slow']
        )
    
    # Create outcome binary (1 for Won, 0 for Lost)
    if 'outcome' in df.columns:
        df['outcome_binary'] = (df['outcome'] == 'Won').astype(int)
    
    # Calculate days in quarter (for temporal analysis)
    if 'created_date' in df.columns and 'closed_date' in df.columns:
        df['days_to_close'] = (df['closed_date'] - df['created_date']).dt.days
    
    return df


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a summary of the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Sales data
    
    Returns:
    --------
    dict
        Summary statistics
    """
    summary = {
        'total_deals': len(df),
        'date_range': {
            'start': df['created_date'].min() if 'created_date' in df.columns else None,
            'end': df['created_date'].max() if 'created_date' in df.columns else None,
        },
        'outcomes': df['outcome'].value_counts().to_dict() if 'outcome' in df.columns else {},
        'win_rate': (df['outcome'] == 'Won').mean() if 'outcome' in df.columns else None,
        'missing_values': df.isnull().sum().to_dict(),
        'columns': list(df.columns),
    }
    
    return summary
