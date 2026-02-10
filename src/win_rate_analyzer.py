"""
Win Rate Driver Analysis Engine for SkyGeni Sales Intelligence.

This module provides statistical analysis and modeling capabilities to identify
which factors drive win/loss outcomes and quantify their impact.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None


class WinRateAnalyzer:
    """
    Analyzes win rate drivers using statistical tests and machine learning models.
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize the analyzer.
        
        Parameters:
        -----------
        random_seed : int
            Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.logistic_model = None
        self.random_forest_model = None
        self.feature_names = []
        self.shap_explainer = None
        
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for modeling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data with outcome column
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Create temporal features
        if 'created_date' in df.columns:
            df['quarter'] = df['created_date'].dt.quarter
            df['month'] = df['created_date'].dt.month
            df['day_of_week'] = df['created_date'].dt.dayofweek
        
        # Create deal size categories (already in data_loader, but ensure it exists)
        if 'deal_size_category' not in df.columns and 'deal_amount' in df.columns:
            df['deal_size_category'] = pd.cut(
                df['deal_amount'],
                bins=[0, 10000, 50000, 100000, float('inf')],
                labels=['Small', 'Medium', 'Large', 'Very Large']
            )
        
        # Create sales cycle categories
        if 'sales_cycle_category' not in df.columns and 'sales_cycle_days' in df.columns:
            df['sales_cycle_category'] = pd.cut(
                df['sales_cycle_days'],
                bins=[0, 30, 60, 90, float('inf')],
                labels=['Fast', 'Medium', 'Slow', 'Very Slow']
            )
        
        # Create interaction features
        if 'industry' in df.columns and 'region' in df.columns:
            df['industry_region'] = df['industry'] + '_' + df['region']
        
        if 'product_type' in df.columns and 'lead_source' in df.columns:
            df['product_lead_source'] = df['product_type'] + '_' + df['lead_source']
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features for modeling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with categorical features
        fit : bool
            Whether to fit encoders (True) or transform only (False)
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with encoded features
        """
        df = df.copy()
        
        categorical_cols = [
            'industry', 'region', 'product_type', 'lead_source',
            'sales_rep_id', 'deal_stage', 'deal_size_category',
            'sales_cycle_category', 'industry_region', 'product_lead_source'
        ]
        
        # Filter to columns that exist
        categorical_cols = [col for col in categorical_cols if col in df.columns]
        
        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    df[col] = df[col].astype(str)
                    df[col] = df[col].map(
                        dict(zip(le.classes_, le.transform(le.classes_)))
                    ).fillna(-1).astype(int)
        
        return df
    
    def statistical_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform statistical tests to identify significant drivers.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data with outcome column
        
        Returns:
        --------
        dict
            Dictionary with statistical test results
        """
        results = {
            'categorical_tests': {},
            'continuous_tests': {},
            'correlations': {}
        }
        
        # Categorical variables: Chi-square tests
        categorical_vars = ['industry', 'region', 'product_type', 'lead_source',
                           'sales_rep_id', 'deal_stage', 'deal_size_category',
                           'sales_cycle_category']
        categorical_vars = [v for v in categorical_vars if v in df.columns]
        
        for var in categorical_vars:
            contingency = pd.crosstab(df[var], df['outcome'])
            if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
                results['categorical_tests'][var] = {
                    'chi2': chi2,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
        
        # Continuous variables: T-tests
        continuous_vars = ['deal_amount', 'sales_cycle_days']
        continuous_vars = [v for v in continuous_vars if v in df.columns]
        
        for var in continuous_vars:
            won_values = df[df['outcome'] == 'Won'][var].dropna()
            lost_values = df[df['outcome'] == 'Lost'][var].dropna()
            
            if len(won_values) > 0 and len(lost_values) > 0:
                t_stat, p_value = stats.ttest_ind(won_values, lost_values)
                results['continuous_tests'][var] = {
                    'mean_won': won_values.mean(),
                    'mean_lost': lost_values.mean(),
                    'difference': won_values.mean() - lost_values.mean(),
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
        
        # Correlation analysis
        if 'outcome_binary' in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if col != 'outcome_binary':
                    corr = df[col].corr(df['outcome_binary'])
                    if not np.isnan(corr):
                        results['correlations'][col] = {
                            'correlation': corr,
                            'abs_correlation': abs(corr)
                        }
        
        return results
    
    def train_models(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
        """
        Train logistic regression and random forest models.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable (binary: 1 for Won, 0 for Lost)
        test_size : float
            Proportion of data for testing
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=y
        )
        
        # Scale features for logistic regression
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train logistic regression
        self.logistic_model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_seed,
            class_weight='balanced'
        )
        self.logistic_model.fit(X_train_scaled, y_train)
        
        # Train random forest
        self.random_forest_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            random_state=self.random_seed,
            class_weight='balanced'
        )
        self.random_forest_model.fit(X_train, y_train)
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Evaluate models
        lr_pred = self.logistic_model.predict(X_test_scaled)
        lr_proba = self.logistic_model.predict_proba(X_test_scaled)[:, 1]
        rf_pred = self.random_forest_model.predict(X_test)
        rf_proba = self.random_forest_model.predict_proba(X_test)[:, 1]
        
        results = {
            'logistic_regression': {
                'accuracy': (lr_pred == y_test).mean(),
                'roc_auc': roc_auc_score(y_test, lr_proba),
                'classification_report': classification_report(y_test, lr_pred, output_dict=True)
            },
            'random_forest': {
                'accuracy': (rf_pred == y_test).mean(),
                'roc_auc': roc_auc_score(y_test, rf_proba),
                'classification_report': classification_report(y_test, rf_pred, output_dict=True)
            }
        }
        
        return results
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from both models.
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with feature importance scores
        """
        if self.logistic_model is None or self.random_forest_model is None:
            raise ValueError("Models not trained. Call train_models() first.")
        
        # Logistic regression coefficients (absolute value)
        lr_coef = np.abs(self.logistic_model.coef_[0])
        lr_importance = pd.DataFrame({
            'feature': self.feature_names,
            'logistic_regression_importance': lr_coef
        })
        
        # Random forest feature importance
        rf_importance = pd.DataFrame({
            'feature': self.feature_names,
            'random_forest_importance': self.random_forest_model.feature_importances_
        })
        
        # Combine
        importance_df = lr_importance.merge(rf_importance, on='feature')
        importance_df['average_importance'] = (
            importance_df['logistic_regression_importance'] +
            importance_df['random_forest_importance']
        ) / 2
        
        importance_df = importance_df.sort_values('average_importance', ascending=False)
        
        return importance_df
    
    def get_shap_values(self, X_sample: pd.DataFrame, max_samples: int = 100) -> Tuple[np.ndarray, Any]:
        """
        Calculate SHAP values for model interpretability.
        
        Parameters:
        -----------
        X_sample : pd.DataFrame
            Sample of features to explain
        max_samples : int
            Maximum number of samples to use
        
        Returns:
        --------
        tuple
            (SHAP values, SHAP explainer)
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is not installed. Install it with: pip install shap")
        
        if self.random_forest_model is None:
            raise ValueError("Random forest model not trained.")
        
        # Sample if too large
        if len(X_sample) > max_samples:
            X_sample = X_sample.sample(n=max_samples, random_state=self.random_seed)
        
        explainer = shap.TreeExplainer(self.random_forest_model)
        shap_values = explainer.shap_values(X_sample)
        
        self.shap_explainer = explainer
        
        return shap_values, explainer
    
    def analyze_drivers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Complete driver analysis pipeline.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data
        
        Returns:
        --------
        dict
            Complete analysis results
        """
        # Prepare data
        df_prepared = self.prepare_features(df)
        
        # Statistical analysis
        stats_results = self.statistical_analysis(df_prepared)
        
        # Prepare features for modeling
        feature_cols = [
            'industry', 'region', 'product_type', 'lead_source',
            'sales_rep_id', 'deal_stage', 'deal_size_category',
            'sales_cycle_category', 'deal_amount', 'sales_cycle_days',
            'quarter', 'month', 'industry_region', 'product_lead_source'
        ]
        feature_cols = [col for col in feature_cols if col in df_prepared.columns]
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_prepared[feature_cols + ['outcome']], fit=True)
        
        # Prepare X and y
        X = df_encoded[feature_cols]
        y = df_encoded['outcome_binary'] if 'outcome_binary' in df_encoded.columns else (
            df_prepared['outcome'] == 'Won'
        ).astype(int)
        
        # Train models
        model_results = self.train_models(X, y)
        
        # Get feature importance
        feature_importance = self.get_feature_importance()
        
        # Get SHAP values (sample) if available
        try:
            shap_values, shap_explainer = self.get_shap_values(X.sample(min(100, len(X))))
            shap_available = True
        except (ImportError, Exception) as e:
            shap_values = None
            shap_explainer = None
            shap_available = False
        
        return {
            'statistical_tests': stats_results,
            'model_performance': model_results,
            'feature_importance': feature_importance,
            'shap_values': shap_values,
            'shap_explainer': shap_explainer,
            'shap_available': shap_available,
            'feature_names': self.feature_names
        }
    
    def generate_actionable_insights(self, analysis_results: Dict[str, Any], 
                                     df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate actionable insights from analysis results.
        
        Parameters:
        -----------
        analysis_results : dict
            Results from analyze_drivers()
        df : pd.DataFrame
            Original sales data
        
        Returns:
        --------
        dict
            Actionable insights and recommendations
        """
        insights = {
            'top_win_rate_killers': [],
            'top_win_rate_drivers': [],
            'segment_insights': {},
            'rep_recommendations': []
        }
        
        # Get top negative drivers from feature importance
        feature_importance = analysis_results['feature_importance']
        
        # Analyze categorical variables for specific recommendations
        from src.metrics import calculate_win_rate_by_dimension
        
        # Industry analysis
        industry_wr = calculate_win_rate_by_dimension(df, 'industry', min_samples=20)
        if len(industry_wr) > 0:
            worst_industry = industry_wr.iloc[-1]
            best_industry = industry_wr.iloc[0]
            insights['top_win_rate_killers'].append({
                'factor': 'Industry',
                'value': worst_industry['industry'],
                'win_rate': worst_industry['win_rate'] * 100,
                'impact': f"Win rate {worst_industry['win_rate']*100:.1f}% below average"
            })
            insights['top_win_rate_drivers'].append({
                'factor': 'Industry',
                'value': best_industry['industry'],
                'win_rate': best_industry['win_rate'] * 100,
                'impact': f"Win rate {best_industry['win_rate']*100:.1f}% above average"
            })
        
        # Region analysis
        region_wr = calculate_win_rate_by_dimension(df, 'region', min_samples=20)
        if len(region_wr) > 0:
            worst_region = region_wr.iloc[-1]
            best_region = region_wr.iloc[0]
            insights['top_win_rate_killers'].append({
                'factor': 'Region',
                'value': worst_region['region'],
                'win_rate': worst_region['win_rate'] * 100,
                'impact': f"Win rate {worst_region['win_rate']*100:.1f}% below average"
            })
            insights['top_win_rate_drivers'].append({
                'factor': 'Region',
                'value': best_region['region'],
                'win_rate': best_region['win_rate'] * 100,
                'impact': f"Win rate {best_region['win_rate']*100:.1f}% above average"
            })
        
        # Rep recommendations
        rep_wr = calculate_win_rate_by_dimension(df, 'sales_rep_id', min_samples=20)
        if len(rep_wr) > 0:
            avg_wr = rep_wr['win_rate'].mean()
            underperformers = rep_wr[rep_wr['win_rate'] < avg_wr * 0.8]
            for _, rep in underperformers.head(5).iterrows():
                insights['rep_recommendations'].append({
                    'rep_id': rep['sales_rep_id'],
                    'win_rate': rep['win_rate'] * 100,
                    'deals': rep['total_deals'],
                    'recommendation': 'Provide targeted coaching and review best practices from top performers'
                })
        
        return insights
