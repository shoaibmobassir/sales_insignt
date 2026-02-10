"""
Model Training and Comparison Module

Handles training multiple models, comparing performance, and saving results.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import pickle
import json
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    xgb = None


class ModelTrainer:
    """Train and compare multiple ML models for win rate prediction."""
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize the model trainer.
        
        Parameters:
        -----------
        random_seed : int
            Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.models = {}
        self.results = {}
        self.trained_models = {}
        self.scaler = StandardScaler()
        self.feature_cols = []
        
    def prepare_models(self) -> Dict:
        """Prepare model dictionary with all models to compare."""
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, random_state=self.random_seed, class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_split=20,
                random_state=self.random_seed, class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, max_depth=5, random_state=self.random_seed
            ),
            'AdaBoost': AdaBoostClassifier(
                n_estimators=100, random_state=self.random_seed
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10, min_samples_split=20, random_state=self.random_seed, class_weight='balanced'
            ),
            'Naive Bayes': GaussianNB(),
            'SVM': SVC(
                probability=True, random_state=self.random_seed, class_weight='balanced'
            )
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                random_state=self.random_seed, eval_metric='logloss', use_label_encoder=False
            )
        
        return models
    
    def train_and_compare(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        feature_cols: List[str]
    ) -> Tuple[Dict, Dict, str]:
        """
        Train multiple models and compare their performance.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        feature_cols : List[str]
            List of feature column names
            
        Returns:
        --------
        tuple
            (results_dict, trained_models_dict, best_model_name)
        """
        self.feature_cols = feature_cols
        models = self.prepare_models()
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        trained_models = {}
        
        for name, model in models.items():
            print(f"  Training {name}...")
            
            # Use scaled data for models that need it
            if name in ['Logistic Regression', 'SVM', 'Naive Bayes']:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_proba = model.predict_proba(X_test_scaled)[:, 1]
                X_train_for_cv = X_train_scaled
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]
                X_train_for_cv = X_train
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_for_cv, y_train, cv=5, scoring='roc_auc')
            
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
                'scaler': self.scaler if name in ['Logistic Regression', 'SVM', 'Naive Bayes'] else None,
                'feature_names': feature_cols,
                'needs_scaling': name in ['Logistic Regression', 'SVM', 'Naive Bayes']
            }
            
            print(f"    Accuracy: {accuracy:.3f}, ROC-AUC: {roc_auc:.3f}")
        
        # Find best model
        comparison_df = pd.DataFrame(results).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        best_model_name = comparison_df.index[0]
        
        self.results = results
        self.trained_models = trained_models
        
        return results, trained_models, best_model_name
    
    def save_models(self, output_dir: Path, best_model_name: str):
        """
        Save trained models to disk.
        
        Parameters:
        -----------
        output_dir : Path
            Directory to save models
        best_model_name : str
            Name of the best performing model
        """
        output_dir.mkdir(exist_ok=True)
        
        # Save best model
        best_model = self.trained_models[best_model_name]
        model_save_path = output_dir / f"best_model_{best_model_name.lower().replace(' ', '_')}.pkl"
        with open(model_save_path, 'wb') as f:
            pickle.dump(best_model, f)
        print(f"  ✓ Saved best model ({best_model_name}) to {model_save_path}")
        
        # Save all models
        all_models_path = output_dir / "all_models.pkl"
        with open(all_models_path, 'wb') as f:
            pickle.dump(self.trained_models, f)
        print(f"  ✓ Saved all models to {all_models_path}")
        
        # Save scaler
        scaler_path = output_dir / "scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"  ✓ Saved scaler to {scaler_path}")
    
    def save_comparison_results(self, output_dir: Path, best_model_name: str):
        """
        Save model comparison results to CSV and JSON.
        
        Parameters:
        -----------
        output_dir : Path
            Directory to save results
        best_model_name : str
            Name of the best performing model
        """
        output_dir.mkdir(exist_ok=True)
        
        # Save CSV
        comparison_df = pd.DataFrame(self.results).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        csv_path = output_dir / "15_model_comparison.csv"
        comparison_df.to_csv(csv_path)
        print(f"  ✓ Saved model comparison to {csv_path}")
        
        # Save JSON report
        comparison_report = {
            "comparison_date": datetime.now().isoformat(),
            "best_model": best_model_name,
            "best_model_metrics": self.results[best_model_name],
            "all_model_results": self.results,
            "recommendations": {
                "best_overall": best_model_name,
                "best_accuracy": comparison_df['accuracy'].idxmax(),
                "best_roc_auc": comparison_df['roc_auc'].idxmax(),
                "most_stable": comparison_df['cv_std'].idxmin()
            },
            "summary": {
                "total_models_tested": len(self.results),
                "best_accuracy": float(comparison_df['accuracy'].max()),
                "best_roc_auc": float(comparison_df['roc_auc'].max()),
                "average_roc_auc": float(comparison_df['roc_auc'].mean())
            }
        }
        
        json_path = output_dir / "16_model_comparison_report.json"
        with open(json_path, 'w') as f:
            json.dump(comparison_report, f, indent=2, default=str)
        print(f"  ✓ Saved comparison report to {json_path}")
        
        return comparison_df
