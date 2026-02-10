# Model Comparison & Visualization Summary

## Overview

This document summarizes the model comparison analysis and visualizations generated for the SkyGeni Sales Intelligence project.

## Models Tested

We compared **7 different machine learning models** to identify the best approach for win rate prediction:

1. **Logistic Regression** - Linear model with interpretable coefficients
2. **Random Forest** - Ensemble of decision trees
3. **Gradient Boosting** - Sequential ensemble learning
4. **AdaBoost** - Adaptive boosting
5. **Decision Tree** - Single decision tree
6. **Naive Bayes** - Probabilistic classifier
7. **SVM (Support Vector Machine)** - Kernel-based classifier

## Model Performance Comparison

### Best Overall Model: **Decision Tree**
- **ROC-AUC**: 0.516 (highest)
- **Accuracy**: 0.526
- **Precision**: 0.465
- **Recall**: 0.305
- **F1-Score**: 0.368

### Performance Rankings

| Model | Accuracy | ROC-AUC | Best For |
|-------|----------|---------|----------|
| AdaBoost | **0.546** | 0.503 | Highest Accuracy |
| Decision Tree | 0.526 | **0.516** | Best ROC-AUC |
| Naive Bayes | 0.521 | 0.507 | Balanced Performance |
| Gradient Boosting | 0.512 | 0.495 | Ensemble Method |
| Random Forest | 0.508 | 0.503 | Feature Importance |
| SVM | 0.508 | 0.504 | High Recall |
| Logistic Regression | 0.499 | 0.506 | Interpretability |

### Key Findings

1. **Best Accuracy**: AdaBoost (54.6%) - but has very low recall (9.7%)
2. **Best ROC-AUC**: Decision Tree (51.6%) - best overall predictive power
3. **Most Stable**: AdaBoost (lowest CV std: 0.005)
4. **Best Recall**: SVM (52.5%) - best at identifying won deals
5. **Best F1-Score**: SVM (49.2%) - best balance of precision and recall

## Model Selection Recommendations

### For Interpretability:
- **Logistic Regression** - Provides interpretable coefficients
- **Decision Tree** - Visual decision rules

### For Accuracy:
- **AdaBoost** - Highest accuracy but poor recall
- **Decision Tree** - Good balance

### For Production:
- **Decision Tree** - Best ROC-AUC, reasonable performance
- **SVM** - Best F1-score, good recall

### For Feature Importance:
- **Random Forest** - Provides feature importance scores
- **Gradient Boosting** - Sequential feature learning

## Visualizations Generated

### 1. Win Rate Analysis (10 visualizations)
- Win rate trend by quarter
- Win rate by industry, region, product type, lead source
- Win rate heatmap (industry × region)
- Sales cycle distribution
- Rep performance scatter plot
- Deal amount distribution
- Pipeline health score trend
- Win rate by deal stage
- Win rate comparison (recent vs earlier)

### 2. Model Comparison (5 visualizations)
- Model performance comparison (all metrics)
- ROC-AUC comparison
- Cross-validation scores with error bars
- Confusion matrix for best model
- Feature importance comparison (tree-based models)

## Saved Models

1. **Best Model**: `best_model_decision_tree.pkl`
   - Decision Tree classifier
   - Ready for deployment

2. **All Models**: `all_models.pkl`
   - All 7 trained models
   - For ensemble or comparison

3. **Scaler**: `scaler.pkl`
   - StandardScaler for feature normalization
   - Required for Logistic Regression, SVM, Naive Bayes

## Insights from Model Comparison

### Why Models Perform Similarly

All models show similar performance (ROC-AUC ~0.50-0.52), suggesting:

1. **Limited Signal in Features**: The features may not contain strong predictive signals
2. **Class Imbalance**: Win rate is ~45%, creating a challenging prediction task
3. **Non-linear Relationships**: Linear models (Logistic Regression) perform similarly to non-linear ones
4. **Feature Engineering Needed**: May need more sophisticated feature engineering

### Recommendations for Improvement

1. **Feature Engineering**:
   - Create interaction features
   - Add temporal features (time since last contact, etc.)
   - Include external data (market conditions, competition)

2. **Ensemble Methods**:
   - Combine multiple models (voting classifier)
   - Use stacking or blending

3. **Hyperparameter Tuning**:
   - Grid search or Bayesian optimization
   - Cross-validation for robust evaluation

4. **Additional Data**:
   - Deal quality signals
   - Buyer intent indicators
   - Competitive intelligence

## Files Generated

### Visualizations (15 files)
- 10 HTML interactive charts
- 5 PNG static images
- Location: `outputs/visualizations/`

### Models (3 files)
- Best model pickle file
- All models pickle file
- Scaler pickle file
- Location: `outputs/models/`

### Analysis Results (2 files)
- Model comparison CSV
- Model comparison report JSON
- Location: `outputs/insights/`

## Usage

### Load Best Model:
```python
import pickle

with open('outputs/models/best_model_decision_tree.pkl', 'rb') as f:
    model_data = pickle.load(f)
    
model = model_data['model']
scaler = model_data['scaler']  # None for Decision Tree
feature_names = model_data['feature_names']
```

### Load All Models:
```python
with open('outputs/models/all_models.pkl', 'rb') as f:
    all_models = pickle.load(f)
    
# Access any model
lr_model = all_models['Logistic Regression']['model']
```

## Conclusion

While no single model dramatically outperforms others, the **Decision Tree** model provides the best balance of:
- Predictive power (ROC-AUC)
- Interpretability
- Simplicity

For production use, consider:
1. Using Decision Tree for initial deployment
2. Implementing ensemble methods for improved performance
3. Continuous model retraining as new data arrives
4. A/B testing different models in production
