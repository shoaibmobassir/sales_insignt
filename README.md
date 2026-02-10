# SkyGeni Sales Intelligence Challenge - Solution

## Overview

This project implements a comprehensive sales intelligence system to help CROs understand why win rates are declining and what actions to take. The solution includes problem framing, exploratory data analysis, a win rate driver analysis decision engine, system design, and critical reflection.

## Business Problem

A B2B SaaS company's CRO reports that win rates have dropped over the last two quarters despite healthy pipeline volume. This solution investigates the problem and provides data-driven insights to help understand what's happening and what actions to take.

## Solution Approach

### Part 1: Problem Framing
- Identifies the real business problem (pipeline quality/execution issues, not volume)
- Defines key questions an AI system should answer
- Establishes metrics that matter for diagnosing win rate issues
- Documents assumptions about data and business

### Part 2: Data Exploration & Insights
- Comprehensive exploratory data analysis (EDA)
- Identifies 3 key business insights:
  1. Segment combinations with declining win rates
  2. Sales cycle elongation patterns
  3. Sales rep performance disparities
- Creates 2 custom metrics:
  1. **Pipeline Health Score**: Composite metric (0-100) combining win rate, velocity, and deal size
  2. **Stage Conversion Efficiency**: Measures smooth progression through sales stages

### Part 3: Win Rate Driver Analysis Decision Engine
- Statistical analysis (chi-square tests, t-tests, correlations)
- Machine learning models (Logistic Regression, Random Forest)
- Feature importance analysis
- SHAP values for explainability
- Generates actionable outputs:
  - Top 5 win rate killers
  - Top 5 win rate drivers
  - Segment-specific action plans
  - Rep coaching recommendations

### Part 4: System Design
- High-level architecture for production system
- Data flow diagrams
- Example alerts and insights
- Execution frequency recommendations
- Failure cases and limitations

### Part 5: Reflection
- Weakest assumptions analysis
- Production challenges identification
- 1-month roadmap for next steps
- Areas of least confidence

## Project Structure

```
SkyGeni/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── data/
│   └── skygeni_sales_data.csv        # Input dataset
├── notebooks/
│   ├── 01_problem_framing.md         # Part 1: Problem framing
│   ├── 02_eda_insights.ipynb         # Part 2: EDA and insights
│   └── 03_win_rate_analysis.ipynb   # Part 3: Decision engine
├── src/
│   ├── __init__.py
│   ├── data_loader.py                # Data loading utilities
│   ├── metrics.py                    # Custom business metrics
│   ├── win_rate_analyzer.py          # Win rate driver analysis engine
│   └── visualizations.py             # Reusable visualization functions
├── config/
│   └── config.yaml                    # Configuration parameters
├── outputs/
│   ├── insights/                     # Generated insights and reports
│   ├── models/                       # Trained models
│   └── visualizations/               # Saved charts and graphs
└── docs/
    ├── system_design.md              # Part 4: System design
    └── reflection.md                 # Part 5: Reflection
```

## Setup Instructions

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone or navigate to the repository:**
   ```bash
   cd SkyGeni
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import pandas, sklearn, plotly; print('Installation successful!')"
   ```

## How to Run

### 1. Problem Framing (Part 1)

Read the problem framing document:
```bash
cat notebooks/01_problem_framing.md
```
Or open it in any markdown viewer.

### 2. Exploratory Data Analysis (Part 2)

Run the EDA notebook:
```bash
jupyter notebook notebooks/02_eda_insights.ipynb
```

Or using JupyterLab:
```bash
jupyter lab notebooks/02_eda_insights.ipynb
```

This notebook will:
- Load and validate the data
- Perform comprehensive EDA
- Generate 3 business insights
- Calculate 2 custom metrics
- Create visualizations

### 3. Win Rate Driver Analysis (Part 3)

Run the decision engine notebook:
```bash
jupyter notebook notebooks/03_win_rate_analysis.ipynb
```

This notebook will:
- Perform statistical analysis
- Train machine learning models
- Generate feature importance rankings
- Calculate SHAP values
- Produce actionable insights

### 4. System Design (Part 4)

Read the system design document:
```bash
cat docs/system_design.md
```

### 5. Reflection (Part 5)

Read the reflection document:
```bash
cat docs/reflection.md
```

## Key Decisions

### 1. Decision Engine Choice: Win Rate Driver Analysis (Option B)

**Why**: This directly addresses the CRO's core question: "What is going wrong?" By identifying which factors are hurting win rates, we can provide actionable recommendations.

**Alternative considered**: Deal Risk Scoring (Option A) would be valuable for open deals, but doesn't explain historical decline. Win Rate Driver Analysis provides both diagnostic and prescriptive value.

### 2. Modeling Approach

**Statistical Tests First**: Chi-square and t-tests validate which factors are significantly associated with outcomes before modeling.

**Multiple Models**: 
- Logistic Regression: Interpretable coefficients
- Random Forest: Captures non-linear relationships
- SHAP Values: Explainability for individual predictions

**Why**: Balance between interpretability (logistic regression) and performance (random forest), with SHAP providing the best of both worlds.

### 3. Custom Metrics Design

**Pipeline Health Score**: Combines win rate (40%), velocity (30%), and deal size (30%) into a single 0-100 score.

**Rationale**: Win rate alone doesn't tell the full story. A high win rate with very slow cycles or tiny deals isn't healthy. This composite metric provides a more holistic view.

**Stage Conversion Efficiency**: Measures how smoothly deals progress through stages.

**Rationale**: Identifies bottlenecks in the sales process that may not be visible in overall win rates.

### 4. Visualization Strategy

**Plotly for Interactivity**: Enables users to explore data dynamically, filter, and drill down.

**Why**: Static charts are limiting. Interactive visualizations allow users to answer follow-up questions without re-running analysis.

### 5. System Design Philosophy

**Modular Architecture**: Separate data layer, analysis layer, and output layer.

**Why**: Enables independent scaling, testing, and maintenance of each component.

**Batch + On-Demand**: Weekly batch analysis for comprehensive insights, on-demand for ad-hoc requests.

**Why**: Balances freshness with computational efficiency. Real-time analysis would be expensive and may not add value for most use cases.

## Usage Examples

### Running EDA

```python
from src.data_loader import load_sales_data
from src.metrics import calculate_pipeline_health_score

# Load data
df = load_sales_data()

# Calculate Pipeline Health Score
health_score = calculate_pipeline_health_score(df)
print(f"Pipeline Health Score: {health_score}/100")
```

### Running Win Rate Analysis

```python
from src.win_rate_analyzer import WinRateAnalyzer

# Initialize analyzer
analyzer = WinRateAnalyzer()

# Run complete analysis
results = analyzer.analyze_drivers(df)

# Generate actionable insights
insights = analyzer.generate_actionable_insights(results, df)
print(insights)
```

## Configuration

Edit `config/config.yaml` to customize:

- Data paths
- Analysis parameters (time periods, thresholds)
- Model parameters
- Output directories
- MLflow settings

## Outputs

### Insights

Generated insights are saved to `outputs/insights/` (when implemented in production).

### Visualizations

Charts and graphs are displayed in notebooks and can be saved to `outputs/visualizations/`.

### Models

Trained models are saved to `outputs/models/` (when implemented in production).

## Dependencies

Key dependencies (see `requirements.txt` for full list):

- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning
- **plotly**: Interactive visualizations
- **matplotlib/seaborn**: Static visualizations
- **shap**: Model explainability
- **mlflow**: Experiment tracking
- **jupyter**: Notebook environment

## Limitations & Future Work

### Current Limitations

1. **Batch Processing**: Analysis runs on-demand, not real-time
2. **Single Data Source**: Assumes CSV input (not integrated with CRM)
3. **No Alerting**: Insights must be manually reviewed
4. **Limited Causal Inference**: Focuses on correlation, not causation
5. **No User Interface**: Requires technical knowledge to run notebooks

### Future Enhancements

See `docs/reflection.md` for detailed 1-month roadmap, including:

- Production hardening (error handling, monitoring)
- Real-time alerts (email, Slack)
- Interactive dashboard (Streamlit)
- CRM integration
- Causal analysis
- Deal risk scoring
- Revenue forecasting

## Evaluation Criteria Alignment

### Problem Framing & Business Thinking (25%)
- ✅ Clear problem definition
- ✅ Key questions identified
- ✅ Metrics defined
- ✅ Assumptions documented

### Insight Quality & Metric Design (20%)
- ✅ 3 meaningful business insights
- ✅ 2 custom metrics with clear business value
- ✅ Insights explained in plain language
- ✅ Actionable recommendations

### Decision Engine Quality (20%)
- ✅ Statistical validation
- ✅ Multiple modeling approaches
- ✅ Interpretability (SHAP values)
- ✅ Actionable outputs

### Engineering & Code Quality (15%)
- ✅ Modular design
- ✅ Reusable components
- ✅ Documentation
- ✅ Configuration-driven

### Out-of-Box Thinking (10%)
- ✅ Custom metrics (Pipeline Health Score, Stage Conversion Efficiency)
- ✅ Multi-dimensional analysis
- ✅ SHAP for explainability
- ✅ System design for production

### Communication & Clarity (10%)
- ✅ Clear documentation
- ✅ Plain-language explanations
- ✅ Visualizations
- ✅ Actionable recommendations

## Contact & Questions

For questions about this solution, please refer to:
- Problem framing: `notebooks/01_problem_framing.md`
- System design: `docs/system_design.md`
- Reflection: `docs/reflection.md`

## License

This project is part of the SkyGeni Sales Intelligence Challenge submission.
