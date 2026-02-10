# SkyGeni Sales Intelligence - Usage Guide

## Overview

This project has been refactored to use a single `main.py` entry point with command-line arguments, making it easier to run different parts of the analysis.

## Quick Start

### Run Complete Analysis
```bash
python main.py all
```

This will run:
1. Exploratory Data Analysis (EDA)
2. Model Training and Comparison
3. Root Cause Analysis (RCA)
4. Notebook Execution

### Run Individual Components

#### EDA Only
```bash
python main.py eda
```

#### Train Models Only
```bash
python main.py models
```

#### Generate Visualizations Only
```bash
python main.py visualizations
```

#### Generate RCA Only
```bash
python main.py rca
```

#### Execute Notebooks Only
```bash
python main.py notebooks
```

## Command-Line Options

```bash
python main.py [command] [options]

Commands:
    eda              Run exploratory data analysis
    models           Train and compare models
    visualizations   Generate all visualizations
    rca              Generate root cause analysis
    notebooks        Execute all notebooks
    all              Run complete analysis pipeline

Options:
    --output-dir OUTPUT_DIR      Output directory (default: outputs)
    --notebooks-dir NOTEBOOKS_DIR Notebooks directory (default: notebooks)
```

## Project Structure

```
SkyGeni/
├── main.py                          # Main entry point
├── src/
│   ├── data_loader.py              # Data loading utilities
│   ├── metrics.py                   # Custom business metrics
│   ├── visualizations.py            # Plotting functions
│   ├── win_rate_analyzer.py         # Statistical analysis
│   ├── model_trainer.py             # Model training and comparison
│   ├── rca_generator.py             # Root cause analysis
│   ├── visualization_generator.py   # Visualization orchestration
│   └── notebook_executor.py         # Notebook execution
├── notebooks/
│   ├── 01_problem_framing.md
│   ├── 02_eda_insights.ipynb
│   └── 03_win_rate_analysis.ipynb
├── outputs/
│   ├── insights/                    # Analysis results (CSV, JSON)
│   ├── visualizations/              # Generated charts (PNG)
│   └── models/                      # Trained models (PKL)
└── config/
    └── config.yaml                  # Configuration file
```

## Output Files

### Insights (`outputs/insights/`)
- `15_model_comparison.csv` - Model performance comparison
- `16_model_comparison_report.json` - Detailed model comparison
- `17_root_cause_analysis.json` - RCA results (JSON)
- `18_root_cause_analysis_report.md` - RCA report (Markdown)
- Various other analysis outputs

### Visualizations (`outputs/visualizations/`)
- `01_win_rate_trend.png` - Win rate over time
- `02_win_rate_by_industry.png` - Win rate by industry
- `11_model_comparison.png` - Model performance comparison
- `16_rca_top_contributors.png` - Top contributors to decline
- And more...

### Models (`outputs/models/`)
- `best_model_*.pkl` - Best performing model
- `all_models.pkl` - All trained models
- `scaler.pkl` - Feature scaler

## Examples

### Custom Output Directory
```bash
python main.py all --output-dir my_outputs
```

### Run Only Model Training
```bash
python main.py models
```

### Execute Notebooks in Custom Directory
```bash
python main.py notebooks --notebooks-dir my_notebooks
```

## Migration from Old Scripts

The old scripts (`generate_visualizations_and_models.py`, `run_analysis.py`, `run_all_notebooks.py`) have been replaced by `main.py`. 

**Old way:**
```bash
python generate_visualizations_and_models.py
python run_analysis.py
python run_all_notebooks.py
```

**New way:**
```bash
python main.py all
```

## Notes

- All helper functions are now in the `src/` directory
- Notebooks can be executed programmatically via `python main.py notebooks`
- The analysis is modular - you can run individual components as needed
- All outputs are saved to the `outputs/` directory by default
