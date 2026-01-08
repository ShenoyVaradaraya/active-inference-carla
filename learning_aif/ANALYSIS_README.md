# Performance Analysis for Discretization Studies

This directory contains tools for analyzing the performance of the adaptive active inference controller across different state space discretizations.

## Overview

The analysis system consists of three main components:

1. **Batch Simulation Runner** (`batch_runner.py`) - Automatically runs simulations with different discretization parameters
2. **Performance Analyzer** (`analysis.py`) - Calculates comprehensive performance metrics from simulation data
3. **Plot Generator** (`plot_analysis.py`) - Creates visualizations comparing performance across discretizations

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_analysis.txt
```

### 2. Run Complete Analysis Pipeline

```bash
python run_analysis.py
```

This will:
- Run simulations with discretizations: [21, 31, 41, 51, 61, 71, 81] states
- Analyze performance metrics
- Generate comprehensive plots

### 3. Customize Analysis

```bash
# Test specific discretizations
python run_analysis.py --num_states_list 21 31 51 81

# Use non-adaptive controller
python run_analysis.py --adaptive

# Shorter simulations for testing
python run_analysis.py --duration 100
```

## Individual Components

### Batch Simulation Runner

```bash
python batch_runner.py --num_states_list 21 31 41 51 --duration 200
```

### Performance Analysis

```bash
python analysis.py --data_dir results/data --output_dir results/analysis
```

### Plot Generation

```bash
python plot_analysis.py --data_dir results/data --output_dir results/plots
```

## Output Structure

```
results/
├── data/                           # Simulation CSV files
│   ├── headway_data_states21_*.csv
│   ├── headway_data_states31_*.csv
│   └── ...
├── analysis/                       # Analysis results
│   └── performance_summary.csv
└── plots/                          # Generated plots
    ├── timeseries/
    │   └── time_series_comparison.png
    ├── statistical/
    │   ├── statistical_comparison.png
    │   └── box_plots.png
    ├── heatmaps/
    │   └── performance_heatmaps.png
    └── dashboard/
        └── performance_dashboard.png
```

## Performance Metrics

The analysis calculates the following metrics:

### Headway Tracking
- **RMSE**: Root Mean Square Error of headway tracking
- **MAE**: Mean Absolute Error
- **Max Error**: Maximum tracking error
- **Settling Time**: Time to reach steady state
- **Overshoot**: Percentage overshoot

### Velocity Performance
- **Velocity RMSE**: Root mean square velocity tracking error
- **Velocity Variance**: Smoothness of velocity profile
- **Acceleration Variance**: Control smoothness

### Control Effort
- **Control Variance**: Variance in control actions
- **Jerk Variance**: Rate of change of acceleration
- **Control Effort**: Total control energy

## Plot Types

### Time Series Plots
- Headway tracking over time for all discretizations
- Velocity profiles comparison
- Acceleration profiles comparison
- Headway error evolution

### Statistical Comparison
- Bar charts comparing key metrics across discretizations
- Box plots showing error distributions
- Performance ranking visualizations

### Heatmaps
- Performance metrics vs discretization parameter
- Color-coded performance comparison

### Dashboard
- Comprehensive multi-panel overview
- Best performance identification
- Summary statistics

## Customization

### Adding New Metrics

Edit `analysis.py` to add new performance metrics:

```python
def calculate_custom_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
    # Your custom metric calculations
    return {'custom_metric': value}
```

### Custom Plot Types

Edit `plot_analysis.py` to add new visualization types:

```python
def plot_custom_visualization(self, save: bool = True) -> None:
    # Your custom plotting code
    pass
```

### Different Discretization Ranges

Modify the default discretization list in any script:

```python
num_states_list = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101]
```

## Troubleshooting

### Common Issues

1. **No CSV files found**: Ensure simulations completed successfully
2. **Missing dependencies**: Install requirements_analysis.txt
3. **CARLA connection issues**: Check CARLA server is running
4. **Memory issues**: Reduce simulation duration or discretization range

### Log Files

Check log files for detailed error information:
- `batch_run_*.log` - Simulation logs
- `analysis_pipeline_*.log` - Complete pipeline logs

## Advanced Usage

### Parallel Simulations

For faster execution, run multiple simulations in parallel:

```bash
# Terminal 1
python main.py --num_states 21 --duration 200

# Terminal 2  
python main.py --num_states 31 --duration 200

# Terminal 3
python main.py --num_states 41 --duration 200
```

### Custom Analysis

Create custom analysis scripts:

```python
from analysis import PerformanceAnalyzer

analyzer = PerformanceAnalyzer('results/data')
analyzer.load_data()
metrics = analyzer.analyze_all()

# Custom analysis here
```

## Results Interpretation

### Best Discretization Selection

The analysis identifies the best discretization based on:
1. **Headway RMSE** (primary metric)
2. **Control smoothness** (secondary metric)
3. **Settling time** (tertiary metric)

### Performance Trends

Look for:
- **Diminishing returns**: Performance plateaus beyond certain discretization
- **Computational trade-offs**: Higher discretization = more computation
- **Stability**: Consistent performance across multiple runs

### Statistical Significance

For robust results:
1. Run multiple simulations per discretization
2. Use statistical tests to compare performance
3. Consider confidence intervals in analysis


