# GPR-A Trading Strategy

A Python implementation of the Gaussian Process Regression with ATR-based risk management trading strategy.

## Overview

The GPR-A strategy uses:
- **Gaussian Process Regression (GPR)** with RBF kernel for price smoothing and trend detection
- **ATR-based** stop loss and take profit levels (3 targets)
- **ADX** for trend strength filtering
- **MACD** for entry confirmation
- **LONG ONLY** - no short positions

## Features

- Vectorized backtesting with `vectorbt`
- Parallel grid search optimization
- Scikit-learn GPR implementation
- Yahoo Finance data loading
- Comprehensive metrics (Sharpe, Drawdown, Win Rate)
- Visualization utilities for results analysis

## Installation

```bash
# Clone or download the repository
cd gpr-a_algo

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Run with default settings (TSLA, 4h timeframe)
python main.py

# Run with specific symbol and dates
python main.py --symbol AAPL --start 2023-01-01 --end 2024-01-01

# Quick test mode (limited parameters)
python main.py --quick

# Custom minimum return threshold
python main.py --min-return 0.15

# Specify workers
python main.py --workers 4
```

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--symbol` | Stock symbol | TSLA |
| `--start` | Start date (YYYY-MM-DD) | 180 days ago |
| `--end` | End date (YYYY-MM-DD) | Today |
| `--interval` | Data interval (1h, 1d, etc.) | 1h |
| `--resample` | Resample timeframe (4h, 1d) | 4h |
| `--min-return` | Minimum annual return target | 0.10 (10%) |
| `--workers` | Parallel workers (-1 = all) | -1 |
| `--quick` | Quick test mode | False |
| `--top-n` | Number of top results | 10 |
| `--config` | Config file path | config.yaml |

## Strategy Parameters

### GPR Indicator
- `gpr_window`: Lookback window (20-40)
- `length_scale`: RBF kernel length scale (1.0-2.5)
- `sigma`: Confidence band multiplier (0.5-1.5)

### Risk Management (ATR-based)
- `tp1_atr_mult`: Take Profit 1 multiplier (1.5-3.0)
- `tp2_atr_mult`: Take Profit 2 multiplier (3.5-6.0)
- `tp3_atr_mult`: Take Profit 3 multiplier (6.0 fixed)
- `sl_atr_mult`: Stop Loss multiplier (1.5-3.0)
- `trailing_stop_atr_mult`: Trailing Stop multiplier (1.5 fixed)

### Filters
- `adx_threshold`: ADX threshold for trend strength (15-25)
- `adx_period`: ADX calculation period (14)
- `atr_period`: ATR calculation period (10-20)

### MACD
- `macd_fast`: Fast EMA period (12)
- `macd_slow`: Slow EMA period (26)
- `macd_signal`: Signal line period (9)

## Entry Conditions (Long Only)

1. Price > GPR Upper Band
2. GPR trending up
3. MACD crossover (MACD > Signal)
4. ADX > threshold

## Exit Conditions

- **Stop Loss**: ATR × multiplier
- **Take Profit**: ATR × multiplier (3 targets: TP1, TP2, TP3)
- **Trailing Stop**: ATR × multiplier (1.5)
- **Signal exit**: MACD crossunder or ADX weak + price below GPR

## File Structure

```
gpr-a_algo/
├── main.py              # Main execution script
├── strategy.py          # GPR-A strategy class
├── indicators.py        # Technical indicators (GPR, ATR, ADX, MACD)
├── grid_search.py       # Parallel optimization
├── data_loader.py       # Yahoo Finance data loading
├── plotting.py          # Visualization utilities
├── config.yaml          # Configuration file
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## Output

Results are saved to `results/{symbol}/`:
- `all_results_YYYYMMDD_HHMMSS.csv` - All backtest results
- `top_results_YYYYMMDD_HHMMSS.csv` - Results meeting threshold
- `best_params.json` - Best parameter set
- `trades.csv` - Trade history

Plots are saved to `results/{symbol}/plots/`:
- `equity_curve.png` - Portfolio equity curve with drawdown
- `heatmap_*.png` - Parameter performance heatmaps
- `metrics_distribution.png` - Distribution of key metrics
- `correlation_matrix.png` - Parameter-metric correlations
- `top_results_summary.png` - Top parameter sets summary

## Example Output

```
============================================================
GPR-A STRATEGY BACKTEST RESULTS
============================================================
Total Return:        7.00%
Annualized Return:  43.00%
Sharpe Ratio:        5.023
Max Drawdown:        -1.70%
Win Rate:           75.00%
Profit Factor:       4.532
Total Trades:           4
============================================================
```

## License

MIT License

## Disclaimer

This software is for educational purposes only. Trading financial instruments carries risk. Past performance does not guarantee future results. Always test thoroughly before using with real capital.

---

Version 2.0 - March 2026
