"""
GPR-A Trading Strategy - Main Execution Script

This script runs the complete GPR-A trading strategy pipeline:
1. Load market data from Yahoo Finance
2. Run grid search optimization
3. Analyze and save results

Target: >10% annualized return with GPR-based smoothing
"""

import os
import json
import yaml
import argparse
from datetime import datetime

import pandas as pd
import numpy as np

from data_loader import load_data, resample_to_4h, get_default_date_range, validate_data
from grid_search import grid_search, save_results, print_top_results
from strategy import GPRAStrategy


def load_config(config_path="config.yaml"):
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def get_default_param_grid():
    """Return default parameter grid for optimization."""
    return {
        "gpr_window": [20, 25, 30, 35, 40],
        "length_scale": [1.0, 1.5, 2.0, 2.5],
        "sigma": [0.5, 1.0, 1.5],
        "adx_threshold": [15, 20, 25],
        "tp1_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "tp2_atr_mult": [3.5, 4.0, 4.5, 5.0, 6.0],
        "sl_atr_mult": [1.5, 2.0, 2.5, 3.0],
        "atr_period": [10, 14, 20],
    }


def main():
    """Main execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="GPR-A Trading Strategy")
    parser.add_argument("--symbol", type=str, default="TSLA", help="Stock symbol")
    parser.add_argument(
        "--start", type=str, default=None, help="Start date (YYYY-MM-DD)"
    )
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--interval", type=str, default="1h", help="Data interval")
    parser.add_argument("--resample", type=str, default="4h", help="Resample timeframe")
    parser.add_argument(
        "--min-return", type=float, default=0.10, help="Minimum annual return threshold"
    )
    parser.add_argument(
        "--workers", type=int, default=-1, help="Number of parallel workers"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Config file path"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run quick test with limited parameters"
    )
    parser.add_argument(
        "--top-n", type=int, default=10, help="Number of top results to display"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Set default dates if not provided
    if args.start is None or args.end is None:
        default_start, default_end = get_default_date_range(days=180)
        args.start = args.start or default_start
        args.end = args.end or default_end

    print(f"\n{'=' * 80}")
    print(f"GPR-A TRADING STRATEGY")
    print(f"Gaussian Process Regression with ATR-based Risk Management")
    print(f"{'=' * 80}")
    print(f"Symbol:      {args.symbol}")
    print(f"Start Date:  {args.start}")
    print(f"End Date:    {args.end}")
    print(f"Interval:    {args.interval}")
    print(f"Resample:    {args.resample}")
    print(f"Min Return:  {args.min_return * 100:.1f}%")
    print(f"Workers:     {args.workers if args.workers > 0 else 'All CPUs'}")
    print(f"{'=' * 80}\n")

    # Load data
    try:
        raw_data = load_data(args.symbol, args.start, args.end, args.interval)

        if not validate_data(raw_data, min_rows=200):
            print("ERROR: Data validation failed")
            return 1

        # Resample to target timeframe
        if args.resample and args.resample != args.interval:
            data = resample_to_4h(raw_data) if args.resample == "4h" else raw_data
        else:
            data = raw_data

        if not validate_data(data, min_rows=100):
            print("ERROR: Insufficient data after resampling")
            return 1

    except Exception as e:
        print(f"ERROR: Failed to load data: {str(e)}")
        return 1

    # Define parameter grid
    if args.quick:
        # Limited grid for quick testing
        param_grid = {
            "gpr_window": [25, 30, 35],
            "length_scale": [1.0, 1.5],
            "sigma": [0.5, 1.0],
            "adx_threshold": [20, 25],
            "tp1_atr_mult": [2.0, 2.5],
            "tp2_atr_mult": [4.0, 5.0],
            "sl_atr_mult": [2.0, 2.5],
            "atr_period": [14],
        }
        print("QUICK MODE: Using limited parameter grid for faster testing\n")
    else:
        param_grid = get_default_param_grid()

    # Calculate total combinations
    total_combos = 1
    for v in param_grid.values():
        total_combos *= len(v)

    print(f"Parameter grid combinations: {total_combos}\n")

    # Run grid search
    try:
        results_df, top_results_df = grid_search(
            data=data,
            param_grid=param_grid,
            n_jobs=args.workers,
            min_annual_return=args.min_return,
            verbose=True,
        )

    except KeyboardInterrupt:
        print("\n\nGrid search interrupted by user")
        return 1

    except Exception as e:
        print(f"\nERROR during grid search: {str(e)}")
        import traceback

        traceback.print_exc()
        return 1

    # Save results
    if not results_df.empty:
        output_dir = os.path.join("results", args.symbol.lower())
        all_path, top_path = save_results(results_df, top_results_df, output_dir)

        # Print top results
        print_top_results(top_results_df, n=args.top_n)

        # Run final backtest with best parameters
        if not top_results_df.empty:
            print(f"\n{'=' * 80}")
            print(f"RUNNING FINAL BACKTEST WITH BEST PARAMETERS")
            print(f"{'=' * 80}\n")

            best_params = top_results_df.iloc[0].to_dict()
            # Remove metrics from params
            best_params = {
                k: v
                for k, v in best_params.items()
                if k
                not in [
                    "total_return",
                    "annualized_return",
                    "sharpe_ratio",
                    "max_drawdown",
                    "win_rate",
                    "profit_factor",
                    "total_trades",
                ]
            }

            strategy = GPRAStrategy(best_params)
            final_results, portfolio = strategy.run_backtest(data, verbose=True)

            # Save best params to JSON
            best_params_path = os.path.join(output_dir, "best_params.json")
            with open(best_params_path, "w") as f:
                json.dump(best_params, f, indent=2)
            print(f"Best parameters saved to: {best_params_path}")

            # Save trades
            trades_path = os.path.join(output_dir, "trades.csv")
            trades = portfolio.trades.records_readable
            trades.to_csv(trades_path, index=False)
            print(f"Trade history saved to: {trades_path}")

        print(f"\n{'=' * 80}")
        print(f"GRID SEARCH COMPLETE")
        print(f"{'=' * 80}\n")

        return 0

    else:
        print("\nERROR: No valid results from grid search")
        return 1


if __name__ == "__main__":
    exit(main())
