import os
import sys
import warnings
from itertools import product
from multiprocessing import Pool, cpu_count, Manager
import pandas as pd
import numpy as np
from strategy import GPRAStrategy

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def evaluate_params(args):
    """
    Worker function for parallel grid search.

    Parameters:
    -----------
    args : tuple
        (param_dict, data, index, total, counter, lock)

    Returns:
    --------
    results : dict or None
        Backtest results for this parameter set
    """
    param_dict, data, index, total, counter, lock = args

    try:
        # Run backtest
        strategy = GPRAStrategy(param_dict)
        results, _ = strategy.run_backtest(data, verbose=False)

        # Update progress
        if counter is not None and lock is not None:
            with lock:
                counter.value += 1
                current = counter.value
                if current % 10 == 0 or current == total:
                    pct = (current / total) * 100
                    print(
                        f"Progress: {current}/{total} ({pct:.1f}%)",
                        end="\r",
                        flush=True,
                    )

        return results

    except Exception as e:
        print(f"\nError with params {param_dict}: {str(e)}")
        return None


def grid_search(data, param_grid, n_jobs=-1, min_annual_return=0.10, verbose=True):
    """
    Run grid search across parameter combinations.

    Parameters:
    -----------
    data : pd.DataFrame
        OHLCV data
    param_grid : dict
        Dictionary of parameter lists
    n_jobs : int
        Number of parallel jobs (-1 for all CPUs)
    min_annual_return : float
        Minimum annualized return threshold (default 10%)
    verbose : bool
        Print progress

    Returns:
    --------
    results_df : pd.DataFrame
        Sorted results dataframe
    top_results : list
        Top performing parameter sets
    """
    # Generate all parameter combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    all_combinations = list(product(*values))
    total_combinations = len(all_combinations)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"GRID SEARCH CONFIGURATION")
        print(f"{'=' * 60}")
        print(f"Total parameter combinations: {total_combinations}")
        print(f"Parameters: {keys}")
        print(f"Workers: {n_jobs if n_jobs > 0 else cpu_count()}")
        print(f"Min Annual Return Target: {min_annual_return * 100:.1f}%")
        print(f"{'=' * 60}\n")

    # Create parameter dictionaries
    param_dicts = []
    for combo in all_combinations:
        param_dict = dict(zip(keys, combo))
        param_dicts.append(param_dict)

    # Setup progress tracking
    manager = Manager()
    counter = manager.Value("i", 0)
    lock = manager.Lock()

    # Prepare arguments for parallel processing
    args_list = [
        (param_dict, data, i, total_combinations, counter, lock)
        for i, param_dict in enumerate(param_dicts)
    ]

    # Determine number of workers
    if n_jobs == -1:
        n_jobs = max(1, cpu_count() - 1)

    # Run parallel grid search
    results = []

    if verbose:
        print("Running backtests...\n")

    with Pool(processes=n_jobs) as pool:
        results = pool.map(evaluate_params, args_list)

    # Filter out None results (errors)
    results = [r for r in results if r is not None]

    if verbose:
        print(f"\n\nCompleted {len(results)} backtests successfully")

    # Convert to DataFrame
    if results:
        # Expand params into columns
        expanded_results = []
        for r in results:
            row = {}
            row.update(r["params"])
            row["total_return"] = r["total_return"]
            row["annualized_return"] = r["annualized_return"]
            row["sharpe_ratio"] = r["sharpe_ratio"]
            row["max_drawdown"] = r["max_drawdown"]
            row["win_rate"] = r["win_rate"]
            row["profit_factor"] = r["profit_factor"]
            row["total_trades"] = r["total_trades"]
            expanded_results.append(row)

        results_df = pd.DataFrame(expanded_results)

        # Sort by annualized return (descending)
        results_df = results_df.sort_values("annualized_return", ascending=False)

        # Filter by minimum annual return
        top_results_df = results_df[
            results_df["annualized_return"] >= min_annual_return
        ]

        if verbose:
            print(
                f"\nResults meeting {min_annual_return * 100:.1f}% annual return target: {len(top_results_df)}"
            )

        return results_df, top_results_df

    else:
        return pd.DataFrame(), pd.DataFrame()


def save_results(results_df, top_results_df, output_dir="results"):
    """
    Save grid search results to CSV files.

    Parameters:
    -----------
    results_df : pd.DataFrame
        All results
    top_results_df : pd.DataFrame
        Top results meeting threshold
    output_dir : str
        Output directory
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    all_results_path = os.path.join(output_dir, f"all_results_{timestamp}.csv")
    top_results_path = os.path.join(output_dir, f"top_results_{timestamp}.csv")

    results_df.to_csv(all_results_path, index=False)
    top_results_df.to_csv(top_results_path, index=False)

    print(f"\nResults saved:")
    print(f"  All results: {all_results_path}")
    print(f"  Top results: {top_results_path}")

    return all_results_path, top_results_path


def print_top_results(top_results_df, n=10):
    """
    Print top N results.

    Parameters:
    -----------
    top_results_df : pd.DataFrame
        Top results dataframe
    n : int
        Number of results to print
    """
    print(f"\n{'=' * 80}")
    print(f"TOP {min(n, len(top_results_df))} PARAMETER SETS")
    print(f"{'=' * 80}")

    if len(top_results_df) == 0:
        print("No results meet the minimum return threshold.")
        return

    for i, (_, row) in enumerate(top_results_df.head(n).iterrows(), 1):
        print(f"\n{i}. Annual Return: {row['annualized_return'] * 100:.2f}%")
        print(f"   Total Return:   {row['total_return'] * 100:.2f}%")
        print(f"   Sharpe Ratio:   {row['sharpe_ratio']:.3f}")
        print(f"   Max Drawdown:   {row['max_drawdown'] * 100:.2f}%")
        print(f"   Win Rate:       {row['win_rate'] * 100:.2f}%")
        print(f"   Total Trades:   {int(row['total_trades'])}")
        print(f"   Parameters:")
        print(f"     GPR Window:   {int(row['gpr_window'])}")
        print(f"     Length Scale: {row['length_scale']:.2f}")
        print(f"     Sigma:        {row['sigma']:.2f}")
        print(f"     ADX Threshold:{int(row['adx_threshold'])}")
        print(f"     TP1 ATR Mult: {row['tp1_atr_mult']:.2f}")
        print(f"     TP2 ATR Mult: {row['tp2_atr_mult']:.2f}")
        print(f"     SL ATR Mult:  {row['sl_atr_mult']:.2f}")

    print(f"{'=' * 80}\n")
