"""
Plotting utilities for GPR-A strategy results.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 8)
plt.rcParams["font.size"] = 10


def plot_equity_curve(portfolio, title="GPR-A Strategy Equity Curve", save_path=None):
    """
    Plot equity curve from portfolio.

    Parameters:
    -----------
    portfolio : vbt.Portfolio
        VectorBT portfolio object
    title : str
        Plot title
    save_path : str
        Path to save figure
    """
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [3, 1, 1]}
    )

    # Equity curve
    equity = portfolio.value()
    axes[0].plot(equity.index, equity, label="Portfolio Value", linewidth=1.5)
    axes[0].set_title(title, fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Drawdown
    drawdown = portfolio.drawdown()
    axes[1].fill_between(drawdown.index, drawdown * 100, 0, color="red", alpha=0.3)
    axes[1].plot(drawdown.index, drawdown * 100, color="red", linewidth=0.5)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(True, alpha=0.3)

    # Returns
    returns = portfolio.returns()
    axes[2].bar(returns.index, returns * 100, width=1, alpha=0.6)
    axes[2].axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    axes[2].set_ylabel("Returns (%)")
    axes[2].set_xlabel("Date")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Equity curve saved to: {save_path}")

    plt.show()
    plt.close()


def plot_parameter_heatmap(
    results_df, param1, param2, metric="annualized_return", save_path=None
):
    """
    Plot heatmap of two parameters vs performance metric.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Grid search results
    param1 : str
        First parameter name
    param2 : str
        Second parameter name
    metric : str
        Metric to visualize
    save_path : str
        Path to save figure
    """
    # Pivot data
    pivot = results_df.pivot_table(
        values=metric, index=param1, columns=param2, aggfunc="mean"
    )

    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 8))

    if metric in ["max_drawdown"]:
        # For drawdown, lower is better (use reversed colormap)
        cmap = "RdYlGn_r"
    else:
        cmap = "RdYlGn"

    sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap, center=0, ax=ax)
    ax.set_title(
        f"{metric.replace('_', ' ').title()} by {param1} and {param2}",
        fontsize=12,
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Heatmap saved to: {save_path}")

    plt.show()
    plt.close()


def plot_metrics_distribution(results_df, save_path=None):
    """
    Plot distribution of key metrics.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Grid search results
    save_path : str
        Path to save figure
    """
    metrics = ["annualized_return", "sharpe_ratio", "max_drawdown", "win_rate"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        data = results_df[metric]

        # Histogram with KDE
        ax.hist(data, bins=30, alpha=0.7, edgecolor="black")
        ax.axvline(
            data.mean(),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {data.mean():.3f}",
        )
        ax.axvline(
            data.median(),
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Median: {data.median():.3f}",
        )

        ax.set_title(
            f"{metric.replace('_', ' ').title()} Distribution", fontweight="bold"
        )
        ax.set_xlabel(metric.replace("_", " ").title())
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Distribution plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_correlation_matrix(results_df, save_path=None):
    """
    Plot correlation matrix of parameters and metrics.

    Parameters:
    -----------
    results_df : pd.DataFrame
        Grid search results
    save_path : str
        Path to save figure
    """
    # Select numeric columns
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns

    # Calculate correlation
    corr = results_df[numeric_cols].corr()

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Parameter-Metric Correlation Matrix", fontsize=12, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Correlation matrix saved to: {save_path}")

    plt.show()
    plt.close()


def plot_top_results_summary(top_results_df, n=10, save_path=None):
    """
    Plot summary of top N results.

    Parameters:
    -----------
    top_results_df : pd.DataFrame
        Top results dataframe
    n : int
        Number of results to show
    save_path : str
        Path to save figure
    """
    top_n = top_results_df.head(n).copy()
    top_n["rank"] = range(1, len(top_n) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Annual Return
    axes[0, 0].barh(
        top_n["rank"], top_n["annualized_return"] * 100, color="green", alpha=0.7
    )
    axes[0, 0].set_xlabel("Annualized Return (%)")
    axes[0, 0].set_ylabel("Rank")
    axes[0, 0].set_title("Annualized Return - Top Results")
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(True, alpha=0.3)

    # Sharpe Ratio
    axes[0, 1].barh(top_n["rank"], top_n["sharpe_ratio"], color="blue", alpha=0.7)
    axes[0, 1].set_xlabel("Sharpe Ratio")
    axes[0, 1].set_title("Sharpe Ratio - Top Results")
    axes[0, 1].invert_yaxis()
    axes[0, 1].grid(True, alpha=0.3)

    # Max Drawdown
    axes[1, 0].barh(top_n["rank"], top_n["max_drawdown"] * 100, color="red", alpha=0.7)
    axes[1, 0].set_xlabel("Max Drawdown (%)")
    axes[1, 0].set_ylabel("Rank")
    axes[1, 0].set_title("Max Drawdown - Top Results")
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(True, alpha=0.3)

    # Win Rate
    axes[1, 1].barh(top_n["rank"], top_n["win_rate"] * 100, color="purple", alpha=0.7)
    axes[1, 1].set_xlabel("Win Rate (%)")
    axes[1, 1].set_title("Win Rate - Top Results")
    axes[1, 1].invert_yaxis()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f"Top {n} Parameter Sets Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Top results summary saved to: {save_path}")

    plt.show()
    plt.close()


def create_all_plots(
    results_df, top_results_df, portfolio=None, output_dir="results/plots"
):
    """
    Create all standard plots.

    Parameters:
    -----------
    results_df : pd.DataFrame
        All results
    top_results_df : pd.DataFrame
        Top results
    portfolio : vbt.Portfolio, optional
        Portfolio for equity curve
    output_dir : str
        Output directory for plots
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\nGenerating plots...")

    # Metrics distribution
    plot_metrics_distribution(
        results_df, save_path=os.path.join(output_dir, "metrics_distribution.png")
    )

    # Correlation matrix
    plot_correlation_matrix(
        results_df, save_path=os.path.join(output_dir, "correlation_matrix.png")
    )

    # Top results summary
    if not top_results_df.empty:
        plot_top_results_summary(
            top_results_df,
            n=10,
            save_path=os.path.join(output_dir, "top_results_summary.png"),
        )

    # Parameter heatmaps
    try:
        plot_parameter_heatmap(
            results_df,
            "gpr_window",
            "length_scale",
            metric="annualized_return",
            save_path=os.path.join(output_dir, "heatmap_gpr_return.png"),
        )
    except Exception as e:
        print(f"Could not create heatmap: {e}")

    # Equity curve
    if portfolio is not None:
        plot_equity_curve(
            portfolio, save_path=os.path.join(output_dir, "equity_curve.png")
        )

    print(f"All plots saved to: {output_dir}")


if __name__ == "__main__":
    # Example usage
    import glob

    # Find most recent results
    result_files = glob.glob("results/*/all_results_*.csv")

    if result_files:
        # Load most recent results
        latest_file = max(result_files, key=os.path.getctime)
        results_dir = os.path.dirname(latest_file)

        results_df = pd.read_csv(latest_file)

        # Load top results
        top_files = glob.glob(os.path.join(results_dir, "top_results_*.csv"))
        if top_files:
            top_results_df = pd.read_csv(max(top_files, key=os.path.getctime))
        else:
            top_results_df = results_df[results_df["annualized_return"] > 0.10]

        # Create plots
        create_all_plots(
            results_df, top_results_df, output_dir=os.path.join(results_dir, "plots")
        )
    else:
        print("No results files found. Run main.py first.")
