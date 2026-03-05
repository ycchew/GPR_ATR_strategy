import vectorbt as vbt
import pandas as pd
import numpy as np
from indicators import gpr_smooth, calculate_atr, calculate_adx, calculate_macd


class GPRAStrategy:
    """
    GPR-A Trading Strategy using Gaussian Process Regression.

    LONG ONLY - No short signals.
    """

    def __init__(self, params=None):
        """
        Initialize strategy with parameters.

        Parameters:
        -----------
        params : dict
            Strategy parameters
        """
        self.default_params = {
            "gpr_window": 30,
            "length_scale": 1.5,
            "sigma": 1.0,
            "adx_period": 14,
            "adx_threshold": 20,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "atr_period": 14,
            "tp1_atr_mult": 2.0,
            "tp2_atr_mult": 4.0,
            "tp3_atr_mult": 6.0,
            "sl_atr_mult": 2.0,
            "trailing_stop_atr_mult": 1.5,
            "position_size": 0.20,
            "commission": 0.001,
            "slippage": 0.0005,
            "init_cash": 10000.0,
        }

        self.params = self.default_params.copy()
        if params:
            self.params.update(params)

    def calculate_indicators(self, data):
        """
        Calculate all indicators for the strategy.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV data

        Returns:
        --------
        indicators : pd.DataFrame
            DataFrame with all indicators
        """
        df = data.copy()

        # GPR Indicator
        gpr_smooth_vals, gpr_upper, gpr_lower, gpr_mae = gpr_smooth(
            df["close"],
            window=int(self.params["gpr_window"]),
            length_scale=float(self.params["length_scale"]),
            sigma=float(self.params["sigma"]),
        )

        df["gpr_smooth"] = gpr_smooth_vals
        df["gpr_upper"] = gpr_upper
        df["gpr_lower"] = gpr_lower
        df["gpr_mae"] = gpr_mae

        # ATR
        df["atr"] = calculate_atr(
            df["high"], df["low"], df["close"], period=int(self.params["atr_period"])
        )

        # ADX
        df["adx"], df["di_plus"], df["di_minus"] = calculate_adx(
            df["high"], df["low"], df["close"], period=int(self.params["adx_period"])
        )

        # MACD
        df["macd"], df["macd_signal"], df["macd_hist"] = calculate_macd(
            df["close"],
            fast=int(self.params["macd_fast"]),
            slow=int(self.params["macd_slow"]),
            signal=int(self.params["macd_signal"]),
        )

        # GPR Trend Detection
        df["gpr_trend"] = np.where(
            df["gpr_smooth"] > df["gpr_smooth"].shift(1),
            1,
            np.where(df["gpr_smooth"] < df["gpr_smooth"].shift(1), -1, 0),
        )
        df["gpr_trending_up"] = df["gpr_trend"] == 1

        return df

    def generate_signals(self, data):
        """
        Generate entry and exit signals.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV data

        Returns:
        --------
        entries : pd.Series
            Boolean series for long entries
        exits : pd.Series
            Boolean series for exits
        tp1_levels : pd.Series
            Take profit 1 levels
        tp2_levels : pd.Series
            Take profit 2 levels
        tp3_levels : pd.Series
            Take profit 3 levels
        stop_loss : pd.Series
            Stop loss levels
        """
        df = self.calculate_indicators(data)

        # Entry conditions (LONG ONLY)
        price_above_upper = df["close"] > df["gpr_upper"]
        gpr_trending_up = df["gpr_trending_up"]
        macd_crossover = (df["macd"] > df["macd_signal"]) & (
            df["macd"].shift(1) <= df["macd_signal"].shift(1)
        )
        adx_strong = df["adx"] > self.params["adx_threshold"]

        # Combined entry signal
        entries = price_above_upper & gpr_trending_up & macd_crossover & adx_strong

        # Exit conditions
        macd_crossunder = (df["macd"] < df["macd_signal"]) & (
            df["macd"].shift(1) >= df["macd_signal"].shift(1)
        )
        adx_weak = df["adx"] < self.params["adx_threshold"]
        price_below_gpr = df["close"] < df["gpr_smooth"]

        # Trailing stop hit - will be handled by vectorbt
        exits = macd_crossunder | (adx_weak & price_below_gpr)

        # Calculate ATR-based levels
        atr = df["atr"]

        tp1_levels = df["close"] + (atr * self.params["tp1_atr_mult"])
        tp2_levels = df["close"] + (atr * self.params["tp2_atr_mult"])
        tp3_levels = df["close"] + (atr * self.params["tp3_atr_mult"])
        stop_loss = df["close"] - (atr * self.params["sl_atr_mult"])

        return entries, exits, tp1_levels, tp2_levels, tp3_levels, stop_loss, df

    def run_backtest(self, data, verbose=False):
        """
        Run vectorbt backtest.

        Parameters:
        -----------
        data : pd.DataFrame
            OHLCV data
        verbose : bool
            Print detailed results

        Returns:
        --------
        results : dict
            Backtest results
        portfolio : vbt.Portfolio
            VectorBT portfolio object
        """
        # Generate signals
        entries, exits, tp1, tp2, tp3, sl, df = self.generate_signals(data)

        # Calculate ATR-based stops
        atr = df["atr"]

        # Stop loss prices
        sl_prices = df["close"] - (atr * self.params["sl_atr_mult"])

        # Trailing stop prices (dynamic)
        ts_prices = df["close"] - (atr * self.params["trailing_stop_atr_mult"])

        # Take profit prices (use TP2 as primary)
        tp_prices = df["close"] + (atr * self.params["tp2_atr_mult"])

        # Run backtest with vectorbt
        portfolio = vbt.Portfolio.from_signals(
            close=df["close"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            entries=entries,
            exits=exits,
            sl_stop=self.params["sl_atr_mult"]
            * atr
            / df["close"],  # Convert ATR to percentage
            tp_stop=self.params["tp2_atr_mult"]
            * atr
            / df["close"],  # Convert ATR to percentage
            size=self.params["position_size"],
            size_type="percent",
            init_cash=self.params["init_cash"],
            fees=self.params["commission"],
            slippage=self.params["slippage"],
            freq="4h",
            direction="longonly",
        )

        # Calculate metrics
        total_return = portfolio.total_return()
        annualized_return = portfolio.annualized_return()
        sharpe_ratio = portfolio.sharpe_ratio()
        max_drawdown = portfolio.max_drawdown()
        win_rate = portfolio.trades.win_rate()
        profit_factor = portfolio.trades.profit_factor()
        total_trades = portfolio.trades.count()

        results = {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": int(total_trades),
            "params": self.params.copy(),
        }

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"GPR-A STRATEGY BACKTEST RESULTS")
            print(f"{'=' * 60}")
            print(f"Total Return:       {total_return * 100:.2f}%")
            print(f"Annualized Return:  {annualized_return * 100:.2f}%")
            print(f"Sharpe Ratio:       {sharpe_ratio:.3f}")
            print(f"Max Drawdown:       {max_drawdown * 100:.2f}%")
            print(f"Win Rate:           {win_rate * 100:.2f}%")
            print(f"Profit Factor:      {profit_factor:.3f}")
            print(f"Total Trades:       {total_trades}")
            print(f"{'=' * 60}\n")

        return results, portfolio

    def get_params_str(self):
        """Return parameter summary string."""
        return (
            f"GPR({self.params['gpr_window']}, {self.params['length_scale']:.1f}, "
            f"{self.params['sigma']:.1f}) | "
            f"ADX({self.params['adx_period']}, {self.params['adx_threshold']}) | "
            f"TP({self.params['tp1_atr_mult']:.1f}, {self.params['tp2_atr_mult']:.1f}, "
            f"{self.params['tp3_atr_mult']:.1f}) | "
            f"SL({self.params['sl_atr_mult']:.1f})"
        )
