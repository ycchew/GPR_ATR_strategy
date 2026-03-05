import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def load_data(symbol, start_date, end_date, interval="1h"):
    """
    Load OHLCV data from Yahoo Finance.

    Parameters:
    -----------
    symbol : str
        Ticker symbol (e.g., 'TSLA', 'AAPL')
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str
        End date (YYYY-MM-DD)
    interval : str
        Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')

    Returns:
    --------
    df : pd.DataFrame
        OHLCV data with columns: open, high, low, close, volume
    """
    print(f"\nLoading {symbol} data from {start_date} to {end_date} ({interval})...")

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_date, end=end_date, interval=interval)

        if df.empty:
            raise ValueError(f"No data returned for {symbol}")

        # Standardize column names
        df.columns = [col.lower().replace(" ", "_") for col in df.columns]

        # Remove timezone info from index for compatibility
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # Select only required columns
        required_cols = ["open", "high", "low", "close", "volume"]
        df = df[required_cols]

        # Remove any rows with NaN values
        df = df.dropna()

        print(f"Loaded {len(df)} rows")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")

        return df

    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise


def resample_to_4h(df):
    """
    Resample 1h data to 4h timeframe.

    Parameters:
    -----------
    df : pd.DataFrame
        1h OHLCV data

    Returns:
    --------
    df_4h : pd.DataFrame
        4h OHLCV data
    """
    print(f"\nResampling {len(df)} rows from 1h to 4h...")

    # Resample using aggregation rules
    df_4h = df.resample("4h", closed="right", label="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )

    # Remove rows with NaN values (incomplete periods)
    df_4h = df_4h.dropna()

    print(f"Resampled to {len(df_4h)} rows")

    return df_4h


def resample_data(df, timeframe="4h"):
    """
    Resample data to specified timeframe.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLCV data
    timeframe : str
        Target timeframe (e.g., '1h', '4h', '1d')

    Returns:
    --------
    df_resampled : pd.DataFrame
        Resampled OHLCV data
    """
    print(f"\nResampling to {timeframe}...")

    df_resampled = df.resample(timeframe, closed="right", label="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )

    df_resampled = df_resampled.dropna()

    print(f"Resampled to {len(df_resampled)} rows")

    return df_resampled


def get_default_date_range(days=180):
    """
    Get default date range (last N days).

    Parameters:
    -----------
    days : int
        Number of days to look back

    Returns:
    --------
    start_date : str
        Start date string (YYYY-MM-DD)
    end_date : str
        End date string (YYYY-MM-DD)
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


def validate_data(df, min_rows=100):
    """
    Validate that data meets minimum requirements.

    Parameters:
    -----------
    df : pd.DataFrame
        Data to validate
    min_rows : int
        Minimum number of rows required

    Returns:
    --------
    is_valid : bool
        True if data is valid
    """
    if df is None or df.empty:
        print("ERROR: Data is empty")
        return False

    if len(df) < min_rows:
        print(f"ERROR: Insufficient data ({len(df)} rows, minimum {min_rows} required)")
        return False

    required_cols = ["open", "high", "low", "close", "volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        print(f"ERROR: Missing columns: {missing_cols}")
        return False

    # Check for required data quality
    if df["high"].lt(df["low"]).any():
        print("ERROR: High prices below low prices detected")
        return False

    if df[["open", "high", "low", "close"]].le(0).any().any():
        print("ERROR: Zero or negative prices detected")
        return False

    return True
