import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


def gpr_smooth(prices, window=30, length_scale=1.5, sigma=1.0):
    """
    Gaussian Process Regression smoothing with RBF kernel.

    Parameters:
    -----------
    prices : pd.Series or np.array
        Price series to smooth
    window : int
        Lookback window for GPR
    length_scale : float
        RBF kernel length scale
    sigma : float
        Standard deviation for confidence bands

    Returns:
    --------
    smoothed_values : np.array
        GPR smoothed values
    upper_band : np.array
        Upper confidence band
    lower_band : np.array
        Lower confidence band
    mae : np.array
        Mean absolute error
    """
    n = len(prices)
    smoothed = np.full(n, np.nan)
    upper_band = np.full(n, np.nan)
    lower_band = np.full(n, np.nan)
    mae = np.full(n, np.nan)

    prices_arr = np.asarray(prices)
    X_full = np.arange(n).reshape(-1, 1)

    kernel = RBF(length_scale=length_scale, length_scale_bounds="fixed")

    for i in range(window, n):
        start_idx = max(0, i - window)
        end_idx = i + 1

        X_train = np.arange(start_idx, end_idx).reshape(-1, 1)
        y_train = prices_arr[start_idx:end_idx]

        if np.any(np.isnan(y_train)):
            continue

        gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=sigma**2 + 1e-6,
            normalize_y=True,
            n_restarts_optimizer=0,
        )

        gpr.fit(X_train, y_train)

        X_pred = np.array([[i]])
        y_pred, _ = gpr.predict(X_pred, return_std=True)

        y_fitted = gpr.predict(X_train)
        mae[i] = np.mean(np.abs(y_train - y_fitted))

        smoothed[i] = y_pred[0]
        upper_band[i] = y_pred[0] + sigma * mae[i]
        lower_band[i] = y_pred[0] - sigma * mae[i]

    return smoothed, upper_band, lower_band, mae


def calculate_atr(high, low, close, period=14):
    """
    Calculate Average True Range (ATR).

    Parameters:
    -----------
    high : pd.Series
        High prices
    low : pd.Series
        Low prices
    close : pd.Series
        Close prices
    period : int
        ATR period

    Returns:
    --------
    atr : pd.Series
        ATR values
    """
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()

    return atr


def calculate_adx(high, low, close, period=14):
    """
    Calculate Average Directional Index (ADX).

    Parameters:
    -----------
    high : pd.Series
        High prices
    low : pd.Series
        Low prices
    close : pd.Series
        Close prices
    period : int
        ADX period

    Returns:
    --------
    adx : pd.Series
        ADX values
    di_plus : pd.Series
        DI+ values
    di_minus : pd.Series
        DI- values
    """
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0

    plus_dm[plus_dm <= minus_dm] = 0
    minus_dm[minus_dm <= plus_dm] = 0

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(span=period, adjust=False).mean()

    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr

    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.ewm(span=period, adjust=False).mean()

    return adx, plus_di, minus_di


def calculate_macd(close, fast=12, slow=26, signal=9):
    """
    Calculate MACD indicator.

    Parameters:
    -----------
    close : pd.Series
        Close prices
    fast : int
        Fast EMA period
    slow : int
        Slow EMA period
    signal : int
        Signal line period

    Returns:
    --------
    macd : pd.Series
        MACD line
    signal_line : pd.Series
        Signal line
    histogram : pd.Series
        MACD histogram
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line

    return macd, signal_line, histogram


def calculate_rsi(close, period=14):
    """
    Calculate Relative Strength Index (RSI).

    Parameters:
    -----------
    close : pd.Series
        Close prices
    period : int
        RSI period

    Returns:
    --------
    rsi : pd.Series
        RSI values
    """
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def calculate_bollinger_bands(close, period=20, std_dev=2):
    """
    Calculate Bollinger Bands.

    Parameters:
    -----------
    close : pd.Series
        Close prices
    period : int
        SMA period
    std_dev : int
        Number of standard deviations

    Returns:
    --------
    upper : pd.Series
        Upper band
    middle : pd.Series
        Middle band (SMA)
    lower : pd.Series
        Lower band
    """
    middle = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()

    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)

    return upper, middle, lower
