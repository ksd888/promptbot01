"""
Technical indicator utilities used across backtesting, paper, and live modes.

All functions operate on pandas Series/DataFrames and include minimal validation
to ensure consistent computation semantics across the trading system.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns for a price series.

    Args:
        prices: Series of prices indexed by timestamp.

    Returns:
        pd.Series: Log returns aligned with the original index.
    """
    if prices.empty:
        return pd.Series(dtype=float)
    log_prices = np.log(prices.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    returns = log_prices.diff().fillna(0.0)
    return returns


def compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI).

    Args:
        prices: Series of closing prices.
        window: Lookback window for RSI computation.

    Returns:
        pd.Series: RSI values scaled between 0 and 100.
    """
    if len(prices) < window + 1:
        return pd.Series(np.full(len(prices), np.nan), index=prices.index)

    delta = prices.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.bfill().ffill()


def compute_ema(prices: pd.Series, span: int) -> pd.Series:
    """
    Compute an exponential moving average (EMA).

    Args:
        prices: Series of prices.
        span: EMA span parameter.

    Returns:
        pd.Series: EMA values aligned with the price index.
    """
    return prices.ewm(span=span, adjust=False).mean()


def compute_ema_ratio(
    prices: pd.Series, fast_span: int = 12, slow_span: int = 26
) -> pd.Series:
    """
    Compute the ratio of fast EMA to slow EMA.

    Args:
        prices: Series of prices.
        fast_span: Span for the fast EMA.
        slow_span: Span for the slow EMA.

    Returns:
        pd.Series: EMA ratio values. Values > 1 indicate bullish momentum.
    """
    if fast_span >= slow_span:
        raise ValueError("fast_span must be smaller than slow_span.")

    fast = compute_ema(prices, span=fast_span)
    slow = compute_ema(prices, span=slow_span)
    ratio = fast / slow.replace(0, np.nan)
    return ratio.replace([np.inf, -np.inf], np.nan).bfill().ffill()


def compute_volatility(returns: pd.Series, window: int = 20) -> pd.Series:
    """
    Compute rolling volatility (standard deviation of log returns).

    Args:
        returns: Series of log returns.
        window: Lookback window size.

    Returns:
        pd.Series: Rolling standard deviation.
    """
    if window <= 1:
        raise ValueError("window must be greater than 1")

    return returns.rolling(window=window, min_periods=2).std().fillna(0.0)


def normalize_price_series(prices: pd.Series) -> pd.Series:
    """
    Normalize price series relative to the first value in the window.

    Args:
        prices: Series of prices.

    Returns:
        pd.Series: Normalized price path starting at 0.0.
    """
    if prices.empty:
        return prices
    base_price = prices.iloc[0]
    if base_price == 0:
        return (prices - base_price).fillna(0.0)
    normalized = (prices / base_price) - 1.0
    return normalized.fillna(0.0)
