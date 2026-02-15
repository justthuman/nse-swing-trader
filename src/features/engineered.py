"""
Engineered / derived features for NSE Swing Trader.

These features are computed on top of the raw OHLCV data and
the technical indicators produced by ``src.features.technical``.
The input DataFrame is expected to already contain the technical
indicator columns (RSI_14, MACD_histogram, EMA_50, OBV, ATR_14, etc.).
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


def compute_returns(
    df: pd.DataFrame, periods: list[int] | None = None
) -> pd.DataFrame:
    """Compute percentage returns over multiple look-back periods.

    Adds columns: return_1d, return_3d, return_5d, return_10d.

    Args:
        df: DataFrame with a ``close`` column.
        periods: Look-back periods in trading days.  Defaults to [1, 3, 5, 10].

    Returns:
        DataFrame containing only the new return columns.
    """
    if periods is None:
        periods = [1, 3, 5, 10]

    result = pd.DataFrame(index=df.index)
    for p in periods:
        result[f"return_{p}d"] = df["close"].pct_change(periods=p)
    return result


def compute_volume_ratio(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Volume divided by its rolling 20-day simple moving average.

    A value > 1 means today's volume exceeds the recent average.
    """
    avg_volume = df["volume"].rolling(window=window, min_periods=1).mean()
    return df["volume"] / avg_volume


def compute_volume_spike(
    df: pd.DataFrame, threshold: float = 1.5, window: int = 20
) -> pd.Series:
    """Boolean flag: True when volume exceeds *threshold* times
    the rolling average volume.

    Args:
        df: DataFrame with a ``volume`` column.
        threshold: Multiplier above the rolling average.
        window: Rolling window size in days.

    Returns:
        Boolean Series (True / False).
    """
    avg_volume = df["volume"].rolling(window=window, min_periods=1).mean()
    return (df["volume"] > threshold * avg_volume).astype(int)


def compute_atr_pct(df: pd.DataFrame) -> pd.Series:
    """ATR as a percentage of the closing price.

    Requires the ``ATR_14`` column (from technical indicators).
    """
    return df["ATR_14"] / df["close"] * 100


def compute_dist_ema50(df: pd.DataFrame) -> pd.Series:
    """Distance from the 50-period EMA, expressed as a percentage.

    Positive values indicate the close is above EMA_50; negative below.
    Requires the ``EMA_50`` column (from technical indicators).
    """
    return (df["close"] - df["EMA_50"]) / df["EMA_50"] * 100


def compute_day_of_week(df: pd.DataFrame) -> pd.Series:
    """Day of week as an integer (0 = Monday ... 4 = Friday).

    Requires a ``date`` column that can be parsed by ``pd.to_datetime``.
    """
    return pd.to_datetime(df["date"]).dt.dayofweek


def compute_obv_change(df: pd.DataFrame, period: int = 10) -> pd.Series:
    """Percentage change of On-Balance Volume over *period* days.

    Requires the ``OBV`` column (from technical indicators).
    """
    return df["OBV"].pct_change(periods=period)


def compute_rsi_roc(df: pd.DataFrame) -> pd.Series:
    """Rate of change of RSI: today's RSI minus yesterday's RSI.

    Requires the ``RSI_14`` column (from technical indicators).
    """
    return df["RSI_14"].diff()


def compute_macdh_roc(df: pd.DataFrame) -> pd.Series:
    """Rate of change of the MACD histogram: today minus yesterday.

    Requires the ``MACD_histogram`` column (from technical indicators).
    """
    return df["MACD_histogram"].diff()


def compute_all_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all engineered features and merge them into *df*.

    The input DataFrame should already contain the technical indicator
    columns produced by ``compute_all_technical`` (RSI_14, MACD_histogram,
    EMA_50, OBV, ATR_14, etc.) as well as the raw OHLCV + date columns.

    Returns:
        A copy of *df* with the following additional columns:
        return_1d, return_3d, return_5d, return_10d, volume_ratio,
        volume_spike, atr_pct, dist_ema50, day_of_week, obv_change_10,
        rsi_roc, macdh_roc.
    """
    result = df.copy()

    # Multi-period returns
    returns = compute_returns(df)
    result = pd.concat([result, returns], axis=1)

    # Volume features
    result["volume_ratio"] = compute_volume_ratio(df)
    result["volume_spike"] = compute_volume_spike(df)

    # Volatility & trend features
    result["atr_pct"] = compute_atr_pct(df)
    result["dist_ema50"] = compute_dist_ema50(df)

    # Calendar feature
    result["day_of_week"] = compute_day_of_week(df)

    # Momentum derivatives
    result["obv_change_10"] = compute_obv_change(df, period=10)
    result["rsi_roc"] = compute_rsi_roc(df)
    result["macdh_roc"] = compute_macdh_roc(df)

    logger.debug(
        "Computed all engineered features, shape: %s", result.shape
    )
    return result
