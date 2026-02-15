"""
Technical indicator computation for NSE Swing Trader.

Uses pandas-ta to compute standard technical indicators
from OHLCV data. All functions expect a DataFrame with
lowercase columns: open, high, low, close, volume.
"""

import pandas as pd
import pandas_ta as ta
import logging

logger = logging.getLogger(__name__)


def compute_rsi(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Compute RSI indicator."""
    return ta.rsi(df["close"], length=length)


def compute_macd(
    df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Compute MACD, signal line, and histogram.

    Returns DataFrame with columns: MACD, MACD_signal, MACD_histogram.
    """
    macd = ta.macd(df["close"], fast=fast, slow=slow, signal=signal)
    # pandas-ta returns columns like MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
    # Rename them to standard names
    result = pd.DataFrame()
    result["MACD"] = macd.iloc[:, 0]
    result["MACD_signal"] = macd.iloc[:, 2]
    result["MACD_histogram"] = macd.iloc[:, 1]
    return result


def compute_bollinger(
    df: pd.DataFrame, length: int = 20, std: float = 2.0
) -> pd.DataFrame:
    """Compute Bollinger Bands.

    Returns DataFrame with: BB_upper, BB_middle, BB_lower, BB_pctb.
    """
    bb = ta.bbands(df["close"], length=length, std=std)
    result = pd.DataFrame()
    result["BB_upper"] = bb.iloc[:, 2]   # BBU
    result["BB_middle"] = bb.iloc[:, 1]  # BBM
    result["BB_lower"] = bb.iloc[:, 0]   # BBL
    result["BB_pctb"] = bb.iloc[:, 4]    # BBB_%B
    return result


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Compute Average True Range."""
    return ta.atr(df["high"], df["low"], df["close"], length=length)


def compute_adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Compute ADX."""
    adx = ta.adx(df["high"], df["low"], df["close"], length=length)
    return adx.iloc[:, 0]  # ADX column


def compute_ema(df: pd.DataFrame, length: int = 9) -> pd.Series:
    """Compute EMA."""
    return ta.ema(df["close"], length=length)


def compute_obv(df: pd.DataFrame) -> pd.Series:
    """Compute On-Balance Volume."""
    return ta.obv(df["close"], df["volume"])


def compute_all_technical(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators and return merged DataFrame.

    Input df must have columns: open, high, low, close, volume, date.
    Returns df with all original columns plus indicator columns.
    """
    result = df.copy()

    result["RSI_14"] = compute_rsi(df)

    macd = compute_macd(df)
    result = pd.concat([result, macd], axis=1)

    bb = compute_bollinger(df)
    result = pd.concat([result, bb], axis=1)

    result["ATR_14"] = compute_atr(df)
    result["ADX_14"] = compute_adx(df)
    result["EMA_9"] = compute_ema(df, 9)
    result["EMA_21"] = compute_ema(df, 21)
    result["EMA_50"] = compute_ema(df, 50)
    result["OBV"] = compute_obv(df)

    logger.debug(
        "Computed all technical indicators, shape: %s", result.shape
    )
    return result
