"""Triple barrier labeling for trade outcomes.

Upper barrier (profit target): entry + multiplier * ATR -> label +1
Lower barrier (stop-loss): entry - multiplier * ATR -> label -1
Vertical barrier (time exit): N trading days -> label based on return sign
Whichever barrier is hit first determines the label.
"""
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def triple_barrier_label(df: pd.DataFrame,
                          upper_multiplier: float = 2.0,
                          lower_multiplier: float = 1.5,
                          max_holding_days: int = 10) -> pd.Series:
    """Apply triple barrier labeling to OHLCV + ATR data.

    df must have columns: close, high, low, ATR_14
    Returns Series of labels: 1 (profit), -1 (loss), 0 (neutral/time exit)
    """
    labels = pd.Series(index=df.index, dtype=float)
    labels[:] = np.nan

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["ATR_14"].values

    for i in range(len(df) - max_holding_days):
        entry = closes[i]
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            continue

        upper = entry + upper_multiplier * atr
        lower = entry - lower_multiplier * atr

        # Scan forward up to max_holding_days
        label = 0  # default: time exit
        for j in range(1, max_holding_days + 1):
            idx = i + j
            if idx >= len(df):
                break
            # Check if upper barrier hit (using high)
            if highs[idx] >= upper:
                label = 1
                break
            # Check if lower barrier hit (using low)
            if lows[idx] <= lower:
                label = -1
                break

        # If time exit, label based on return sign
        if label == 0:
            end_idx = min(i + max_holding_days, len(df) - 1)
            ret = (closes[end_idx] - entry) / entry
            label = 1 if ret > 0.005 else (-1 if ret < -0.005 else 0)

        labels.iloc[i] = label

    return labels

def create_binary_labels(labels: pd.Series) -> pd.Series:
    """Convert triple barrier labels to binary (1 = profitable, 0 = not).
    Label 1 -> 1, Labels -1 and 0 -> 0."""
    return (labels == 1).astype(int)
