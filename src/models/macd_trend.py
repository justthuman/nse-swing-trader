from typing import Optional

import pandas as pd

from src.models.base import BaseModel, Signal


class MACDTrendModel(BaseModel):
    """Trend-following model based on MACD crossover signals.

    Buys on bullish MACD crossover when price is above EMA_50 and the market
    is trending (ADX > 20). Exits on bearish MACD crossover or time limit.
    """

    def __init__(self):
        super().__init__(name="macd_trend")

    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate BUY signal on bullish MACD crossover in an uptrend.

        Conditions (requires last 2 rows for crossover detection):
            - MACD crossed above MACD_signal (prev MACD < prev signal,
              curr MACD >= curr signal)
            - close > EMA_50 (uptrend confirmation)
            - ADX_14 > 20 (trending market)
        """
        if df.empty or len(df) < 2:
            return []

        required = ["MACD", "MACD_signal", "close", "EMA_50", "ADX_14", "ATR_14",
                     "MACD_histogram"]
        if not all(col in df.columns for col in required):
            return []

        prev_row = df.iloc[-2]
        curr_row = df.iloc[-1]

        # Check for NaN values
        check_cols = ["MACD", "MACD_signal", "close", "EMA_50", "ADX_14", "ATR_14",
                      "MACD_histogram"]
        if any(pd.isna(curr_row[col]) for col in check_cols):
            return []
        if any(pd.isna(prev_row[col]) for col in ["MACD", "MACD_signal"]):
            return []

        prev_macd = prev_row["MACD"]
        prev_signal = prev_row["MACD_signal"]
        curr_macd = curr_row["MACD"]
        curr_signal = curr_row["MACD_signal"]
        close = curr_row["close"]
        ema_50 = curr_row["EMA_50"]
        adx = curr_row["ADX_14"]
        atr = curr_row["ATR_14"]
        histogram = curr_row["MACD_histogram"]

        # Crossover detection: MACD crosses above signal line
        crossover = (prev_macd < prev_signal) and (curr_macd >= curr_signal)

        if crossover and close > ema_50 and adx > 20:
            # Confidence based on MACD histogram strength relative to ATR
            # Stronger histogram relative to ATR = higher confidence
            histogram_strength = abs(histogram) / atr if atr > 0 else 0
            confidence = min(1.0, max(0.3, 0.5 + histogram_strength))

            stop_loss = close - 2 * atr
            target = close + 3 * atr

            return [
                Signal(
                    instrument_token=instrument_token,
                    tradingsymbol=tradingsymbol,
                    direction="BUY",
                    confidence=round(confidence, 4),
                    model_name=self.name,
                    stop_loss=round(stop_loss, 2),
                    target=round(target, 2),
                    entry_price=round(close, 2),
                    metadata={
                        "macd": round(curr_macd, 4),
                        "macd_signal": round(curr_signal, 4),
                        "histogram": round(histogram, 4),
                        "adx": round(adx, 2),
                        "ema_50": round(ema_50, 2),
                        "atr": round(atr, 2),
                    },
                )
            ]

        return []

    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Generate SELL signal on bearish MACD crossover or time limit.

        Exit conditions:
            - MACD crosses below MACD_signal (bearish crossover)
            - days_held >= 10 (time-based exit)
        """
        if df.empty or len(df) < 2:
            return None

        required = ["MACD", "MACD_signal", "close"]
        if not all(col in df.columns for col in required):
            return None

        prev_row = df.iloc[-2]
        curr_row = df.iloc[-1]

        if any(pd.isna(curr_row[col]) for col in required):
            return None
        if any(pd.isna(prev_row[col]) for col in ["MACD", "MACD_signal"]):
            return None

        days_held = position.get("days_held", 0)
        instrument_token = position["instrument_token"]
        tradingsymbol = position["tradingsymbol"]

        prev_macd = prev_row["MACD"]
        prev_signal = prev_row["MACD_signal"]
        curr_macd = curr_row["MACD"]
        curr_signal = curr_row["MACD_signal"]

        reason = None
        confidence = 0.0

        # Bearish crossover: MACD crosses below signal line
        bearish_crossover = (prev_macd >= prev_signal) and (curr_macd < curr_signal)

        if bearish_crossover:
            # Stronger negative histogram = more confident exit
            histogram = curr_macd - curr_signal
            atr = curr_row.get("ATR_14", 1)
            histogram_strength = abs(histogram) / atr if atr > 0 else 0
            confidence = min(1.0, max(0.5, 0.6 + histogram_strength))
            reason = "macd_bearish_crossover"
        elif days_held >= 10:
            confidence = 0.5
            reason = "time_exit"

        if reason:
            return Signal(
                instrument_token=instrument_token,
                tradingsymbol=tradingsymbol,
                direction="SELL",
                confidence=round(confidence, 4),
                model_name=self.name,
                entry_price=position.get("entry_price"),
                metadata={
                    "reason": reason,
                    "macd": round(curr_macd, 4),
                    "macd_signal": round(curr_signal, 4),
                    "days_held": days_held,
                },
            )

        return None
