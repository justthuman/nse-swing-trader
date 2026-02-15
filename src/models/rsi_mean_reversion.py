from typing import Optional

import pandas as pd

from src.models.base import BaseModel, Signal


class RSIMeanReversionModel(BaseModel):
    """Mean reversion model based on RSI oversold conditions.

    Buys when RSI is oversold and turning up in a non-trending market,
    exits when RSI reaches overbought levels or time limit is reached.
    """

    def __init__(self):
        super().__init__(name="rsi_mean_reversion")

    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate BUY signal when RSI is oversold and turning up in a
        non-trending environment.

        Conditions:
            - RSI_14 < 30 (oversold)
            - rsi_roc > 0 (RSI turning upward)
            - ADX_14 < 25 (non-trending / range-bound market)
        """
        if df.empty or len(df) < 1:
            return []

        row = df.iloc[-1]

        # Check required columns exist
        required = ["RSI_14", "rsi_roc", "ADX_14", "close", "ATR_14"]
        if not all(col in df.columns for col in required):
            return []

        # Check for NaN values in required fields
        if any(pd.isna(row[col]) for col in required):
            return []

        rsi = row["RSI_14"]
        rsi_roc = row["rsi_roc"]
        adx = row["ADX_14"]
        close = row["close"]
        atr = row["ATR_14"]

        # Entry conditions
        if rsi < 30 and rsi_roc > 0 and adx < 25:
            # Confidence: deeper oversold = higher confidence, clamped to [0.3, 1.0]
            confidence = (30 - rsi) / 30
            confidence = max(0.3, min(1.0, confidence))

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
                        "rsi": round(rsi, 2),
                        "rsi_roc": round(rsi_roc, 4),
                        "adx": round(adx, 2),
                        "atr": round(atr, 2),
                    },
                )
            ]

        return []

    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Generate SELL signal when RSI is overbought or holding period exceeded.

        Exit conditions:
            - RSI_14 > 70 (overbought)
            - days_held >= 10 (time-based exit)
        """
        if df.empty or len(df) < 1:
            return None

        row = df.iloc[-1]

        required = ["RSI_14", "close"]
        if not all(col in df.columns for col in required):
            return None

        if any(pd.isna(row[col]) for col in required):
            return None

        rsi = row["RSI_14"]
        days_held = position.get("days_held", 0)
        instrument_token = position["instrument_token"]
        tradingsymbol = position["tradingsymbol"]

        reason = None
        confidence = 0.0

        if rsi > 70:
            # Higher RSI = more confident exit signal
            confidence = min(1.0, (rsi - 70) / 30 + 0.5)
            reason = "rsi_overbought"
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
                    "rsi": round(rsi, 2),
                    "days_held": days_held,
                },
            )

        return None
