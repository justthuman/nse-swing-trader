from typing import Optional

import pandas as pd

from src.models.base import BaseModel, Signal


class BollingerBreakoutModel(BaseModel):
    """Breakout model based on Bollinger Band upper-band breakouts.

    Buys when price breaks above the upper Bollinger Band with strong volume
    in a trending market. Exits when price retreats to the middle band or
    time limit is reached.
    """

    def __init__(self):
        super().__init__(name="bollinger_breakout")

    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate BUY signal on upper Bollinger Band breakout with volume.

        Conditions:
            - close > BB_upper (price breaking above upper band)
            - volume_ratio > 1.5 (above-average volume confirmation)
            - ADX_14 > 20 (trending market)
        """
        if df.empty or len(df) < 1:
            return []

        required = ["close", "BB_upper", "BB_middle", "volume_ratio", "ADX_14",
                     "ATR_14"]
        if not all(col in df.columns for col in required):
            return []

        row = df.iloc[-1]

        if any(pd.isna(row[col]) for col in required):
            return []

        close = row["close"]
        bb_upper = row["BB_upper"]
        bb_middle = row["BB_middle"]
        volume_ratio = row["volume_ratio"]
        adx = row["ADX_14"]
        atr = row["ATR_14"]

        if close > bb_upper and volume_ratio > 1.5 and adx > 20:
            # Confidence based on how far above BB_upper + volume strength
            # Price breakout strength: how far above upper band relative to
            # band width
            bb_width = bb_upper - bb_middle
            if bb_width > 0:
                breakout_strength = (close - bb_upper) / bb_width
            else:
                breakout_strength = 0

            # Volume component: extra volume above the 1.5 threshold
            volume_strength = min(1.0, (volume_ratio - 1.5) / 2.0)

            # Combined confidence
            confidence = 0.5 + 0.25 * min(1.0, breakout_strength) + 0.25 * volume_strength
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
                        "bb_upper": round(bb_upper, 2),
                        "bb_middle": round(bb_middle, 2),
                        "volume_ratio": round(volume_ratio, 2),
                        "adx": round(adx, 2),
                        "atr": round(atr, 2),
                        "breakout_pct": round(
                            (close - bb_upper) / bb_upper * 100, 2
                        ),
                    },
                )
            ]

        return []

    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Generate SELL signal when price retreats to middle band or time limit.

        Exit conditions:
            - close < BB_middle (price retreated to middle band)
            - days_held >= 10 (time-based exit)
        """
        if df.empty or len(df) < 1:
            return None

        required = ["close", "BB_middle"]
        if not all(col in df.columns for col in required):
            return None

        row = df.iloc[-1]

        if any(pd.isna(row[col]) for col in required):
            return None

        close = row["close"]
        bb_middle = row["BB_middle"]
        days_held = position.get("days_held", 0)
        instrument_token = position["instrument_token"]
        tradingsymbol = position["tradingsymbol"]

        reason = None
        confidence = 0.0

        if close < bb_middle:
            # Further below middle band = more confident exit
            bb_upper = row.get("BB_upper", bb_middle)
            bb_width = bb_upper - bb_middle if bb_upper > bb_middle else 1
            retreat_depth = (bb_middle - close) / bb_width
            confidence = min(1.0, max(0.5, 0.6 + retreat_depth * 0.3))
            reason = "below_bb_middle"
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
                    "close": round(close, 2),
                    "bb_middle": round(bb_middle, 2),
                    "days_held": days_held,
                },
            )

        return None
