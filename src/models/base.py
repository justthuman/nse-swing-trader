from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class Signal:
    instrument_token: int
    tradingsymbol: str
    direction: str  # "BUY" or "SELL"
    confidence: float  # 0.0 to 1.0
    model_name: str
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    entry_price: Optional[float] = None
    metadata: Optional[dict] = None


class BaseModel(ABC):
    """Abstract base class for all signal-generating models."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate trading signals for a single stock.
        df should have OHLCV + all feature columns, sorted by date ascending.
        Returns list of Signal objects (usually 0 or 1 signals)."""
        pass

    @abstractmethod
    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Check if an existing position should be exited based on model logic.
        position dict has: instrument_token, tradingsymbol, entry_price,
        entry_date, stop_loss, days_held.
        Returns SELL signal if exit condition met, else None."""
        pass
