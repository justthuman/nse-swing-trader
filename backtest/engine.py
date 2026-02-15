"""Vectorized backtesting engine for swing trading strategies.

Processes signals day by day, simulating realistic order fills at next day's
open, applying transaction costs, and enforcing portfolio-level risk limits.
"""
import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest output."""
    equity_curve: pd.Series            # indexed by date
    trades: pd.DataFrame               # all completed trades
    open_positions: list                # positions still open at end
    initial_capital: float
    final_capital: float
    total_return_pct: float
    num_trades: int


class BacktestEngine:
    """Day-by-day backtesting engine with position sizing and risk management.

    Order of operations each day:
      1. Check exits first (stop-loss, target, time exit)
      2. Process new BUY signals (portfolio limits, position sizing, fill at
         next day's open)
      3. Update equity curve
    """

    def __init__(
        self,
        initial_capital: float = 10_000,
        transaction_cost_pct: float = 0.0012,
        max_positions: int = 2,
        risk_per_trade: float = 0.02,
        max_position_pct: float = 0.40,
    ):
        self.initial_capital = initial_capital
        self.transaction_cost_pct = transaction_cost_pct
        self.max_positions = max_positions
        self.risk_per_trade = risk_per_trade
        self.max_position_pct = max_position_pct

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def run(
        self,
        signals_df: pd.DataFrame,
        ohlcv_data: dict[int, pd.DataFrame],
    ) -> BacktestResult:
        """Run a full back-test over *signals_df* using *ohlcv_data*.

        Parameters
        ----------
        signals_df : pd.DataFrame
            Columns: date, instrument_token, tradingsymbol, direction
            (BUY / SELL), confidence, stop_loss, target.
        ohlcv_data : dict[int, pd.DataFrame]
            Maps instrument_token -> OHLCV DataFrame (indexed by date) with
            columns: open, high, low, close, volume.

        Returns
        -------
        BacktestResult
        """
        signals_df = signals_df.copy()
        signals_df["date"] = pd.to_datetime(signals_df["date"])

        # Build a sorted list of all trading dates across all instruments.
        all_dates = self._collect_trading_dates(signals_df, ohlcv_data)

        # State
        cash = self.initial_capital
        positions: list[dict] = []          # open positions
        completed_trades: list[dict] = []   # closed trades
        equity_records: list[dict] = []     # date -> equity

        # Pre-group signals by date for O(1) lookup.
        signals_by_date: dict[pd.Timestamp, pd.DataFrame] = {
            dt: grp for dt, grp in signals_df.groupby("date")
        }

        for day_idx, current_date in enumerate(all_dates):
            # ----------------------------------------------------------- #
            # 1. Check exits on existing positions
            # ----------------------------------------------------------- #
            still_open: list[dict] = []
            for pos in positions:
                token = pos["instrument_token"]
                ohlcv = ohlcv_data.get(token)
                if ohlcv is None or current_date not in ohlcv.index:
                    pos["days_held"] += 1
                    still_open.append(pos)
                    continue

                row = ohlcv.loc[current_date]
                pos["days_held"] += 1

                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                # Stop-loss hit (low penetrates stop)
                if row["low"] <= pos["stop_loss"]:
                    exit_price = pos["stop_loss"]
                    exit_reason = "stop_loss"
                # Target hit (high penetrates target)
                elif row["high"] >= pos["target"]:
                    exit_price = pos["target"]
                    exit_reason = "target"
                # Time exit
                elif pos["days_held"] >= 10:
                    exit_price = row["close"]
                    exit_reason = "time_exit"

                if exit_price is not None:
                    proceeds = exit_price * pos["quantity"]
                    cost = proceeds * self.transaction_cost_pct
                    cash += proceeds - cost

                    pnl = (
                        (exit_price - pos["entry_price"]) * pos["quantity"]
                        - pos["entry_cost"]
                        - cost
                    )
                    completed_trades.append(
                        {
                            "instrument_token": token,
                            "tradingsymbol": pos["tradingsymbol"],
                            "entry_date": pos["entry_date"],
                            "entry_price": pos["entry_price"],
                            "exit_date": current_date,
                            "exit_price": exit_price,
                            "exit_reason": exit_reason,
                            "quantity": pos["quantity"],
                            "days_held": pos["days_held"],
                            "pnl": pnl,
                            "return_pct": (exit_price - pos["entry_price"])
                            / pos["entry_price"],
                        }
                    )
                    logger.debug(
                        "EXIT %s on %s reason=%s pnl=%.2f",
                        pos["tradingsymbol"],
                        current_date.date(),
                        exit_reason,
                        pnl,
                    )
                else:
                    still_open.append(pos)

            positions = still_open

            # ----------------------------------------------------------- #
            # 2. Process new BUY signals for today
            # ----------------------------------------------------------- #
            day_signals = signals_by_date.get(current_date)
            if day_signals is not None:
                # Only consider BUY signals, sorted by confidence desc.
                buys = (
                    day_signals[day_signals["direction"] == "BUY"]
                    .sort_values("confidence", ascending=False)
                )

                for _, sig in buys.iterrows():
                    if len(positions) >= self.max_positions:
                        break

                    token = int(sig["instrument_token"])

                    # Skip if we already hold this instrument.
                    held_tokens = {p["instrument_token"] for p in positions}
                    if token in held_tokens:
                        continue

                    # Determine fill price = next trading day's open.
                    fill_price = self._next_day_open(
                        token, current_date, all_dates, day_idx, ohlcv_data
                    )
                    if fill_price is None:
                        continue

                    # Position sizing.
                    quantity = self._size_position(
                        cash, fill_price, sig["stop_loss"]
                    )
                    if quantity <= 0:
                        continue

                    entry_value = fill_price * quantity
                    entry_cost = entry_value * self.transaction_cost_pct
                    cash -= entry_value + entry_cost

                    fill_date = self._next_trading_date(
                        all_dates, day_idx
                    )

                    positions.append(
                        {
                            "instrument_token": token,
                            "tradingsymbol": sig.get("tradingsymbol", str(token)),
                            "entry_date": fill_date,
                            "entry_price": fill_price,
                            "quantity": quantity,
                            "stop_loss": sig["stop_loss"],
                            "target": sig["target"],
                            "days_held": 0,
                            "entry_cost": entry_cost,
                        }
                    )
                    logger.debug(
                        "ENTRY %s on %s @ %.2f qty=%d",
                        sig.get("tradingsymbol", token),
                        fill_date,
                        fill_price,
                        quantity,
                    )

            # ----------------------------------------------------------- #
            # 3. Record equity
            # ----------------------------------------------------------- #
            position_value = self._mark_to_market(
                positions, current_date, ohlcv_data
            )
            equity_records.append(
                {"date": current_date, "equity": cash + position_value}
            )

        # Build result objects.
        equity_df = pd.DataFrame(equity_records).set_index("date")["equity"]
        trades_df = (
            pd.DataFrame(completed_trades) if completed_trades
            else pd.DataFrame(
                columns=[
                    "instrument_token", "tradingsymbol", "entry_date",
                    "entry_price", "exit_date", "exit_price", "exit_reason",
                    "quantity", "days_held", "pnl", "return_pct",
                ]
            )
        )

        final_capital = equity_df.iloc[-1] if len(equity_df) > 0 else self.initial_capital
        total_return_pct = (
            (final_capital - self.initial_capital) / self.initial_capital * 100
        )

        return BacktestResult(
            equity_curve=equity_df,
            trades=trades_df,
            open_positions=positions,
            initial_capital=self.initial_capital,
            final_capital=final_capital,
            total_return_pct=total_return_pct,
            num_trades=len(completed_trades),
        )

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    @staticmethod
    def _collect_trading_dates(
        signals_df: pd.DataFrame,
        ohlcv_data: dict[int, pd.DataFrame],
    ) -> list[pd.Timestamp]:
        """Return a sorted union of all dates in signals and OHLCV data."""
        date_sets: list[pd.DatetimeIndex] = []
        for ohlcv in ohlcv_data.values():
            date_sets.append(ohlcv.index)
        date_sets.append(pd.DatetimeIndex(signals_df["date"]))
        all_dates = sorted(set().union(*date_sets))
        return all_dates

    def _size_position(
        self, cash: float, fill_price: float, stop_loss: float
    ) -> int:
        """Calculate position size respecting risk and max-position limits.

        risk_per_trade * equity = quantity * (fill - stop)
        Also capped by max_position_pct of current cash.
        """
        risk_amount = self.risk_per_trade * cash
        risk_per_share = abs(fill_price - stop_loss)
        if risk_per_share <= 0:
            return 0

        qty_by_risk = int(risk_amount / risk_per_share)
        max_value = self.max_position_pct * cash
        qty_by_value = int(max_value / fill_price) if fill_price > 0 else 0

        quantity = min(qty_by_risk, qty_by_value)
        # Ensure we can actually afford it.
        affordable = int(cash / (fill_price * (1 + self.transaction_cost_pct)))
        quantity = min(quantity, affordable)
        return max(quantity, 0)

    @staticmethod
    def _next_day_open(
        token: int,
        current_date: pd.Timestamp,
        all_dates: list[pd.Timestamp],
        day_idx: int,
        ohlcv_data: dict[int, pd.DataFrame],
    ) -> Optional[float]:
        """Return the open price on the next trading day for *token*."""
        ohlcv = ohlcv_data.get(token)
        if ohlcv is None:
            return None
        for future_idx in range(day_idx + 1, min(day_idx + 5, len(all_dates))):
            future_date = all_dates[future_idx]
            if future_date in ohlcv.index:
                return float(ohlcv.loc[future_date, "open"])
        return None

    @staticmethod
    def _next_trading_date(
        all_dates: list[pd.Timestamp], day_idx: int
    ) -> pd.Timestamp:
        """Return the next date after day_idx (or last date if at end)."""
        if day_idx + 1 < len(all_dates):
            return all_dates[day_idx + 1]
        return all_dates[day_idx]

    @staticmethod
    def _mark_to_market(
        positions: list[dict],
        current_date: pd.Timestamp,
        ohlcv_data: dict[int, pd.DataFrame],
    ) -> float:
        """Return total market value of all open positions at current_date."""
        total = 0.0
        for pos in positions:
            ohlcv = ohlcv_data.get(pos["instrument_token"])
            if ohlcv is not None and current_date in ohlcv.index:
                price = float(ohlcv.loc[current_date, "close"])
            else:
                price = pos["entry_price"]  # fallback
            total += price * pos["quantity"]
        return total
