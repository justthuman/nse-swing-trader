"""
Central Risk Manager — orchestrates position sizing, stop-loss logic,
portfolio limits, and exit evaluation into a single entry-point.
"""

import logging
from datetime import datetime
from typing import Optional

from config.settings import settings
from src.risk.position_sizer import PositionSizer
from src.risk.stop_loss import (
    calculate_initial_stop,
    calculate_target,
    calculate_trailing_stop,
    should_stop_out,
)
from src.risk.portfolio_limits import PortfolioLimits

logger = logging.getLogger(__name__)


class RiskManager:
    """Orchestrate all risk checks for entry signals and open positions."""

    def __init__(self, capital: float = None):
        self.capital = capital or settings.CAPITAL
        self.peak_capital = self.capital  # track equity high-water mark
        self.sizer = PositionSizer(capital=self.capital)
        self.limits = PortfolioLimits(capital=self.capital)

        logger.info(
            "RiskManager initialised: capital=%.2f, max_positions=%d",
            self.capital,
            self.limits.max_positions,
        )

    # ------------------------------------------------------------------
    # Entry evaluation
    # ------------------------------------------------------------------
    def evaluate_signal(
        self,
        signal: dict,
        current_positions: list[dict],
        portfolio_snapshot: dict,
    ) -> dict:
        """Run every risk gate on an incoming signal and return a verdict.

        Args:
            signal: Must contain at least:
                - symbol (str)
                - entry_price (float)
                - atr (float)
                - sector (str)
            current_positions: List of dicts for open positions, each with
                at least a ``"sector"`` key.
            portfolio_snapshot: Output of :meth:`get_portfolio_state` with
                keys ``drawdown_pct``, ``daily_pnl_pct``, etc.

        Returns:
            dict with keys:
                approved (bool), quantity (int), stop_loss (float),
                target (float), reason (str), position_value (float)
        """
        entry_price = signal.get("entry_price", 0.0)
        atr = signal.get("atr", 0.0)
        sector = signal.get("sector", "unknown")
        symbol = signal.get("symbol", "???")

        drawdown_pct = portfolio_snapshot.get("drawdown_pct", 0.0)
        daily_pnl_pct = portfolio_snapshot.get("daily_pnl_pct", 0.0)

        logger.info(
            "Evaluating signal: %s @ %.2f  ATR=%.2f  sector=%s",
            symbol,
            entry_price,
            atr,
            sector,
        )

        # --- 1. Portfolio limits (max positions, daily loss, drawdown) ---
        allowed, reason = self.limits.can_open_position(
            current_positions=len(current_positions),
            daily_pnl_pct=daily_pnl_pct,
            drawdown_pct=drawdown_pct,
        )
        if not allowed:
            logger.warning("Signal REJECTED for %s: %s", symbol, reason)
            return self._rejection(reason)

        # --- 2. Sector exposure ---
        if not self.limits.check_sector_exposure(current_positions, sector):
            reason = f"Sector exposure limit reached for '{sector}'"
            logger.warning("Signal REJECTED for %s: %s", symbol, reason)
            return self._rejection(reason)

        # --- 3. Calculate stop-loss and target ---
        stop_loss = calculate_initial_stop(entry_price, atr)
        target = calculate_target(entry_price, atr)

        # --- 4. Position sizing ---
        sizing = self.sizer.calculate(entry_price, stop_loss)
        quantity = sizing["quantity"]

        # --- 5. Drawdown-based size multiplier ---
        multiplier = self.limits.get_size_multiplier(drawdown_pct)
        if multiplier < 1.0:
            adjusted_qty = int(quantity * multiplier)
            logger.info(
                "Drawdown multiplier %.1f applied: qty %d -> %d",
                multiplier,
                quantity,
                adjusted_qty,
            )
            quantity = adjusted_qty

        if quantity <= 0:
            reason = "Calculated quantity is 0 after risk adjustments"
            logger.warning("Signal REJECTED for %s: %s", symbol, reason)
            return self._rejection(reason)

        position_value = round(quantity * entry_price, 2)

        logger.info(
            "Signal APPROVED for %s: qty=%d, stop=%.2f, target=%.2f, "
            "value=%.2f",
            symbol,
            quantity,
            stop_loss,
            target,
            position_value,
        )

        return {
            "approved": True,
            "quantity": quantity,
            "stop_loss": stop_loss,
            "target": target,
            "reason": "All risk checks passed",
            "position_value": position_value,
        }

    # ------------------------------------------------------------------
    # Exit evaluation
    # ------------------------------------------------------------------
    def evaluate_exits(
        self,
        positions: list[dict],
        feature_data: dict,
    ) -> list[dict]:
        """Check every open position for exit conditions.

        Args:
            positions: List of position dicts, each containing at least:
                - symbol (str)
                - entry_price (float)
                - current_price (float)
                - current_low (float)
                - stop_loss (float)
                - days_held (int)
                - atr (float)
            feature_data: A dict keyed by symbol containing latest features.
                Currently used to look up per-symbol ATR if not on the
                position dict itself.

        Returns:
            List of action dicts:
                {"symbol": str, "action": "exit"|"update_stop",
                 "reason": str, "new_stop": float (optional)}
        """
        actions: list[dict] = []

        for pos in positions:
            symbol = pos["symbol"]
            entry_price = pos["entry_price"]
            current_price = pos.get("current_price", entry_price)
            current_low = pos.get("current_low", current_price)
            stop_loss = pos["stop_loss"]
            days_held = pos.get("days_held", 0)

            # ATR: prefer position-level, fall back to feature_data
            atr = pos.get("atr") or feature_data.get(symbol, {}).get("atr", 0.0)

            # --- 1. Time-based exit ---
            if days_held >= settings.TIME_EXIT_DAYS:
                logger.info(
                    "Time exit triggered for %s: %d days held (limit %d)",
                    symbol,
                    days_held,
                    settings.TIME_EXIT_DAYS,
                )
                actions.append(
                    {
                        "symbol": symbol,
                        "action": "exit",
                        "reason": (
                            f"Time exit: held {days_held} days "
                            f"(limit {settings.TIME_EXIT_DAYS})"
                        ),
                    }
                )
                continue  # no need for further checks if exiting

            # --- 2. Stop-loss check ---
            if should_stop_out(current_low, stop_loss):
                logger.info(
                    "Stop-loss exit for %s: low=%.2f <= stop=%.2f",
                    symbol,
                    current_low,
                    stop_loss,
                )
                actions.append(
                    {
                        "symbol": symbol,
                        "action": "exit",
                        "reason": (
                            f"Stop-loss hit: low {current_low:.2f} "
                            f"<= stop {stop_loss:.2f}"
                        ),
                    }
                )
                continue

            # --- 3. Trailing stop update ---
            new_stop = calculate_trailing_stop(
                entry_price=entry_price,
                current_price=current_price,
                atr=atr,
                days_held=days_held,
                current_stop=stop_loss,
            )
            if new_stop > stop_loss:
                logger.info(
                    "Trailing stop updated for %s: %.2f -> %.2f",
                    symbol,
                    stop_loss,
                    new_stop,
                )
                actions.append(
                    {
                        "symbol": symbol,
                        "action": "update_stop",
                        "reason": (
                            f"Trailing stop ratcheted: "
                            f"{stop_loss:.2f} -> {new_stop:.2f}"
                        ),
                        "new_stop": new_stop,
                    }
                )

        return actions

    # ------------------------------------------------------------------
    # Portfolio state
    # ------------------------------------------------------------------
    def get_portfolio_state(
        self,
        positions: list[dict],
        capital: float,
    ) -> dict:
        """Compute a snapshot of portfolio-level risk metrics.

        Args:
            positions: Open positions, each with ``"current_value"`` and
                ``"entry_value"`` keys.
            capital: Current available (uninvested) cash.

        Returns:
            dict with:
                total_invested, cash, unrealized_pnl, drawdown_pct,
                peak_capital, daily_pnl_pct
        """
        total_invested = sum(pos.get("current_value", 0.0) for pos in positions)
        entry_total = sum(pos.get("entry_value", 0.0) for pos in positions)
        unrealized_pnl = total_invested - entry_total

        equity = capital + total_invested
        # Update high-water mark
        if equity > self.peak_capital:
            self.peak_capital = equity

        drawdown = self.peak_capital - equity
        drawdown_pct = drawdown / self.peak_capital if self.peak_capital > 0 else 0.0

        # Daily PnL — callers should supply this from daily tracking;
        # here we approximate from unrealized PnL as a fraction of equity.
        daily_pnl_pct = unrealized_pnl / equity if equity > 0 else 0.0

        state = {
            "total_invested": round(total_invested, 2),
            "cash": round(capital, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "drawdown_pct": round(drawdown_pct, 4),
            "peak_capital": round(self.peak_capital, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 4),
        }

        logger.info(
            "Portfolio state: equity=%.2f, invested=%.2f, cash=%.2f, "
            "unrealized_pnl=%.2f, dd=%.2f%%, daily_pnl=%.2f%%",
            equity,
            total_invested,
            capital,
            unrealized_pnl,
            drawdown_pct * 100,
            daily_pnl_pct * 100,
        )

        return state

    # ------------------------------------------------------------------
    # Capital management
    # ------------------------------------------------------------------
    def update_capital(self, new_capital: float):
        """Propagate a capital change to the sizer and limits."""
        self.capital = new_capital
        self.sizer.update_capital(new_capital)
        self.limits = PortfolioLimits(capital=new_capital)
        logger.info("RiskManager capital updated to %.2f", new_capital)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _rejection(reason: str) -> dict:
        """Return a standardised rejection dict."""
        return {
            "approved": False,
            "quantity": 0,
            "stop_loss": 0.0,
            "target": 0.0,
            "reason": reason,
            "position_value": 0.0,
        }
