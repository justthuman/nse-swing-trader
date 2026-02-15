"""
Portfolio-level risk controls.

Enforces position count caps, daily-loss halts, drawdown-based sizing
reductions, and sector concentration limits.
"""

import logging
from typing import Tuple

from config.settings import settings

logger = logging.getLogger(__name__)


class PortfolioLimits:
    """Gate-keeper that decides whether a new trade is permissible."""

    def __init__(self, capital: float = None):
        self.capital = capital or settings.CAPITAL

        # Position count scaled by capital
        self.max_positions = self._max_positions(self.capital)

        # Risk thresholds from central config
        self.daily_loss_limit = settings.DAILY_LOSS_LIMIT      # 0.03 = 3%
        self.drawdown_reduce = settings.DRAWDOWN_REDUCE        # 0.05 = 5%
        self.drawdown_halt = settings.DRAWDOWN_HALT            # 0.10 = 10%
        self.max_sector_exposure = settings.MAX_SECTOR_EXPOSURE  # 2

    # ------------------------------------------------------------------
    # Position-count heuristic (user-specified tiers)
    # ------------------------------------------------------------------
    @staticmethod
    def _max_positions(capital: float) -> int:
        """Scale maximum simultaneous positions by available capital."""
        if capital <= 10_000:
            return 2
        if capital <= 25_000:
            return 3
        if capital <= 50_000:
            return 4
        return 5

    # ------------------------------------------------------------------
    # Main admission gate
    # ------------------------------------------------------------------
    def can_open_position(
        self,
        current_positions: int,
        daily_pnl_pct: float,
        drawdown_pct: float,
    ) -> Tuple[bool, str]:
        """Decide whether a new position may be opened.

        Args:
            current_positions: Number of positions currently held.
            daily_pnl_pct: Today's P&L as a fraction (negative = loss).
            drawdown_pct: Current drawdown from peak equity as a positive
                          fraction (e.g. 0.06 = 6% drawdown).

        Returns:
            (allowed, reason): *allowed* is True if the trade may proceed;
            *reason* explains why it was blocked (empty string when allowed).
        """
        # 1. Max positions
        if current_positions >= self.max_positions:
            reason = (
                f"Max positions reached: {current_positions}/{self.max_positions}"
            )
            logger.warning("Position blocked: %s", reason)
            return False, reason

        # 2. Daily loss limit
        if not self.check_daily_loss(daily_pnl_pct):
            reason = (
                f"Daily loss limit breached: {daily_pnl_pct:.2%} "
                f"(limit {self.daily_loss_limit:.2%})"
            )
            logger.warning("Position blocked: %s", reason)
            return False, reason

        # 3. Drawdown halt
        if drawdown_pct >= self.drawdown_halt:
            reason = (
                f"Drawdown halt active: {drawdown_pct:.2%} "
                f"(halt threshold {self.drawdown_halt:.2%})"
            )
            logger.warning("Position blocked: %s", reason)
            return False, reason

        logger.info(
            "Position allowed: positions=%d/%d, daily_pnl=%.2f%%, dd=%.2f%%",
            current_positions,
            self.max_positions,
            daily_pnl_pct * 100,
            drawdown_pct * 100,
        )
        return True, ""

    # ------------------------------------------------------------------
    # Drawdown-based size multiplier
    # ------------------------------------------------------------------
    def get_size_multiplier(self, drawdown_pct: float) -> float:
        """Return a scaling factor for position size based on drawdown.

        - drawdown > DRAWDOWN_HALT  (10%): 0.0  (no trading)
        - drawdown > DRAWDOWN_REDUCE (5%): 0.5  (half size)
        - otherwise:                       1.0  (full size)
        """
        if drawdown_pct > self.drawdown_halt:
            logger.warning(
                "Size multiplier 0.0: drawdown %.2f%% > halt %.2f%%",
                drawdown_pct * 100,
                self.drawdown_halt * 100,
            )
            return 0.0

        if drawdown_pct > self.drawdown_reduce:
            logger.info(
                "Size multiplier 0.5: drawdown %.2f%% > reduce %.2f%%",
                drawdown_pct * 100,
                self.drawdown_reduce * 100,
            )
            return 0.5

        return 1.0

    # ------------------------------------------------------------------
    # Sector concentration
    # ------------------------------------------------------------------
    def check_sector_exposure(
        self,
        current_positions: list[dict],
        new_signal_sector: str,
    ) -> bool:
        """Return True if the new signal's sector is within limits.

        Each element of *current_positions* is expected to have a
        ``"sector"`` key.

        Args:
            current_positions: List of dicts representing open positions.
            new_signal_sector: Sector of the incoming signal.

        Returns:
            True if adding one more position in *new_signal_sector* is
            within the ``MAX_SECTOR_EXPOSURE`` cap; False otherwise.
        """
        sector_count = sum(
            1
            for pos in current_positions
            if pos.get("sector", "").lower() == new_signal_sector.lower()
        )
        allowed = sector_count < self.max_sector_exposure

        if not allowed:
            logger.warning(
                "Sector exposure limit: %d positions already in '%s' "
                "(max %d)",
                sector_count,
                new_signal_sector,
                self.max_sector_exposure,
            )
        else:
            logger.debug(
                "Sector '%s' has %d/%d positions — room for one more",
                new_signal_sector,
                sector_count,
                self.max_sector_exposure,
            )

        return allowed

    # ------------------------------------------------------------------
    # Daily loss check
    # ------------------------------------------------------------------
    def check_daily_loss(self, daily_pnl_pct: float) -> bool:
        """Return True if the daily P&L is within the loss limit.

        A *daily_pnl_pct* of -0.025 means a 2.5% loss so far today.
        The position is within limits as long as the loss has not reached
        or exceeded ``DAILY_LOSS_LIMIT`` (3%).

        Returns:
            True if trading may continue; False if the daily loss cap
            has been hit.
        """
        within_limit = abs(min(daily_pnl_pct, 0)) < self.daily_loss_limit
        if not within_limit:
            logger.warning(
                "Daily loss limit reached: %.2f%% (limit %.2f%%)",
                daily_pnl_pct * 100,
                self.daily_loss_limit * 100,
            )
        return within_limit
