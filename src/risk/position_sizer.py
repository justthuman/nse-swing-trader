import logging
from config.settings import settings

logger = logging.getLogger(__name__)

class PositionSizer:
    """Calculate position sizes using fixed fractional method with ATR-based stops."""

    def __init__(self, capital: float = None):
        self.capital = capital or settings.CAPITAL
        self.max_risk_per_trade = settings.MAX_RISK_PER_TRADE  # 0.02 = 2%
        self.max_position_pct = settings.MAX_POSITION_PCT  # 0.40 = 40%

    def calculate(self, entry_price: float, stop_loss: float) -> dict:
        """Calculate position size.

        Returns dict with:
            quantity: number of shares to buy
            position_value: total value of position
            risk_amount: amount at risk (capital * risk_pct)
            risk_per_share: entry_price - stop_loss
        """
        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share <= 0:
            logger.warning("Invalid stop loss: risk_per_share <= 0")
            return {"quantity": 0, "position_value": 0, "risk_amount": 0, "risk_per_share": 0}

        risk_amount = self.capital * self.max_risk_per_trade
        quantity = int(risk_amount / risk_per_share)

        # Cap at max position size
        max_quantity = int((self.capital * self.max_position_pct) / entry_price)
        quantity = min(quantity, max_quantity)

        # Must buy at least 1 share
        quantity = max(quantity, 0)
        if quantity * entry_price > self.capital:
            quantity = int(self.capital / entry_price)

        position_value = quantity * entry_price

        return {
            "quantity": quantity,
            "position_value": round(position_value, 2),
            "risk_amount": round(risk_amount, 2),
            "risk_per_share": round(risk_per_share, 2),
        }

    def update_capital(self, new_capital: float):
        """Update capital (after P&L changes)."""
        self.capital = new_capital
        logger.info(f"Capital updated to {new_capital:.2f}")
