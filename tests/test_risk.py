"""Tests for risk management."""
import pytest

class TestPositionSizer:
    def test_basic_sizing(self):
        from src.risk.position_sizer import PositionSizer
        sizer = PositionSizer(capital=10000)
        result = sizer.calculate(entry_price=100, stop_loss=95)
        assert result["quantity"] > 0
        assert result["position_value"] <= 10000 * 0.40  # Max 40%
        assert result["risk_amount"] == 200  # 2% of 10K

    def test_zero_risk_per_share(self):
        from src.risk.position_sizer import PositionSizer
        sizer = PositionSizer(capital=10000)
        result = sizer.calculate(entry_price=100, stop_loss=100)
        assert result["quantity"] == 0

    def test_respects_max_position(self):
        from src.risk.position_sizer import PositionSizer
        sizer = PositionSizer(capital=10000)
        # Very tight stop = huge quantity, but capped at 40%
        result = sizer.calculate(entry_price=100, stop_loss=99.9)
        assert result["position_value"] <= 4000

class TestStopLoss:
    def test_initial_stop(self):
        from src.risk.stop_loss import calculate_initial_stop
        stop = calculate_initial_stop(entry_price=100, atr=5)
        assert stop < 100
        assert stop == 100 - 2 * 5  # Default 2x ATR

    def test_trailing_stop_ratchets_up(self):
        from src.risk.stop_loss import calculate_trailing_stop
        # After 3 days in profit, should trail
        new_stop = calculate_trailing_stop(
            entry_price=100, current_price=110, atr=5,
            days_held=4, current_stop=90
        )
        assert new_stop >= 90  # Never lower

class TestPortfolioLimits:
    def test_max_positions(self):
        from src.risk.portfolio_limits import PortfolioLimits
        limits = PortfolioLimits(capital=10000)
        allowed, reason = limits.can_open_position(
            current_positions=2, daily_pnl_pct=0, drawdown_pct=0
        )
        assert not allowed  # 10K capital = max 2 positions

    def test_drawdown_halt(self):
        from src.risk.portfolio_limits import PortfolioLimits
        limits = PortfolioLimits(capital=10000)
        allowed, reason = limits.can_open_position(
            current_positions=0, daily_pnl_pct=0, drawdown_pct=11
        )
        assert not allowed
        assert "drawdown" in reason.lower() or "halt" in reason.lower()

    def test_size_multiplier_on_drawdown(self):
        from src.risk.portfolio_limits import PortfolioLimits
        limits = PortfolioLimits(capital=10000)
        assert limits.get_size_multiplier(3.0) == 1.0
        assert limits.get_size_multiplier(7.0) == 0.5
        assert limits.get_size_multiplier(12.0) == 0.0

class TestRiskManager:
    def test_evaluate_signal_approved(self, sample_signal):
        from src.risk.risk_manager import RiskManager
        rm = RiskManager(capital=10000)
        result = rm.evaluate_signal(
            signal=sample_signal,
            current_positions=[],
            portfolio_snapshot={"total_invested": 0, "cash": 10000, "drawdown_pct": 0, "daily_pnl_pct": 0, "peak_capital": 10000}
        )
        assert result["approved"] is True
        assert result["quantity"] > 0
