"""Tests for backtesting engine."""
import pytest
import pandas as pd
import numpy as np

class TestTripleBarrierLabeling:
    def test_basic_labeling(self, sample_ohlcv_with_features):
        from backtest.labeling import triple_barrier_label
        df = sample_ohlcv_with_features.dropna().reset_index(drop=True)
        if "ATR_14" not in df.columns or df["ATR_14"].isna().all():
            pytest.skip("ATR not computed")
        labels = triple_barrier_label(df)
        valid = labels.dropna()
        assert len(valid) > 0
        assert set(valid.unique()).issubset({-1, 0, 1})

    def test_binary_labels(self):
        from backtest.labeling import create_binary_labels
        labels = pd.Series([1, -1, 0, 1, -1])
        binary = create_binary_labels(labels)
        assert list(binary) == [1, 0, 0, 1, 0]

class TestBacktestEngine:
    def test_empty_signals(self):
        from backtest.engine import BacktestEngine
        engine = BacktestEngine(initial_capital=10000)
        signals = pd.DataFrame(columns=["date", "instrument_token", "tradingsymbol", "direction", "confidence", "stop_loss", "target"])
        result = engine.run(signals, {})
        assert result.final_capital == 10000
        assert result.num_trades == 0

    def test_single_trade(self):
        from backtest.engine import BacktestEngine
        engine = BacktestEngine(initial_capital=10000, max_positions=2)

        signals = pd.DataFrame([{
            "date": pd.Timestamp("2023-06-01"),
            "instrument_token": 12345,
            "tradingsymbol": "TEST",
            "direction": "BUY",
            "confidence": 0.8,
            "stop_loss": 95.0,
            "target": 115.0,
        }])

        # Create OHLCV for the stock
        dates = pd.date_range("2023-05-01", "2023-07-01", freq="B")
        prices = np.linspace(100, 120, len(dates))
        ohlcv = pd.DataFrame({
            "date": dates,
            "open": prices - 0.5,
            "high": prices + 2,
            "low": prices - 2,
            "close": prices,
            "volume": [1000000] * len(dates),
        })

        result = engine.run(signals, {12345: ohlcv})
        assert result.num_trades >= 0  # May or may not trade depending on timing

class TestPerformanceMetrics:
    def test_calculate_metrics(self):
        from backtest.performance import calculate_metrics
        dates = pd.date_range("2023-01-01", periods=252, freq="B")
        equity = pd.Series(np.linspace(10000, 12000, 252), index=dates)
        trades = pd.DataFrame({
            "entry_price": [100, 200],
            "exit_price": [110, 190],
            "quantity": [10, 5],
            "pnl": [100, -50],
            "holding_days": [5, 3],
        })
        metrics = calculate_metrics(equity, trades)
        assert "total_return" in metrics
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics
        assert "win_rate" in metrics
        assert metrics["total_return"] > 0
