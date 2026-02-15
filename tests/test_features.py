"""Tests for feature computation."""
import pytest
import pandas as pd
import numpy as np

class TestTechnicalIndicators:
    def test_compute_rsi(self, sample_ohlcv):
        from src.features.technical import compute_rsi
        rsi = compute_rsi(sample_ohlcv)
        assert len(rsi) == len(sample_ohlcv)
        # RSI should be between 0 and 100 (after warmup period)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_compute_macd(self, sample_ohlcv):
        from src.features.technical import compute_macd
        macd = compute_macd(sample_ohlcv)
        assert "MACD" in macd.columns
        assert "MACD_signal" in macd.columns
        assert "MACD_histogram" in macd.columns

    def test_compute_bollinger(self, sample_ohlcv):
        from src.features.technical import compute_bollinger
        bb = compute_bollinger(sample_ohlcv)
        assert "BB_upper" in bb.columns
        assert "BB_middle" in bb.columns
        assert "BB_lower" in bb.columns
        valid_idx = bb.dropna().index
        assert (bb.loc[valid_idx, "BB_upper"] >= bb.loc[valid_idx, "BB_middle"]).all()
        assert (bb.loc[valid_idx, "BB_middle"] >= bb.loc[valid_idx, "BB_lower"]).all()

    def test_compute_all_technical(self, sample_ohlcv):
        from src.features.technical import compute_all_technical
        result = compute_all_technical(sample_ohlcv)
        expected_cols = ["RSI_14", "MACD", "ATR_14", "ADX_14", "EMA_9", "EMA_21", "EMA_50", "OBV"]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

class TestEngineeredFeatures:
    def test_compute_returns(self, sample_ohlcv):
        from src.features.engineered import compute_returns
        result = compute_returns(sample_ohlcv)
        assert "return_1d" in result.columns
        assert "return_5d" in result.columns

    def test_compute_volume_ratio(self, sample_ohlcv):
        from src.features.engineered import compute_volume_ratio
        ratio = compute_volume_ratio(sample_ohlcv)
        valid = ratio.dropna()
        assert (valid > 0).all()

    def test_compute_all_engineered(self, sample_ohlcv):
        from src.features.technical import compute_all_technical
        from src.features.engineered import compute_all_engineered
        df = compute_all_technical(sample_ohlcv)
        result = compute_all_engineered(df)
        expected = ["return_1d", "volume_ratio", "atr_pct", "dist_ema50", "day_of_week"]
        for col in expected:
            assert col in result.columns, f"Missing: {col}"
