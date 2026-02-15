"""Shared test fixtures for NSE Swing Trader."""
import pytest
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

@pytest.fixture
def sample_ohlcv():
    """Generate 200 days of synthetic OHLCV data."""
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", periods=200, freq="B")  # Business days

    # Generate realistic price series using random walk
    base_price = 100.0
    returns = np.random.normal(0.0005, 0.02, len(dates))
    prices = base_price * np.cumprod(1 + returns)

    df = pd.DataFrame({
        "date": dates,
        "open": prices * (1 + np.random.uniform(-0.01, 0.01, len(dates))),
        "high": prices * (1 + np.random.uniform(0.005, 0.03, len(dates))),
        "low": prices * (1 - np.random.uniform(0.005, 0.03, len(dates))),
        "close": prices,
        "volume": np.random.randint(100000, 5000000, len(dates)),
    })

    # Ensure high >= open, close, low and low <= open, close, high
    df["high"] = df[["open", "high", "close"]].max(axis=1) * 1.001
    df["low"] = df[["open", "low", "close"]].min(axis=1) * 0.999

    return df

@pytest.fixture
def sample_ohlcv_with_features(sample_ohlcv):
    """OHLCV data with technical and engineered features pre-computed."""
    from src.features.technical import compute_all_technical
    from src.features.engineered import compute_all_engineered

    df = compute_all_technical(sample_ohlcv)
    df = compute_all_engineered(df)
    return df

@pytest.fixture
def in_memory_db():
    """Create an in-memory SQLite database with schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row

    # Create tables (same schema as database.py)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS instruments (
            instrument_token INTEGER PRIMARY KEY,
            tradingsymbol TEXT NOT NULL,
            name TEXT,
            exchange TEXT,
            segment TEXT,
            lot_size INTEGER DEFAULT 1,
            tick_size REAL DEFAULT 0.05,
            last_price REAL,
            sector TEXT,
            listed_date TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS daily_ohlcv (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_token INTEGER NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            UNIQUE(instrument_token, date)
        );

        CREATE TABLE IF NOT EXISTS features (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_token INTEGER NOT NULL,
            date TEXT NOT NULL,
            rsi_14 REAL, macd REAL, macd_signal REAL, macd_histogram REAL,
            bb_upper REAL, bb_middle REAL, bb_lower REAL, bb_pctb REAL,
            atr_14 REAL, adx_14 REAL, ema_9 REAL, ema_21 REAL, ema_50 REAL, obv REAL,
            return_1d REAL, return_3d REAL, return_5d REAL, return_10d REAL,
            volume_ratio REAL, volume_spike INTEGER, atr_pct REAL, dist_ema50 REAL,
            day_of_week INTEGER, obv_change_10 REAL, rsi_roc REAL, macdh_roc REAL,
            UNIQUE(instrument_token, date)
        );

        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_token INTEGER,
            tradingsymbol TEXT,
            date TEXT,
            model_name TEXT,
            direction TEXT,
            confidence REAL,
            features_json TEXT,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT,
            instrument_token INTEGER,
            tradingsymbol TEXT,
            order_type TEXT,
            transaction_type TEXT,
            quantity INTEGER,
            price REAL,
            trigger_price REAL,
            status TEXT,
            is_paper INTEGER DEFAULT 0,
            tag TEXT,
            placed_at TEXT,
            filled_at TEXT,
            filled_price REAL,
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            instrument_token INTEGER,
            tradingsymbol TEXT,
            entry_date TEXT,
            entry_price REAL,
            quantity INTEGER,
            stop_loss REAL,
            target REAL,
            current_price REAL,
            unrealized_pnl REAL,
            days_held INTEGER DEFAULT 0,
            status TEXT DEFAULT 'OPEN',
            exit_date TEXT,
            exit_price REAL,
            realized_pnl REAL,
            exit_reason TEXT,
            is_paper INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS portfolio_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT UNIQUE,
            total_capital REAL,
            invested REAL,
            cash REAL,
            unrealized_pnl REAL,
            realized_pnl_cumulative REAL,
            num_positions INTEGER,
            drawdown_pct REAL,
            peak_capital REAL
        );

        CREATE TABLE IF NOT EXISTS system_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            level TEXT,
            module TEXT,
            message TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_ohlcv_token_date ON daily_ohlcv(instrument_token, date);
        CREATE INDEX IF NOT EXISTS idx_features_token_date ON features(instrument_token, date);
    """)

    yield conn
    conn.close()

@pytest.fixture
def mock_kite():
    """Create a mock KiteConnect instance."""
    kite = MagicMock()
    kite.GTT_TYPE_SINGLE = "single"
    kite.GTT_TYPE_OCO = "two-leg"

    # Mock profile
    kite.profile.return_value = {"user_id": "TEST123", "user_name": "Test User"}

    # Mock instruments
    kite.instruments.return_value = [
        {
            "instrument_token": 12345,
            "tradingsymbol": "INFY",
            "name": "INFOSYS LIMITED",
            "exchange": "NSE",
            "segment": "NSE",
            "instrument_type": "EQ",
            "lot_size": 1,
            "tick_size": 0.05,
            "last_price": 150.0,
        },
        {
            "instrument_token": 67890,
            "tradingsymbol": "TCS",
            "name": "TATA CONSULTANCY SERVICES",
            "exchange": "NSE",
            "segment": "NSE",
            "instrument_type": "EQ",
            "lot_size": 1,
            "tick_size": 0.05,
            "last_price": 350.0,
        },
    ]

    # Mock historical data
    def mock_historical(token, from_date, to_date, interval):
        dates = pd.date_range(start=from_date, end=to_date, freq="B")
        np.random.seed(token)
        base = 100 + (token % 400)
        data = []
        price = base
        for d in dates:
            ret = np.random.normal(0.001, 0.02)
            price *= (1 + ret)
            o = price * (1 + np.random.uniform(-0.005, 0.005))
            h = max(o, price) * (1 + np.random.uniform(0.001, 0.02))
            l = min(o, price) * (1 - np.random.uniform(0.001, 0.02))
            vol = np.random.randint(100000, 3000000)
            data.append({"date": d, "open": o, "high": h, "low": l, "close": price, "volume": vol})
        return data

    kite.historical_data.side_effect = mock_historical

    # Mock orders
    kite.place_order.return_value = "ORD12345"
    kite.place_gtt.return_value = 98765
    kite.orders.return_value = []
    kite.get_gtts.return_value = []
    kite.positions.return_value = {"net": [], "day": []}

    return kite

@pytest.fixture
def sample_position():
    """Sample open position dict."""
    return {
        "instrument_token": 12345,
        "tradingsymbol": "INFY",
        "entry_date": "2024-01-15",
        "entry_price": 150.0,
        "quantity": 10,
        "stop_loss": 142.0,
        "target": 165.0,
        "current_price": 155.0,
        "unrealized_pnl": 50.0,
        "days_held": 3,
        "status": "OPEN",
    }

@pytest.fixture
def sample_signal():
    """Sample trading signal."""
    from src.models.base import Signal
    return Signal(
        instrument_token=12345,
        tradingsymbol="INFY",
        direction="BUY",
        confidence=0.75,
        model_name="test_model",
        stop_loss=142.0,
        target=165.0,
        entry_price=150.0,
    )
