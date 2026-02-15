# NSE Swing Trader - Project Guide

## Overview
Autonomous algorithmic swing trading system for the Indian stock market (NSE) via Zerodha Kite Connect API. Designed to run unattended on an AWS Mumbai VPS during Indian market hours (9:15 AM - 3:30 PM IST).

- **Language**: Python 3.11
- **Database**: SQLite (WAL mode)
- **ML**: XGBoost for signal generation
- **Indicators**: pandas-ta
- **Broker**: Zerodha Kite Connect API
- **Notifications**: Telegram Bot API
- **Trading**: Pure equity delivery (CNC), no leverage/futures/options
- **Holding period**: 2-14 days (swing)

## Project Structure
```
nse-swing-trader/
├── config/           # Settings (singleton), instruments filters, NSE holidays
├── src/
│   ├── auth/         # Kite TOTP login, token caching (expires 6 AM IST)
│   ├── data/         # SQLite schema (8 tables), OHLCV fetcher, universe selector, preprocessor
│   ├── features/     # Technical indicators (pandas-ta), engineered features, pipeline
│   ├── models/       # 4 models + ensemble (RSI, MACD, Bollinger, XGBoost)
│   ├── risk/         # Position sizing, ATR stops, portfolio limits, risk manager
│   ├── execution/    # AMO orders, GTT stops, portfolio tracker, paper trader
│   ├── notifications/# Telegram alerts
│   └── monitoring/   # Health checks, trade journal
├── backtest/         # Engine, walk-forward, triple barrier labeling, performance
├── scripts/          # daily_run, morning_sync, backfill, train_models, setup_db
├── tests/            # pytest suite with fixtures and mocks
├── deploy/           # EC2 setup script, crontab
├── data/             # .gitignored - SQLite DB, saved models
└── logs/             # .gitignored - rotating log files
```

## Key Architecture Patterns

### Singleton Config
`config/settings.py` reads from `.env` once. Import everywhere as:
```python
from config.settings import settings
```

### Model Interface
All models inherit from `BaseModel` (`src/models/base.py`):
```python
class BaseModel(ABC):
    def generate_signals(self, df, tradingsymbol, instrument_token) -> list[Signal]
    def generate_exit_signals(self, df, position) -> Optional[Signal]
```
`Signal` is a dataclass with: instrument_token, tradingsymbol, direction, confidence, model_name, stop_loss, target, entry_price, metadata.

### Ensemble Logic
- Requires **>= 2 models** agreeing on BUY
- Weighted confidence must be **> 0.6**
- Exits when **> 50% weight** votes SELL
- Weights rebalanced monthly based on Sharpe ratio

### Paper vs Live Trading
`PaperTrader` is a drop-in replacement for `OrderManager` — same interface. Controlled by `TRADING_MODE=paper|live` in `.env`.

### Order Types
- **Entry**: AMO (After Market Order) with LIMIT at close * 1.005
- **Stop-loss**: GTT (Good Till Triggered) — lives on exchange, survives system crashes
- **Target + Stop**: GTT OCO (One Cancels Other)
- **Product**: CNC (delivery)
- **Tag**: All orders tagged "NSWING"

### Database Schema (SQLite)
8 tables: `instruments`, `daily_ohlcv`, `features`, `signals`, `orders`, `positions`, `portfolio_snapshots`, `system_log`. Key indexes on `(instrument_token, date)`.

### Backtest Engine
- Day-by-day simulation, fills at next day's open
- Transaction cost: 0.12% round-trip
- Mirrors live execution logic exactly
- Walk-forward: 504d train, 126d test, 10d purge gap

## Risk Parameters
| Parameter | Value |
|-----------|-------|
| Risk per trade | 2% of capital |
| Max single position | 40% of capital |
| Max positions | 2 (Rs 10K) / 4 (Rs 50K) |
| Daily loss halt | 3% |
| Drawdown reduce size | 5% |
| Drawdown halt trading | 10% |
| Max same-sector stocks | 2 |
| Time exit | 10 trading days |
| Stop-loss | 2x ATR (adaptive: 1.5x-2.5x) |
| Target | 3x ATR |

## Cron Schedule (IST, Mon-Fri)
| Time | Script | Purpose |
|------|--------|---------|
| 9:30 AM | morning_sync.py | Check AMO fills, place GTT stops |
| 4:00 PM | daily_run.py | Main run: fetch data, signals, place orders |
| Every 6h | health_check | API/DB/disk monitoring |
| Sat 10 AM | universe refresh | Update stock universe |
| 1st of month 5 PM | train_models.py | Retrain XGBoost |

## Daily Run Flow (scripts/daily_run.py)
1. Check if trading day (skip weekends/holidays)
2. Authenticate with Kite (auto TOTP)
3. Sync portfolio (check fills)
4. Fetch today's OHLCV for universe
5. Compute features
6. Check exits for open positions -> place sell AMOs
7. Generate ensemble signals
8. Risk filter -> place AMO buy orders
9. Update trailing stops
10. Take portfolio snapshot
11. Send Telegram summary

## Running Commands
```bash
# Initial setup
cp .env.example .env          # Fill in credentials
pip install -e ".[dev]"        # Install dependencies
python scripts/setup_db.py     # Initialize database
python scripts/backfill_data.py # Load 5 years of data

# Daily operations (automated via cron)
python scripts/daily_run.py    # Main trading run
python scripts/morning_sync.py # Check fills, place stops

# Testing
pytest tests/                  # Run all tests
pytest tests/test_models.py    # Run specific test file

# Model training
python scripts/train_models.py # Monthly retraining
```

## Dependencies
kiteconnect, pandas, numpy, pandas-ta, python-dotenv, pyotp, requests, xgboost, scikit-learn, shap, joblib, quantstats

## Capital Scaling Plan
| Stage | Capital | Max Positions |
|-------|---------|---------------|
| Micro-live | Rs 5,000 | 1 |
| Test | Rs 10,000 | 2 |
| Scale 1 | Rs 25,000 | 3 |
| Scale 2 | Rs 50,000 | 4 |

## SEBI Compliance
- Static IP required: AWS Mumbai Elastic IP
- Below 10 orders/second: System places 2-5 orders/day
- Indian servers: AWS ap-south-1
