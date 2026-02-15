# NSE Swing Trader

Autonomous algorithmic swing trading system for the Indian stock market (NSE) via Zerodha Kite Connect API. Designed to run fully unattended on an AWS Mumbai VPS during Indian market hours.

## Features

- **4 Signal Models** — RSI Mean Reversion, MACD Trend Following, Bollinger Breakout, XGBoost ML
- **Weighted Ensemble** — Combines all models via confidence-weighted voting (requires ≥2 agreeing)
- **ATR-Based Risk Management** — Adaptive stop-losses, position sizing, portfolio-level drawdown controls
- **Automated Execution** — AMO (After Market Orders) for entries, GTT (Good Till Triggered) for stop-losses
- **Paper Trading Mode** — Drop-in simulated execution for safe testing with real market data
- **Backtesting Engine** — Day-by-day simulation with walk-forward analysis and triple barrier labeling
- **Telegram Notifications** — Trade alerts, daily summaries, error alerts, health checks
- **AWS Deployment** — EC2 setup script, cron scheduling, log rotation

## How It Works

```
4:00 PM IST (daily_run.py)          9:30 AM IST (morning_sync.py)
┌─────────────────────┐              ┌──────────────────────┐
│ Authenticate (TOTP) │              │ Check AMO fills      │
│ Sync portfolio      │              │ Place GTT stop-loss  │
│ Fetch today's OHLCV │              │ Place GTT target     │
│ Compute features    │              │ Check GTT triggers   │
│ Check exits         │              │ Send morning status  │
│ Generate signals    │              └──────────────────────┘
│ Risk filter         │
│ Place AMO orders    │
│ Update trailing stops│
│ Send daily summary  │
└─────────────────────┘
```

## Trading Strategy

| Component | Approach |
|-----------|----------|
| Universe | Nifty 200 filtered by price (₹50-5000), turnover (>₹5Cr), listing age (>1yr) |
| Entry | Ensemble confidence >0.6, ≥2 models agree, AMO limit order at close×1.005 |
| Stop-Loss | ATR-based (2x ATR, adaptive 1.5x-2.5x), placed as GTT on exchange |
| Target | 3x ATR, placed as GTT OCO |
| Position Sizing | Fixed fractional — risk 2% of capital per trade, max 40% in one stock |
| Time Exit | Forced exit after 10 trading days |
| Holding Period | 2-14 days (swing) |
| Product | CNC (equity delivery), no leverage |

## Risk Controls

| Parameter | Value |
|-----------|-------|
| Max risk per trade | 2% of capital |
| Max single position | 40% of capital |
| Max concurrent positions | 2 (₹10K) / 4 (₹50K) |
| Daily loss halt | 3% — stops new entries |
| Drawdown 5% | Reduce position sizes by 50% |
| Drawdown 10% | Halt all trading, alert for manual review |
| Max same-sector stocks | 2 |

## Project Structure

```
nse-swing-trader/
├── config/              # Settings, instrument filters, NSE holiday calendar
├── src/
│   ├── auth/            # Kite TOTP login, token caching
│   ├── data/            # SQLite schema, OHLCV fetcher, universe selector
│   ├── features/        # Technical indicators (pandas-ta), engineered features
│   ├── models/          # RSI, MACD, Bollinger, XGBoost, ensemble, registry
│   ├── risk/            # Position sizing, stop-loss, portfolio limits
│   ├── execution/       # AMO/GTT orders, portfolio tracker, paper trader
│   ├── notifications/   # Telegram bot alerts
│   └── monitoring/      # Health checks, trade journal
├── backtest/            # Engine, walk-forward analysis, labeling, metrics
├── scripts/             # daily_run, morning_sync, backfill, train, setup_db
├── tests/               # pytest suite with fixtures and mocks
└── deploy/              # EC2 setup script, cron schedule
```

## Setup

### Prerequisites

- Python 3.11+
- [Zerodha Kite Connect API](https://kite.trade) subscription (₹2,000/month)
- Telegram bot (free via [@BotFather](https://t.me/botfather))

### Installation

```bash
git clone https://github.com/justthuman/nse-swing-trader.git
cd nse-swing-trader

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Configure credentials
cp .env.example .env
# Edit .env with your Kite API keys, TOTP secret, Telegram token
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `KITE_API_KEY` | Kite Connect API key |
| `KITE_API_SECRET` | Kite Connect API secret |
| `KITE_USER_ID` | Zerodha user ID |
| `KITE_PASSWORD` | Zerodha password |
| `KITE_TOTP_SECRET` | TOTP secret from Zerodha 2FA setup |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | Your Telegram chat ID |
| `TRADING_MODE` | `paper` (default) or `live` |
| `CAPITAL` | Starting capital in INR (default: 10000) |

### Initialize

```bash
# Create database tables
python scripts/setup_db.py

# Backfill 5 years of historical data
python scripts/backfill_data.py

# Run tests
pytest tests/
```

## Usage

### Paper Trading (Recommended First)

```bash
# Set TRADING_MODE=paper in .env, then:
python scripts/daily_run.py     # Run after market close (4 PM IST)
python scripts/morning_sync.py  # Run after market open (9:30 AM IST)
```

Paper trade for at least 4-8 weeks before going live.

### Live Trading

After successful paper trading, change `TRADING_MODE=live` in `.env` and follow the capital scaling plan:

| Stage | Duration | Capital | Max Positions |
|-------|----------|---------|---------------|
| Micro-live | 2 weeks | ₹5,000 | 1 |
| Test | 4 weeks | ₹10,000 | 2 |
| Scale 1 | 4 weeks | ₹25,000 | 3 |
| Scale 2 | Ongoing | ₹50,000 | 4 |

### Backtesting

```python
from backtest.engine import BacktestEngine
from backtest.performance import generate_report

engine = BacktestEngine(initial_capital=10000)
result = engine.run(signals_df, ohlcv_data)
report = generate_report(result)
print(report)
```

### Model Retraining

```bash
python scripts/train_models.py  # Monthly XGBoost retraining
```

## Deployment (AWS Mumbai)

```bash
# On a fresh Ubuntu 22.04 EC2 instance (t3.micro, ap-south-1):
sudo bash deploy/setup_ec2.sh
```

This sets up Python 3.11, cron jobs, log rotation, and firewall rules. See `deploy/crontab.txt` for the full schedule.

**Requirements:**
- EC2 `t3.micro` in `ap-south-1` (Mumbai) — ~₹700/month
- Elastic IP (static) — required by SEBI, whitelist in Kite Connect portal
- Kite Connect data API — ₹500/month

## Cron Schedule (IST)

| Time | Job | Purpose |
|------|-----|---------|
| 9:30 AM Mon-Fri | `morning_sync.py` | Check AMO fills, place GTT stops |
| 4:00 PM Mon-Fri | `daily_run.py` | Main trading run |
| Every 6 hours | Health check | API/DB/disk monitoring |
| Saturday 10 AM | Universe refresh | Update stock universe |
| 1st of month 5 PM | `train_models.py` | Retrain XGBoost model |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| Broker API | Zerodha Kite Connect |
| Database | SQLite (WAL mode) |
| ML Model | XGBoost |
| Indicators | pandas-ta |
| Notifications | Telegram Bot API |
| Scheduling | System cron |
| Infrastructure | AWS EC2 Mumbai |

## SEBI Compliance

- **Static IP**: AWS Mumbai Elastic IP satisfies the requirement
- **Order rate**: System places 2-5 orders/day (well below 10 OPS threshold)
- **Indian servers**: AWS `ap-south-1` (Mumbai)

## Disclaimer

This software is for educational and research purposes. Algorithmic trading involves significant financial risk. Past backtest performance does not guarantee future results. Always paper trade extensively before risking real capital. The authors are not responsible for any financial losses incurred through the use of this software.

## License

MIT
