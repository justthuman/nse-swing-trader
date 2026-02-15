#!/usr/bin/env python3
"""Main daily trading run. Scheduled for 4:00 PM IST Mon-Fri."""
import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings, setup_logging
from config.holidays import is_trading_day
from src.auth.kite_auth import KiteAuthenticator
from src.data.database import get_connection, init_db
from src.data.fetcher import DataFetcher
from src.data.universe import UniverseSelector
from src.features.pipeline import FeaturePipeline
from src.models.rsi_mean_reversion import RSIMeanReversion
from src.models.macd_trend import MACDTrend
from src.models.bollinger_breakout import BollingerBreakout
from src.models.xgboost_model import XGBoostModel
from src.models.ensemble import EnsembleModel
from src.risk.risk_manager import RiskManager
from src.execution.order_manager import OrderManager
from src.execution.paper_trader import PaperTrader
from src.execution.portfolio_tracker import PortfolioTracker
from src.notifications.telegram import TelegramNotifier
from src.monitoring.trade_journal import TradeJournal

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))

def main():
    setup_logging()
    notifier = TelegramNotifier()
    journal = TradeJournal()
    today = datetime.now(IST).date()

    try:
        # Step 0: Check if trading day
        if not is_trading_day(today):
            logger.info(f"{today} is not a trading day. Exiting.")
            return

        journal.log_system_event("INFO", "daily_run", f"Starting daily run for {today}")

        # Step 1: Authenticate
        logger.info("Step 1: Authenticating with Kite...")
        auth = KiteAuthenticator()
        kite = auth.get_kite()

        # Step 2: Setup execution engine
        is_paper = settings.TRADING_MODE == "paper"
        if is_paper:
            executor = PaperTrader()
            logger.info("Running in PAPER mode")
        else:
            executor = OrderManager(kite)
            logger.info("Running in LIVE mode")

        tracker = PortfolioTracker(kite)

        # Step 3: Sync portfolio
        logger.info("Step 3: Syncing portfolio...")
        tracker.sync_positions()
        open_positions = tracker.get_open_positions()
        snapshot = tracker.get_latest_snapshot()
        current_capital = snapshot.get("total_capital", settings.CAPITAL) if snapshot else settings.CAPITAL

        # Step 4: Fetch today's data
        logger.info("Step 4: Fetching today's OHLCV data...")
        universe = UniverseSelector(kite)
        tokens = universe.get_universe()
        fetcher = DataFetcher(kite)
        fetcher.fetch_daily_update(tokens, today)

        # Step 5: Compute features
        logger.info("Step 5: Computing features...")
        conn = get_connection()
        pipeline = FeaturePipeline(conn)
        feature_data = pipeline.compute_for_universe(tokens, today)
        conn.close()

        # Step 6: Check exits for open positions
        logger.info("Step 6: Checking exits for open positions...")
        risk_mgr = RiskManager(current_capital)
        exits = risk_mgr.evaluate_exits(open_positions, feature_data)
        exit_count = 0
        for exit_action in exits:
            token = exit_action["instrument_token"]
            symbol = exit_action["tradingsymbol"]
            qty = exit_action["quantity"]
            # Get latest close for limit price
            if token in feature_data and len(feature_data[token]) > 0:
                close = feature_data[token]["close"].iloc[-1]
                limit_price = round(close * 0.995, 1)  # Slight discount
                result = executor.place_amo_sell(symbol, qty, limit_price, token)
                if result["status"] != "FAILED":
                    exit_count += 1
                    notifier.send_trade_alert("SELL", symbol, qty, limit_price, is_paper=is_paper)
                    journal.log_system_event("INFO", "daily_run",
                        f"Exit order placed: {symbol} qty={qty} reason={exit_action.get('reason', 'N/A')}")

        # Step 7: Generate signals
        logger.info("Step 7: Generating ensemble signals...")
        models = [
            RSIMeanReversion(),
            MACDTrend(),
            BollingerBreakout(),
            XGBoostModel(),
        ]
        ensemble = EnsembleModel(models=models)

        all_signals = []
        for token in tokens:
            if token not in feature_data or feature_data[token] is None:
                continue
            df = feature_data[token]
            if len(df) < 50:  # Need enough data
                continue
            # Get tradingsymbol from DB
            conn = get_connection()
            row = conn.execute("SELECT tradingsymbol FROM instruments WHERE instrument_token=?", (token,)).fetchone()
            conn.close()
            if not row:
                continue
            symbol = row[0] if isinstance(row, (tuple, list)) else row["tradingsymbol"]

            signals = ensemble.generate_signals(df, symbol, token)
            for sig in signals:
                journal.log_signal(sig, approved=False, reason="pending_risk_check")
            all_signals.extend(signals)

        logger.info(f"Generated {len(all_signals)} signals")

        # Step 8: Risk filter and place orders
        logger.info("Step 8: Applying risk filters and placing orders...")
        portfolio_state = risk_mgr.get_portfolio_state(open_positions, current_capital)
        new_order_count = 0

        # Sort by confidence descending
        all_signals.sort(key=lambda s: s.confidence, reverse=True)

        for signal in all_signals:
            if signal.direction != "BUY":
                continue
            evaluation = risk_mgr.evaluate_signal(signal, open_positions, portfolio_state)
            journal.log_signal(signal, approved=evaluation["approved"], reason=evaluation["reason"])

            if not evaluation["approved"]:
                logger.info(f"Signal rejected: {signal.tradingsymbol} - {evaluation['reason']}")
                continue

            qty = evaluation["quantity"]
            entry_price = signal.entry_price or feature_data[signal.instrument_token]["close"].iloc[-1]
            limit_price = round(entry_price * settings.AMO_LIMIT_BUFFER, 1)

            result = executor.place_amo_buy(signal.tradingsymbol, qty, limit_price, signal.instrument_token)
            if result["status"] != "FAILED":
                new_order_count += 1
                notifier.send_trade_alert("BUY", signal.tradingsymbol, qty, limit_price,
                                          signal.stop_loss, signal.target, is_paper=is_paper)
                # Track as pseudo-position for further risk checks this run
                open_positions.append({
                    "instrument_token": signal.instrument_token,
                    "tradingsymbol": signal.tradingsymbol,
                    "entry_price": limit_price,
                    "quantity": qty,
                })
                portfolio_state = risk_mgr.get_portfolio_state(open_positions, current_capital)

        # Step 9: Update trailing stops
        logger.info("Step 9: Updating trailing stops...")
        # (Trailing stop logic handled in risk_manager.evaluate_exits)

        # Step 10: Take snapshot
        logger.info("Step 10: Taking portfolio snapshot...")
        tracker.take_snapshot()

        # Step 11: Send daily summary
        logger.info("Step 11: Sending daily summary...")
        summary = {
            "date": str(today),
            "capital": current_capital,
            "invested": portfolio_state.get("total_invested", 0),
            "cash": portfolio_state.get("cash", current_capital),
            "unrealized_pnl": portfolio_state.get("unrealized_pnl", 0),
            "realized_pnl_today": 0,  # Calculated from today's exits
            "num_positions": len(open_positions),
            "drawdown_pct": portfolio_state.get("drawdown_pct", 0),
            "signals_generated": len(all_signals),
            "new_orders": new_order_count,
            "exits": exit_count,
        }
        notifier.send_daily_summary(summary, is_paper=is_paper)
        journal.log_system_event("INFO", "daily_run", f"Daily run completed. Signals={len(all_signals)}, Orders={new_order_count}, Exits={exit_count}")
        logger.info("Daily run completed successfully!")

    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logger.critical(f"Daily run failed: {error_msg}")
        notifier.send_error(error_msg, module="daily_run")
        journal.log_system_event("CRITICAL", "daily_run", error_msg)
        sys.exit(1)

if __name__ == "__main__":
    main()
