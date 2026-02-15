#!/usr/bin/env python3
"""Morning sync: check AMO fills, place GTT stops. Runs 9:30 AM IST."""
import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings, setup_logging
from config.holidays import is_trading_day
from src.auth.kite_auth import KiteAuthenticator
from src.execution.order_manager import OrderManager
from src.execution.paper_trader import PaperTrader
from src.execution.portfolio_tracker import PortfolioTracker
from src.risk.stop_loss import calculate_initial_stop, calculate_target
from src.notifications.telegram import TelegramNotifier
from src.monitoring.trade_journal import TradeJournal
from src.data.database import get_connection

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))

def main():
    setup_logging()
    notifier = TelegramNotifier()
    journal = TradeJournal()
    today = datetime.now(IST).date()

    try:
        if not is_trading_day(today):
            logger.info(f"{today} is not a trading day. Exiting.")
            return

        journal.log_system_event("INFO", "morning_sync", f"Starting morning sync for {today}")

        # Authenticate
        auth = KiteAuthenticator()
        kite = auth.get_kite()

        is_paper = settings.TRADING_MODE == "paper"
        if is_paper:
            executor = PaperTrader()
        else:
            executor = OrderManager(kite)

        tracker = PortfolioTracker(kite)

        # Check AMO fills
        logger.info("Checking AMO fills...")
        fills = tracker.check_amo_fills()

        # For each BUY fill, place GTT stop-loss + target
        for fill in fills:
            if fill.get("transaction_type") == "BUY":
                token = fill["instrument_token"]
                symbol = fill["tradingsymbol"]
                qty = fill["quantity"]
                fill_price = fill.get("filled_price", fill.get("price", 0))

                # Get ATR from features table
                conn = get_connection()
                row = conn.execute(
                    "SELECT atr_14 FROM features WHERE instrument_token=? ORDER BY date DESC LIMIT 1",
                    (token,)
                ).fetchone()
                conn.close()

                atr = row[0] if row else fill_price * 0.03  # fallback 3%

                stop = calculate_initial_stop(fill_price, atr)
                target = calculate_target(fill_price, atr)

                # Place GTT OCO
                result = executor.place_gtt_oco(
                    tradingsymbol=symbol,
                    quantity=qty,
                    stop_trigger=round(stop, 1),
                    stop_price=round(stop * 0.995, 1),  # Slight buffer below trigger
                    target_trigger=round(target, 1),
                    target_price=round(target * 0.995, 1),
                    instrument_token=token,
                    last_price=fill_price,
                )

                # Update position record with stop and target
                conn = get_connection()
                conn.execute(
                    "UPDATE positions SET stop_loss=?, target=? WHERE instrument_token=? AND status='OPEN'",
                    (stop, target, token)
                )
                conn.commit()
                conn.close()

                logger.info(f"GTT placed for {symbol}: stop={stop:.2f}, target={target:.2f}")

        # Check GTT triggers
        logger.info("Checking GTT triggers...")
        gtt_triggers = tracker.check_gtt_triggers()

        # Send morning status
        notifier.send_morning_status(fills, gtt_triggers, is_paper=is_paper)
        journal.log_system_event("INFO", "morning_sync",
            f"Morning sync done. Fills={len(fills)}, GTT triggers={len(gtt_triggers)}")

        logger.info("Morning sync completed!")

    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logger.critical(f"Morning sync failed: {error_msg}")
        notifier.send_error(error_msg, module="morning_sync")
        journal.log_system_event("CRITICAL", "morning_sync", error_msg)
        sys.exit(1)

if __name__ == "__main__":
    main()
