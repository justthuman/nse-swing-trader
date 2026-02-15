"""
Paper (simulated) order execution engine.

Drop-in replacement for OrderManager that records all orders to the
database with ``is_paper=1`` and simulates fills against supplied OHLCV
data.  No broker connection is required.
"""

import logging
import uuid
from datetime import datetime, timezone, timedelta

from src.data.database import get_connection

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))


class PaperTrader:
    """Simulated execution engine -- same public interface as OrderManager."""

    def __init__(self):
        self.tag = "NSWING"
        # Configurable slippage applied when simulating GTT SL fills
        self.slippage_pct = 0.002  # 0.2%

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _now_ist() -> str:
        return datetime.now(IST).isoformat()

    @staticmethod
    def _fake_order_id() -> str:
        """Generate a unique paper order id."""
        return f"PAPER-{uuid.uuid4().hex[:12].upper()}"

    def _save_order(self, order_id, instrument_token, tradingsymbol,
                    order_type, transaction_type, quantity, price,
                    trigger_price, status):
        """Persist a paper order to the database."""
        conn = get_connection()
        try:
            now = self._now_ist()
            conn.execute(
                """INSERT INTO orders
                   (order_id, instrument_token, tradingsymbol, order_type,
                    transaction_type, quantity, price, trigger_price,
                    status, is_paper, tag, placed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (order_id, instrument_token, tradingsymbol, order_type,
                 transaction_type, quantity, price, trigger_price,
                 status, 1, self.tag, now),
            )
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Public order-placement interface (mirrors OrderManager)
    # ------------------------------------------------------------------

    def place_amo_buy(self, tradingsymbol: str, quantity: int,
                      limit_price: float, instrument_token: int) -> dict:
        """Record a simulated AMO BUY order."""
        order_id = self._fake_order_id()
        self._save_order(order_id, instrument_token, tradingsymbol,
                         "AMO", "BUY", quantity, limit_price, None, "PENDING")
        logger.info(
            "[PAPER] AMO BUY placed: %s qty=%d limit=%.2f id=%s",
            tradingsymbol, quantity, limit_price, order_id,
        )
        return {"order_id": order_id, "status": "PENDING"}

    def place_amo_sell(self, tradingsymbol: str, quantity: int,
                       limit_price: float, instrument_token: int) -> dict:
        """Record a simulated AMO SELL order."""
        order_id = self._fake_order_id()
        self._save_order(order_id, instrument_token, tradingsymbol,
                         "AMO", "SELL", quantity, limit_price, None, "PENDING")
        logger.info(
            "[PAPER] AMO SELL placed: %s qty=%d limit=%.2f id=%s",
            tradingsymbol, quantity, limit_price, order_id,
        )
        return {"order_id": order_id, "status": "PENDING"}

    def place_gtt_stop_loss(self, tradingsymbol: str, quantity: int,
                             trigger_price: float, sell_price: float,
                             instrument_token: int) -> dict:
        """Record a simulated GTT stop-loss order."""
        gtt_id = self._fake_order_id()
        self._save_order(gtt_id, instrument_token, tradingsymbol,
                         "GTT", "SELL", quantity, sell_price,
                         trigger_price, "ACTIVE")
        logger.info(
            "[PAPER] GTT SL placed: %s trigger=%.2f sell=%.2f id=%s",
            tradingsymbol, trigger_price, sell_price, gtt_id,
        )
        return {"gtt_id": gtt_id, "status": "ACTIVE"}

    def place_gtt_oco(self, tradingsymbol: str, quantity: int,
                       stop_trigger: float, stop_price: float,
                       target_trigger: float, target_price: float,
                       instrument_token: int, last_price: float) -> dict:
        """Record a simulated GTT OCO order (stop + target).

        Two separate DB rows are created so that ``simulate_fills`` can
        independently check each leg.
        """
        gtt_id_sl = self._fake_order_id()
        gtt_id_tgt = self._fake_order_id()

        # Stop-loss leg
        self._save_order(gtt_id_sl, instrument_token, tradingsymbol,
                         "GTT", "SELL", quantity, stop_price,
                         stop_trigger, "ACTIVE")
        # Target leg
        self._save_order(gtt_id_tgt, instrument_token, tradingsymbol,
                         "GTT", "SELL", quantity, target_price,
                         target_trigger, "ACTIVE")

        logger.info(
            "[PAPER] GTT OCO placed: %s stop=%.2f target=%.2f sl_id=%s tgt_id=%s",
            tradingsymbol, stop_trigger, target_trigger, gtt_id_sl, gtt_id_tgt,
        )
        return {"gtt_id": gtt_id_sl, "gtt_id_target": gtt_id_tgt, "status": "ACTIVE"}

    def cancel_gtt(self, gtt_id: str) -> bool:
        """Mark a paper GTT order as cancelled in the database."""
        conn = get_connection()
        try:
            cursor = conn.execute(
                "UPDATE orders SET status = 'CANCELLED' WHERE order_id = ? AND is_paper = 1",
                (gtt_id,),
            )
            conn.commit()
            if cursor.rowcount > 0:
                logger.info("[PAPER] GTT cancelled: %s", gtt_id)
                return True
            logger.warning("[PAPER] GTT not found for cancellation: %s", gtt_id)
            return False
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Fill simulation
    # ------------------------------------------------------------------

    def simulate_fills(self, ohlcv_today: dict) -> list[dict]:
        """Simulate order fills against today's OHLCV bar.

        Args:
            ohlcv_today: dict keyed by instrument_token, each value a dict
                with keys ``open``, ``high``, ``low``, ``close``.
                Example::

                    {
                        12345: {"open": 100.0, "high": 105.0,
                                "low": 98.0, "close": 103.0},
                        ...
                    }

        Fill logic:
            * Pending AMO BUY  -- fills at ``open`` if open <= limit_price.
            * Pending AMO SELL -- fills at ``open`` if open >= limit_price.
            * Active GTT SL    -- triggers if ``low`` <= trigger_price;
              fill at trigger - slippage.
            * Active GTT target -- triggers if ``high`` >= trigger_price;
              fill at trigger_price.

        Returns:
            List of fill dicts (order_id, tradingsymbol, fill_price, type).
        """
        conn = get_connection()
        fills: list[dict] = []
        now = self._now_ist()

        try:
            # ---- AMO orders (PENDING) ------------------------------------
            pending = conn.execute(
                """SELECT * FROM orders
                   WHERE is_paper = 1 AND status = 'PENDING'
                         AND order_type = 'AMO'"""
            ).fetchall()

            for order in pending:
                token = order["instrument_token"]
                bar = ohlcv_today.get(token)
                if bar is None:
                    continue

                oid = order["order_id"]
                symbol = order["tradingsymbol"]
                limit_price = order["price"]
                qty = order["quantity"]
                txn = order["transaction_type"]

                filled = False
                fill_price = 0.0

                if txn == "BUY" and bar["open"] <= limit_price:
                    fill_price = bar["open"]
                    filled = True
                elif txn == "SELL" and bar["open"] >= limit_price:
                    fill_price = bar["open"]
                    filled = True

                if filled:
                    conn.execute(
                        """UPDATE orders SET status = 'COMPLETE',
                           filled_at = ?, filled_price = ?
                           WHERE order_id = ?""",
                        (now, fill_price, oid),
                    )

                    if txn == "BUY":
                        conn.execute(
                            """INSERT INTO positions
                               (instrument_token, tradingsymbol, entry_date,
                                entry_price, quantity, current_price,
                                unrealized_pnl, status, is_paper)
                               VALUES (?, ?, ?, ?, ?, ?, 0, 'OPEN', 1)""",
                            (token, symbol, now, fill_price, qty, fill_price),
                        )
                    elif txn == "SELL":
                        self._close_paper_position(conn, symbol, fill_price,
                                                   "AMO_SELL_FILL")

                    fills.append({
                        "order_id": oid,
                        "tradingsymbol": symbol,
                        "transaction_type": txn,
                        "fill_price": fill_price,
                        "type": "AMO",
                    })
                    logger.info(
                        "[PAPER] AMO %s filled: %s @ %.2f",
                        txn, symbol, fill_price,
                    )

            # ---- GTT orders (ACTIVE) -------------------------------------
            active_gtts = conn.execute(
                """SELECT * FROM orders
                   WHERE is_paper = 1 AND status = 'ACTIVE'
                         AND order_type = 'GTT'"""
            ).fetchall()

            # Group GTTs by instrument so we can cancel the other OCO leg
            # once one triggers.
            triggered_tokens: set[int] = set()

            for gtt in active_gtts:
                token = gtt["instrument_token"]
                if token in triggered_tokens:
                    # Other OCO leg already triggered for this instrument
                    continue

                bar = ohlcv_today.get(token)
                if bar is None:
                    continue

                trigger_price = gtt["trigger_price"]
                sell_price = gtt["price"]
                gtt_id = gtt["order_id"]
                symbol = gtt["tradingsymbol"]
                qty = gtt["quantity"]

                filled = False
                fill_price = 0.0
                fill_reason = ""

                # Stop-loss leg: low breaches trigger
                if trigger_price and bar["low"] <= trigger_price:
                    slippage = round(trigger_price * self.slippage_pct, 2)
                    fill_price = round(trigger_price - slippage, 2)
                    filled = True
                    fill_reason = "GTT_STOP_LOSS"

                # Target leg: high reaches trigger
                elif trigger_price and bar["high"] >= trigger_price:
                    fill_price = trigger_price
                    filled = True
                    fill_reason = "GTT_TARGET"

                if filled:
                    conn.execute(
                        """UPDATE orders SET status = 'TRIGGERED',
                           filled_at = ?, filled_price = ?
                           WHERE order_id = ?""",
                        (now, fill_price, gtt_id),
                    )
                    self._close_paper_position(conn, symbol, fill_price, fill_reason)
                    triggered_tokens.add(token)

                    # Cancel sibling OCO legs for the same instrument
                    conn.execute(
                        """UPDATE orders SET status = 'CANCELLED'
                           WHERE instrument_token = ? AND is_paper = 1
                                 AND status = 'ACTIVE' AND order_type = 'GTT'
                                 AND order_id != ?""",
                        (token, gtt_id),
                    )

                    fills.append({
                        "order_id": gtt_id,
                        "tradingsymbol": symbol,
                        "transaction_type": "SELL",
                        "fill_price": fill_price,
                        "type": fill_reason,
                    })
                    logger.info(
                        "[PAPER] %s triggered: %s @ %.2f",
                        fill_reason, symbol, fill_price,
                    )

            conn.commit()
            logger.info("[PAPER] simulate_fills complete: %d fills", len(fills))
            return fills
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Query helpers (mirror OrderManager interface)
    # ------------------------------------------------------------------

    def get_order_status(self, order_id: str) -> dict:
        """Return order details from DB."""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ? AND is_paper = 1",
                (order_id,),
            ).fetchone()
            return dict(row) if row else {"status": "NOT_FOUND"}
        finally:
            conn.close()

    def get_gtt_orders(self) -> list[dict]:
        """Return all active paper GTT orders."""
        conn = get_connection()
        try:
            rows = conn.execute(
                """SELECT * FROM orders
                   WHERE is_paper = 1 AND order_type = 'GTT'
                         AND status = 'ACTIVE'"""
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _close_paper_position(conn, tradingsymbol: str, exit_price: float,
                               exit_reason: str):
        """Close the most recent open paper position for *tradingsymbol*."""
        row = conn.execute(
            """SELECT * FROM positions
               WHERE tradingsymbol = ? AND status = 'OPEN' AND is_paper = 1
               ORDER BY entry_date DESC LIMIT 1""",
            (tradingsymbol,),
        ).fetchone()
        if row is None:
            logger.warning("[PAPER] No open position for %s to close", tradingsymbol)
            return

        realized_pnl = round(
            (exit_price - row["entry_price"]) * row["quantity"], 2
        )
        now = datetime.now(IST).isoformat()
        conn.execute(
            """UPDATE positions
               SET status = 'CLOSED', exit_date = ?, exit_price = ?,
                   realized_pnl = ?, exit_reason = ?, current_price = ?
               WHERE id = ?""",
            (now, exit_price, realized_pnl, exit_reason, exit_price,
             row["id"]),
        )
        logger.info(
            "[PAPER] Position closed: %s exit=%.2f pnl=%.2f reason=%s",
            tradingsymbol, exit_price, realized_pnl, exit_reason,
        )
