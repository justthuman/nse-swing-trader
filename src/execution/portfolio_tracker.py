"""
Portfolio position synchronisation and P&L tracking.

Bridges Kite Connect holdings/orders with local database state,
detects AMO fills and GTT triggers, and maintains portfolio snapshots
for drawdown monitoring.
"""

import logging
from datetime import datetime, timezone, timedelta

from config.settings import settings
from src.data.database import get_connection

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))


class PortfolioTracker:
    """Sync broker positions with local DB and track P&L."""

    def __init__(self, kite, db_conn=None):
        """
        Args:
            kite: Authenticated KiteConnect instance.
            db_conn: Optional pre-existing SQLite connection.
                     If *None*, a fresh connection is created per method call.
        """
        self.kite = kite
        self._ext_conn = db_conn

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _conn(self):
        """Return the caller-supplied connection or open a new one."""
        return self._ext_conn or get_connection()

    def _close(self, conn):
        """Close only if *we* opened it."""
        if conn is not self._ext_conn:
            conn.close()

    @staticmethod
    def _now_ist() -> str:
        return datetime.now(IST).isoformat()

    @staticmethod
    def _today_str() -> str:
        return datetime.now(IST).strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # Position synchronisation
    # ------------------------------------------------------------------

    def sync_positions(self) -> list[dict]:
        """Reconcile broker net positions with local DB.

        * Fetches net positions from Kite.
        * For each DB position with status=OPEN, updates current_price
          and unrealized_pnl from the broker snapshot.
        * Detects freshly filled AMO orders and returns them.

        Returns:
            List of dicts for newly filled orders detected during sync.
        """
        conn = self._conn()
        try:
            # Broker positions keyed by tradingsymbol
            net = self.kite.positions().get("net", [])
            broker_map: dict[str, dict] = {}
            for pos in net:
                if pos.get("product") == "CNC" and pos.get("exchange") == "NSE":
                    broker_map[pos["tradingsymbol"]] = pos

            # Open DB positions
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN'"
            ).fetchall()

            newly_filled = self.check_amo_fills()

            for row in rows:
                symbol = row["tradingsymbol"]
                bp = broker_map.get(symbol)
                if bp is None:
                    continue

                current_price = bp.get("last_price", row["current_price"])
                entry_price = row["entry_price"]
                quantity = row["quantity"]
                unrealized = round((current_price - entry_price) * quantity, 2)

                # Calculate days held
                entry_dt = datetime.fromisoformat(row["entry_date"])
                days_held = (datetime.now(IST) - entry_dt).days

                conn.execute(
                    """UPDATE positions
                       SET current_price = ?, unrealized_pnl = ?, days_held = ?
                       WHERE id = ?""",
                    (current_price, unrealized, days_held, row["id"]),
                )

            conn.commit()
            logger.info(
                "Positions synced: %d broker, %d DB open, %d new fills",
                len(broker_map), len(rows), len(newly_filled),
            )
            return newly_filled
        finally:
            self._close(conn)

    # ------------------------------------------------------------------
    # AMO fill detection
    # ------------------------------------------------------------------

    def check_amo_fills(self) -> list[dict]:
        """Detect completed AMO orders placed by this system.

        * Pulls today's orders from Kite.
        * Filters by tag=NSWING and status=COMPLETE.
        * For BUY fills: creates a new OPEN position record.
        * For SELL fills: closes the matching position.

        Returns:
            List of fill dicts (order_id, tradingsymbol, transaction_type,
            quantity, average_price).
        """
        conn = self._conn()
        try:
            orders = self.kite.orders()
            fills: list[dict] = []

            for order in orders:
                if order.get("tag") != "NSWING":
                    continue
                if order.get("status") != "COMPLETE":
                    continue
                if order.get("variety") != "amo":
                    continue

                oid = str(order["order_id"])

                # Skip if already processed
                existing = conn.execute(
                    "SELECT status FROM orders WHERE order_id = ?", (oid,)
                ).fetchone()
                if existing and existing["status"] == "COMPLETE":
                    continue

                avg_price = order.get("average_price", order.get("price", 0))
                qty = order.get("filled_quantity", order.get("quantity", 0))
                symbol = order["tradingsymbol"]
                txn = order["transaction_type"]
                token = order.get("instrument_token", 0)
                now = self._now_ist()

                # Update order record
                conn.execute(
                    """UPDATE orders SET status = 'COMPLETE', filled_at = ?,
                       filled_price = ? WHERE order_id = ?""",
                    (now, avg_price, oid),
                )

                if txn == "BUY":
                    conn.execute(
                        """INSERT INTO positions
                           (instrument_token, tradingsymbol, entry_date, entry_price,
                            quantity, current_price, unrealized_pnl, status, is_paper)
                           VALUES (?, ?, ?, ?, ?, ?, 0, 'OPEN', 0)""",
                        (token, symbol, now, avg_price, qty, avg_price),
                    )
                    logger.info("New position opened: %s qty=%d @ %.2f", symbol, qty, avg_price)

                elif txn == "SELL":
                    self._close_position_by_symbol(conn, symbol, avg_price, "AMO_SELL_FILL")

                fills.append({
                    "order_id": oid,
                    "tradingsymbol": symbol,
                    "transaction_type": txn,
                    "quantity": qty,
                    "average_price": avg_price,
                })

            conn.commit()
            return fills
        finally:
            self._close(conn)

    # ------------------------------------------------------------------
    # GTT trigger detection
    # ------------------------------------------------------------------

    def check_gtt_triggers(self) -> list[dict]:
        """Check for triggered / completed GTT orders.

        Returns:
            List of dicts for each triggered GTT.
        """
        conn = self._conn()
        try:
            gtts = self.kite.get_gtts()
            triggered: list[dict] = []

            for gtt in gtts:
                status = gtt.get("status", "")
                if status not in ("triggered", "completed"):
                    continue

                gtt_id = str(gtt.get("id", ""))

                # Skip if already processed
                existing = conn.execute(
                    "SELECT status FROM orders WHERE order_id = ?", (gtt_id,)
                ).fetchone()
                if existing and existing["status"] == "TRIGGERED":
                    continue

                symbol = gtt.get("condition", {}).get("tradingsymbol", "")
                orders_list = gtt.get("orders", [])
                now = self._now_ist()

                # Update the order record
                conn.execute(
                    """UPDATE orders SET status = 'TRIGGERED', filled_at = ?
                       WHERE order_id = ?""",
                    (now, gtt_id),
                )

                # Determine fill price from the triggered leg
                fill_price = None
                for leg in orders_list:
                    if leg.get("result", {}).get("status") == "completed":
                        fill_price = leg["result"].get("average_price",
                                                        leg.get("price"))
                        break

                if fill_price and symbol:
                    self._close_position_by_symbol(conn, symbol, fill_price, "GTT_TRIGGERED")

                triggered.append({
                    "gtt_id": gtt_id,
                    "tradingsymbol": symbol,
                    "status": status,
                    "fill_price": fill_price,
                })
                logger.info("GTT triggered: %s gtt_id=%s fill=%.2f",
                            symbol, gtt_id, fill_price or 0)

            conn.commit()
            return triggered
        finally:
            self._close(conn)

    # ------------------------------------------------------------------
    # Individual position operations
    # ------------------------------------------------------------------

    def update_position(self, instrument_token: int, current_price: float,
                        current_low: float | None = None):
        """Update a single open position's market data.

        Args:
            instrument_token: The instrument to update.
            current_price: Latest market / close price.
            current_low: Today's low (used for trailing-stop check).
        """
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT * FROM positions
                   WHERE instrument_token = ? AND status = 'OPEN'""",
                (instrument_token,),
            ).fetchone()
            if row is None:
                return

            entry_price = row["entry_price"]
            quantity = row["quantity"]
            unrealized = round((current_price - entry_price) * quantity, 2)

            entry_dt = datetime.fromisoformat(row["entry_date"])
            days_held = (datetime.now(IST) - entry_dt).days

            # Check if trailing stop should be updated
            stop_loss = row["stop_loss"]
            if stop_loss and current_low is not None and days_held >= 3:
                from src.risk.stop_loss import calculate_trailing_stop
                # Fetch ATR from features for this instrument
                atr_row = conn.execute(
                    """SELECT atr_14 FROM features
                       WHERE instrument_token = ?
                       ORDER BY date DESC LIMIT 1""",
                    (instrument_token,),
                ).fetchone()
                if atr_row and atr_row["atr_14"]:
                    new_stop = calculate_trailing_stop(
                        entry_price, current_price, atr_row["atr_14"],
                        days_held, stop_loss,
                    )
                    if new_stop > stop_loss:
                        stop_loss = new_stop
                        logger.info(
                            "Trailing stop updated for token %d: %.2f -> %.2f",
                            instrument_token, row["stop_loss"], new_stop,
                        )

            conn.execute(
                """UPDATE positions
                   SET current_price = ?, unrealized_pnl = ?, days_held = ?,
                       stop_loss = ?
                   WHERE id = ?""",
                (current_price, unrealized, days_held, stop_loss, row["id"]),
            )
            conn.commit()
        finally:
            self._close(conn)

    def get_open_positions(self) -> list[dict]:
        """Return all positions with status=OPEN as a list of dicts."""
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN'"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            self._close(conn)

    def close_position(self, instrument_token: int, exit_price: float,
                       exit_reason: str):
        """Close an open position by instrument_token.

        Args:
            instrument_token: The instrument whose position to close.
            exit_price: The realised exit price.
            exit_reason: Reason string (e.g. 'STOP_LOSS', 'TARGET',
                         'TIME_EXIT', 'MANUAL').
        """
        conn = self._conn()
        try:
            row = conn.execute(
                """SELECT * FROM positions
                   WHERE instrument_token = ? AND status = 'OPEN'""",
                (instrument_token,),
            ).fetchone()
            if row is None:
                logger.warning(
                    "No open position found for token %d to close",
                    instrument_token,
                )
                return

            realized_pnl = round(
                (exit_price - row["entry_price"]) * row["quantity"], 2
            )
            now = self._now_ist()

            conn.execute(
                """UPDATE positions
                   SET status = 'CLOSED', exit_date = ?, exit_price = ?,
                       realized_pnl = ?, exit_reason = ?, current_price = ?
                   WHERE id = ?""",
                (now, exit_price, realized_pnl, exit_reason, exit_price,
                 row["id"]),
            )
            conn.commit()
            logger.info(
                "Position closed: %s exit=%.2f pnl=%.2f reason=%s",
                row["tradingsymbol"], exit_price, realized_pnl, exit_reason,
            )
        finally:
            self._close(conn)

    # ------------------------------------------------------------------
    # Portfolio snapshots
    # ------------------------------------------------------------------

    def take_snapshot(self):
        """Calculate and persist an end-of-day portfolio snapshot.

        Tracks total capital, invested amount, cash, unrealized/realized P&L,
        number of open positions, drawdown from peak, and the peak capital
        watermark.
        """
        conn = self._conn()
        try:
            today = self._today_str()

            # Open positions
            positions = conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN'"
            ).fetchall()

            invested = sum(r["entry_price"] * r["quantity"] for r in positions)
            unrealized = sum(r["unrealized_pnl"] or 0 for r in positions)

            # Cumulative realised P&L from all closed positions
            rpnl_row = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0) AS total FROM positions WHERE status = 'CLOSED'"
            ).fetchone()
            realized_cumulative = rpnl_row["total"]

            total_capital = settings.CAPITAL + realized_cumulative + unrealized
            cash = total_capital - invested

            # Peak capital watermark
            prev = conn.execute(
                "SELECT peak_capital FROM portfolio_snapshots ORDER BY date DESC LIMIT 1"
            ).fetchone()
            prev_peak = prev["peak_capital"] if prev else settings.CAPITAL
            peak_capital = max(prev_peak, total_capital)

            drawdown_pct = round(
                (peak_capital - total_capital) / peak_capital * 100, 2
            ) if peak_capital > 0 else 0.0

            # Upsert snapshot (one per day)
            conn.execute(
                """INSERT INTO portfolio_snapshots
                   (date, total_capital, invested, cash, unrealized_pnl,
                    realized_pnl_cumulative, num_positions, drawdown_pct, peak_capital)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(date) DO UPDATE SET
                       total_capital = excluded.total_capital,
                       invested = excluded.invested,
                       cash = excluded.cash,
                       unrealized_pnl = excluded.unrealized_pnl,
                       realized_pnl_cumulative = excluded.realized_pnl_cumulative,
                       num_positions = excluded.num_positions,
                       drawdown_pct = excluded.drawdown_pct,
                       peak_capital = excluded.peak_capital""",
                (today, round(total_capital, 2), round(invested, 2),
                 round(cash, 2), round(unrealized, 2),
                 round(realized_cumulative, 2), len(positions),
                 drawdown_pct, round(peak_capital, 2)),
            )
            conn.commit()
            logger.info(
                "Snapshot saved: date=%s capital=%.2f invested=%.2f "
                "unrealized=%.2f realized_cum=%.2f dd=%.2f%%",
                today, total_capital, invested, unrealized,
                realized_cumulative, drawdown_pct,
            )
        finally:
            self._close(conn)

    def get_latest_snapshot(self) -> dict | None:
        """Return the most recent portfolio snapshot as a dict, or None."""
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM portfolio_snapshots ORDER BY date DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None
        finally:
            self._close(conn)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _close_position_by_symbol(self, conn, tradingsymbol: str,
                                   exit_price: float, exit_reason: str):
        """Close the open position for *tradingsymbol* using an existing conn."""
        row = conn.execute(
            """SELECT * FROM positions
               WHERE tradingsymbol = ? AND status = 'OPEN'
               ORDER BY entry_date DESC LIMIT 1""",
            (tradingsymbol,),
        ).fetchone()
        if row is None:
            logger.warning("No open position for %s to close", tradingsymbol)
            return

        realized_pnl = round(
            (exit_price - row["entry_price"]) * row["quantity"], 2
        )
        now = self._now_ist()
        conn.execute(
            """UPDATE positions
               SET status = 'CLOSED', exit_date = ?, exit_price = ?,
                   realized_pnl = ?, exit_reason = ?, current_price = ?
               WHERE id = ?""",
            (now, exit_price, realized_pnl, exit_reason, exit_price,
             row["id"]),
        )
        logger.info(
            "Position closed via %s: %s exit=%.2f pnl=%.2f",
            exit_reason, tradingsymbol, exit_price, realized_pnl,
        )
