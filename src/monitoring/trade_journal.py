"""
Detailed trade logging and journal analytics for NSE Swing Trader.

Provides structured persistence of signals, orders, and system events,
as well as query helpers for trade history, daily P&L, and model
performance analysis.
"""

import json
import logging
from datetime import datetime, timedelta

import pandas as pd

from src.data.database import get_connection

logger = logging.getLogger(__name__)


class TradeJournal:
    """Record and query trade-related events against the SQLite database."""

    def __init__(self):
        self.conn = get_connection()

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def log_signal(self, signal: dict, approved: bool, reason: str):
        """Persist a model-generated signal to the ``signals`` table.

        Parameters
        ----------
        signal : dict
            Must include at least ``instrument_token``, ``tradingsymbol``,
            ``date``, ``model_name``, ``direction``, and ``confidence``.
            An optional ``features`` dict will be serialised as JSON.
        approved : bool
            Whether the signal was approved for order placement.
        reason : str
            Human-readable explanation (e.g. risk-gate rejection reason).
        """
        features_json = json.dumps(signal.get("features", {}))
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            self.conn.execute(
                """
                INSERT INTO signals
                    (instrument_token, tradingsymbol, date, model_name,
                     direction, confidence, features_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.get("instrument_token"),
                    signal.get("tradingsymbol"),
                    signal.get("date"),
                    signal.get("model_name"),
                    signal.get("direction"),
                    signal.get("confidence"),
                    features_json,
                    now,
                ),
            )
            self.conn.commit()
            logger.info(
                "Signal logged: %s %s %s approved=%s reason=%s",
                signal.get("direction"),
                signal.get("tradingsymbol"),
                signal.get("model_name"),
                approved,
                reason,
            )
        except Exception:
            logger.exception("Failed to log signal")

    def log_order(self, order_details: dict):
        """Insert or update an order in the ``orders`` table.

        If ``order_details`` contains an ``id`` key the existing row is
        updated; otherwise a new row is inserted.

        Parameters
        ----------
        order_details : dict
            Keys should mirror the ``orders`` table columns:
            ``order_id``, ``instrument_token``, ``tradingsymbol``,
            ``order_type``, ``transaction_type``, ``quantity``, ``price``,
            ``trigger_price``, ``status``, ``is_paper``, ``tag``,
            ``placed_at``, ``filled_at``, ``filled_price``, ``notes``.
        """
        try:
            if "id" in order_details and order_details["id"] is not None:
                # Update existing order
                set_clauses = []
                values = []
                for col in (
                    "order_id", "instrument_token", "tradingsymbol",
                    "order_type", "transaction_type", "quantity", "price",
                    "trigger_price", "status", "is_paper", "tag",
                    "placed_at", "filled_at", "filled_price", "notes",
                ):
                    if col in order_details:
                        set_clauses.append(f"{col} = ?")
                        values.append(order_details[col])
                if set_clauses:
                    values.append(order_details["id"])
                    self.conn.execute(
                        f"UPDATE orders SET {', '.join(set_clauses)} WHERE id = ?",
                        values,
                    )
                    self.conn.commit()
                    logger.info("Order updated: id=%s", order_details["id"])
            else:
                # Insert new order
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.conn.execute(
                    """
                    INSERT INTO orders
                        (order_id, instrument_token, tradingsymbol,
                         order_type, transaction_type, quantity, price,
                         trigger_price, status, is_paper, tag,
                         placed_at, filled_at, filled_price, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_details.get("order_id"),
                        order_details.get("instrument_token"),
                        order_details.get("tradingsymbol"),
                        order_details.get("order_type"),
                        order_details.get("transaction_type"),
                        order_details.get("quantity"),
                        order_details.get("price"),
                        order_details.get("trigger_price"),
                        order_details.get("status", "PENDING"),
                        order_details.get("is_paper", 0),
                        order_details.get("tag"),
                        order_details.get("placed_at", now),
                        order_details.get("filled_at"),
                        order_details.get("filled_price"),
                        order_details.get("notes"),
                    ),
                )
                self.conn.commit()
                logger.info(
                    "Order logged: %s %s %s",
                    order_details.get("transaction_type"),
                    order_details.get("tradingsymbol"),
                    order_details.get("status"),
                )
        except Exception:
            logger.exception("Failed to log order")

    def log_system_event(self, level: str, module: str, message: str):
        """Write a row to the ``system_log`` table.

        Parameters
        ----------
        level : str
            Log level string, e.g. ``"INFO"``, ``"ERROR"``.
        module : str
            Originating module or subsystem name.
        message : str
            Free-text description of the event.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            self.conn.execute(
                """
                INSERT INTO system_log (timestamp, level, module, message)
                VALUES (?, ?, ?, ?)
                """,
                (now, level, module, message),
            )
            self.conn.commit()
        except Exception:
            logger.exception("Failed to log system event")

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_trade_history(self, days: int = 30) -> pd.DataFrame:
        """Return closed positions from the last *days* calendar days.

        Columns include entry/exit dates, prices, P&L, holding period,
        and exit reason.
        """
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        query = """
            SELECT
                id,
                instrument_token,
                tradingsymbol,
                entry_date,
                entry_price,
                quantity,
                stop_loss,
                target,
                exit_date,
                exit_price,
                realized_pnl,
                exit_reason,
                is_paper,
                days_held
            FROM positions
            WHERE status = 'CLOSED'
              AND exit_date >= ?
            ORDER BY exit_date DESC
        """
        try:
            df = pd.read_sql_query(query, self.conn, params=(cutoff,))
            return df
        except Exception:
            logger.exception("Failed to query trade history")
            return pd.DataFrame()

    def get_daily_pnl(self, days: int = 30) -> pd.DataFrame:
        """Aggregate realised P&L by exit date for the last *days* days."""
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        query = """
            SELECT
                exit_date          AS date,
                COUNT(*)           AS num_trades,
                SUM(realized_pnl)  AS total_pnl,
                AVG(realized_pnl)  AS avg_pnl,
                MIN(realized_pnl)  AS worst_trade,
                MAX(realized_pnl)  AS best_trade
            FROM positions
            WHERE status = 'CLOSED'
              AND exit_date >= ?
            GROUP BY exit_date
            ORDER BY exit_date
        """
        try:
            df = pd.read_sql_query(query, self.conn, params=(cutoff,))
            return df
        except Exception:
            logger.exception("Failed to query daily P&L")
            return pd.DataFrame()

    def get_model_performance(self) -> pd.DataFrame:
        """Evaluate each model's historical effectiveness.

        Joins ``signals`` with ``positions`` on ``instrument_token`` and
        ``date`` = ``entry_date`` to attribute trades to models, then
        calculates win rate, average P&L, total P&L, and trade count
        per model.
        """
        query = """
            SELECT
                s.model_name,
                COUNT(*)                                        AS num_trades,
                SUM(CASE WHEN p.realized_pnl > 0 THEN 1 ELSE 0 END)
                    * 100.0 / COUNT(*)                          AS win_rate,
                AVG(p.realized_pnl)                             AS avg_pnl,
                SUM(p.realized_pnl)                             AS total_pnl,
                MIN(p.realized_pnl)                             AS worst_trade,
                MAX(p.realized_pnl)                             AS best_trade,
                AVG(p.days_held)                                AS avg_holding_days
            FROM signals s
            INNER JOIN positions p
                ON  s.instrument_token = p.instrument_token
                AND s.date             = p.entry_date
            WHERE p.status = 'CLOSED'
            GROUP BY s.model_name
            ORDER BY total_pnl DESC
        """
        try:
            df = pd.read_sql_query(query, self.conn)
            return df
        except Exception:
            logger.exception("Failed to query model performance")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_journal(self, filepath: str):
        """Export the full trade history to a CSV file.

        Parameters
        ----------
        filepath : str
            Destination path for the CSV (e.g. ``"exports/journal.csv"``).
        """
        try:
            df = self.get_trade_history(days=36500)  # ~100 years = all time
            df.to_csv(filepath, index=False)
            logger.info("Trade journal exported to %s (%d rows)", filepath, len(df))
        except Exception:
            logger.exception("Failed to export trade journal to %s", filepath)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        """Close the underlying database connection."""
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
