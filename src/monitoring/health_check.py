"""
System health checks for NSE Swing Trader.

Validates connectivity, data freshness, disk space, and cron status,
then reports results via Telegram.
"""

import logging
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from config.settings import settings
from src.data.database import get_connection
from src.notifications.telegram import TelegramNotifier

logger = logging.getLogger(__name__)


class HealthChecker:
    """Run system-wide health checks and report via Telegram."""

    def __init__(self, kite=None):
        """
        Parameters
        ----------
        kite : KiteConnect or None
            An optional authenticated KiteConnect instance.  When provided
            the Kite API connectivity check is included.
        """
        self.kite = kite
        self.notifier = TelegramNotifier()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_all(self) -> dict:
        """Run every health check and return a consolidated report.

        Returns
        -------
        dict
            ``{"healthy": bool, "kite_api": str, "database": str,
               "disk_space": str, "data_freshness": str, "cron_logs": str}``
        """
        checks = {}
        overall_healthy = True

        for name, method in [
            ("kite_api", self.check_kite_api),
            ("database", self.check_database),
            ("disk_space", self.check_disk_space),
            ("data_freshness", self.check_data_freshness),
            ("cron_logs", self.check_cron_logs),
        ]:
            try:
                ok, msg = method()
            except Exception as exc:
                ok, msg = False, f"Exception: {exc}"
                logger.exception("Health check '%s' raised an exception", name)

            checks[name] = f"{'OK' if ok else 'FAIL'} - {msg}"
            if not ok:
                overall_healthy = False

        result = {"healthy": overall_healthy, **checks}

        # Report via Telegram
        try:
            self.notifier.send_health_check(result)
        except Exception:
            logger.exception("Failed to send health-check notification")

        return result

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_kite_api(self) -> tuple:
        """Verify Kite API connectivity.

        Returns ``(True, profile_name)`` on success or
        ``(False, error_message)`` on failure.
        """
        if self.kite is None:
            return False, "Kite instance not provided"
        try:
            profile = self.kite.profile()
            user_name = profile.get("user_name", "unknown")
            return True, f"Connected as {user_name}"
        except Exception as exc:
            return False, f"Kite API error: {exc}"

    def check_database(self) -> tuple:
        """Verify the SQLite database is accessible and report its size.

        Returns ``(True, info_string)`` or ``(False, error_message)``.
        """
        try:
            conn = get_connection()
            cursor = conn.execute("SELECT COUNT(*) FROM daily_ohlcv")
            row_count = cursor.fetchone()[0]
            conn.close()

            db_path = Path(settings.DB_PATH)
            if db_path.exists():
                size_mb = db_path.stat().st_size / (1024 * 1024)
                return True, f"{row_count:,} OHLCV rows, DB size {size_mb:.1f} MB"
            else:
                return False, "Database file not found on disk"
        except sqlite3.Error as exc:
            return False, f"Database error: {exc}"
        except Exception as exc:
            return False, f"Unexpected error: {exc}"

    def check_disk_space(self) -> tuple:
        """Check available disk space on the partition hosting the project.

        Warns when free space drops below 500 MB.

        Returns ``(True/False, info_string)``.
        """
        try:
            usage = shutil.disk_usage(str(settings.PROJECT_ROOT))
            free_mb = usage.free / (1024 * 1024)
            total_gb = usage.total / (1024 ** 3)
            free_gb = usage.free / (1024 ** 3)

            if free_mb < 500:
                return False, f"Low disk space: {free_gb:.1f} GB free of {total_gb:.1f} GB"
            return True, f"{free_gb:.1f} GB free of {total_gb:.1f} GB"
        except Exception as exc:
            return False, f"Disk check error: {exc}"

    def check_data_freshness(self) -> tuple:
        """Ensure OHLCV data is no more than 2 trading days old.

        Returns ``(True/False, info_string)``.
        """
        try:
            conn = get_connection()
            cursor = conn.execute(
                "SELECT MAX(date) AS latest_date FROM daily_ohlcv"
            )
            row = cursor.fetchone()
            conn.close()

            if row is None or row["latest_date"] is None:
                return False, "No OHLCV data in database"

            latest_str = row["latest_date"]
            latest_date = datetime.strptime(latest_str, "%Y-%m-%d").date()
            today = datetime.now().date()
            gap_days = (today - latest_date).days

            # Rough trading-day estimate: subtract weekends
            trading_gap = gap_days
            # Walk calendar days and subtract Sat/Sun
            weekend_days = 0
            for offset in range(1, gap_days + 1):
                d = latest_date + timedelta(days=offset)
                if d.weekday() >= 5:  # Saturday=5, Sunday=6
                    weekend_days += 1
            trading_gap = gap_days - weekend_days

            if trading_gap > 2:
                return False, (
                    f"Data stale: latest date {latest_str}, "
                    f"~{trading_gap} trading days behind"
                )
            return True, f"Latest data: {latest_str} (~{trading_gap} trading days ago)"
        except Exception as exc:
            return False, f"Data freshness check error: {exc}"

    def check_cron_logs(self) -> tuple:
        """Check whether the most recent daily_run completed successfully.

        Looks at the ``system_log`` table for the last entry from the
        ``daily_run`` module.

        Returns ``(True/False, info_string)``.
        """
        try:
            conn = get_connection()
            cursor = conn.execute(
                """
                SELECT timestamp, level, message
                FROM system_log
                WHERE module = 'daily_run'
                ORDER BY id DESC
                LIMIT 1
                """
            )
            row = cursor.fetchone()
            conn.close()

            if row is None:
                return False, "No daily_run entries in system_log"

            ts = row["timestamp"]
            level = row["level"]
            message = row["message"]

            # Consider SUCCESS / INFO as healthy; ERROR / CRITICAL as failure
            if level in ("ERROR", "CRITICAL"):
                return False, f"Last daily_run ({ts}): {level} - {message[:100]}"

            # Check if the run was recent (within last 36 hours to allow for
            # weekends / holidays)
            if ts:
                try:
                    run_time = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
                    hours_ago = (datetime.now() - run_time).total_seconds() / 3600
                    if hours_ago > 36:
                        return False, (
                            f"Last daily_run was {hours_ago:.0f}h ago ({ts})"
                        )
                except ValueError:
                    pass  # non-standard timestamp format, skip recency check

            return True, f"Last daily_run ({ts}): {level} - {message[:80]}"
        except Exception as exc:
            return False, f"Cron log check error: {exc}"


# ---------------------------------------------------------------------------
# CLI convenience
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    checker = HealthChecker()
    result = checker.check_all()
    for key, val in result.items():
        print(f"  {key}: {val}")
