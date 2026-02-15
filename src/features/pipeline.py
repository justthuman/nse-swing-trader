"""
Feature computation pipeline for NSE Swing Trader.

Orchestrates the end-to-end flow:
    1. Fetch clean OHLCV data from the database
    2. Compute technical indicators
    3. Compute engineered / derived features
    4. Persist results back to the ``features`` table

Designed to be called both for batch (full universe) and single-stock
operations.
"""

import sqlite3
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from src.features.technical import compute_all_technical
from src.features.engineered import compute_all_engineered

logger = logging.getLogger(__name__)

# IST is UTC+5:30
IST = timezone(timedelta(hours=5, minutes=30))

# Column mapping from DataFrame column names -> features table columns
_DF_TO_DB_COLUMNS = {
    "RSI_14": "rsi_14",
    "MACD": "macd",
    "MACD_signal": "macd_signal",
    "MACD_histogram": "macd_histogram",
    "BB_upper": "bb_upper",
    "BB_middle": "bb_middle",
    "BB_lower": "bb_lower",
    "BB_pctb": "bb_pctb",
    "ATR_14": "atr_14",
    "ADX_14": "adx_14",
    "EMA_9": "ema_9",
    "EMA_21": "ema_21",
    "EMA_50": "ema_50",
    "OBV": "obv",
    "return_1d": "return_1d",
    "return_3d": "return_3d",
    "return_5d": "return_5d",
    "return_10d": "return_10d",
    "volume_ratio": "volume_ratio",
    "volume_spike": "volume_spike",
    "atr_pct": "atr_pct",
    "dist_ema50": "dist_ema50",
    "day_of_week": "day_of_week",
    "obv_change_10": "obv_change_10",
    "rsi_roc": "rsi_roc",
    "macdh_roc": "macdh_roc",
}

# Ordered list of DB feature columns (excluding instrument_token, date, id)
_DB_FEATURE_COLS = list(_DF_TO_DB_COLUMNS.values())


class FeaturePipeline:
    """End-to-end feature computation and persistence.

    Args:
        db_connection: An open ``sqlite3.Connection`` to the project database.
    """

    def __init__(self, db_connection: sqlite3.Connection) -> None:
        self.conn = db_connection

    # ------------------------------------------------------------------
    # Data fetching helpers
    # ------------------------------------------------------------------

    def _fetch_ohlcv(
        self,
        instrument_token: int,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch clean OHLCV data from the ``daily_ohlcv`` table.

        Args:
            instrument_token: Kite instrument token.
            start_date: Inclusive start date string (YYYY-MM-DD).  Defaults
                to fetching all available history (needed for indicator warm-up).
            end_date: Inclusive end date string (YYYY-MM-DD).  Defaults to
                today (IST).

        Returns:
            DataFrame with columns: date, open, high, low, close, volume,
            sorted by date ascending.
        """
        query = (
            "SELECT date, open, high, low, close, volume "
            "FROM daily_ohlcv "
            "WHERE instrument_token = ?"
        )
        params: list = [instrument_token]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date ASC"

        df = pd.read_sql_query(query, self.conn, params=params)
        logger.debug(
            "Fetched %d OHLCV rows for token %d", len(df), instrument_token
        )
        return df

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute_for_stock(
        self,
        instrument_token: int,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Compute the full feature set for a single stock.

        Steps:
            1. Fetch OHLCV data from the database.
            2. Compute all technical indicators.
            3. Compute all engineered / derived features.

        Args:
            instrument_token: Kite instrument token.
            start_date: Inclusive start date (YYYY-MM-DD).
            end_date: Inclusive end date (YYYY-MM-DD).

        Returns:
            DataFrame containing OHLCV + all technical + all engineered
            feature columns, sorted by date ascending.  Rows with NaN
            (warm-up period) are retained so callers can decide how to
            handle them.
        """
        df = self._fetch_ohlcv(instrument_token, start_date, end_date)

        if df.empty:
            logger.warning(
                "No OHLCV data for token %d — returning empty DataFrame",
                instrument_token,
            )
            return df

        # Technical indicators
        df = compute_all_technical(df)

        # Engineered features (requires technical columns to exist)
        df = compute_all_engineered(df)

        logger.debug(
            "Feature computation complete for token %d, shape: %s",
            instrument_token,
            df.shape,
        )
        return df

    def compute_for_universe(
        self,
        instrument_tokens: list[int],
        date: Optional[str] = None,
    ) -> dict[int, pd.DataFrame]:
        """Compute features for a list of stocks.

        Iterates over each token, calling ``compute_for_stock``, and
        logs progress every 20 stocks.

        Args:
            instrument_tokens: List of Kite instrument tokens.
            date: If provided, used as the ``end_date`` parameter so that
                features are computed up to (and including) this date.

        Returns:
            Dict mapping each instrument_token to its feature DataFrame.
        """
        results: dict[int, pd.DataFrame] = {}
        total = len(instrument_tokens)

        logger.info(
            "Starting feature computation for %d stocks", total
        )

        for idx, token in enumerate(instrument_tokens, start=1):
            try:
                results[token] = self.compute_for_stock(
                    instrument_token=token,
                    end_date=date,
                )
            except Exception:
                logger.exception(
                    "Feature computation failed for token %d", token
                )
                results[token] = pd.DataFrame()

            if idx % 20 == 0 or idx == total:
                logger.info(
                    "Feature computation progress: %d / %d stocks",
                    idx,
                    total,
                )

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_features(
        self, instrument_token: int, df: pd.DataFrame
    ) -> int:
        """Persist computed features to the ``features`` table.

        Uses INSERT OR IGNORE so that rows already present (keyed by
        instrument_token + date) are skipped rather than duplicated.

        Args:
            instrument_token: Kite instrument token.
            df: Feature DataFrame (must contain ``date`` column and all
                feature columns produced by the pipeline).

        Returns:
            Number of rows actually inserted.
        """
        if df.empty:
            logger.debug(
                "Empty DataFrame for token %d — nothing to save",
                instrument_token,
            )
            return 0

        # Rename DataFrame columns to match DB column names
        rename_map = {
            df_col: db_col
            for df_col, db_col in _DF_TO_DB_COLUMNS.items()
            if df_col in df.columns
        }
        save_df = df.rename(columns=rename_map)

        # Build the INSERT statement
        db_cols = ["instrument_token", "date"] + _DB_FEATURE_COLS
        placeholders = ", ".join(["?"] * len(db_cols))
        col_names = ", ".join(db_cols)
        insert_sql = (
            f"INSERT OR IGNORE INTO features ({col_names}) "
            f"VALUES ({placeholders})"
        )

        rows_inserted = 0
        cursor = self.conn.cursor()

        for _, row in save_df.iterrows():
            values = [instrument_token, row.get("date")]
            for col in _DB_FEATURE_COLS:
                val = row.get(col)
                # Convert numpy/pandas types to native Python for sqlite3
                if pd.isna(val):
                    values.append(None)
                else:
                    values.append(float(val) if col != "day_of_week" else int(val))

            try:
                cursor.execute(insert_sql, values)
                rows_inserted += cursor.rowcount
            except sqlite3.Error:
                logger.exception(
                    "Failed to insert feature row for token %d, date %s",
                    instrument_token,
                    row.get("date"),
                )

        self.conn.commit()
        logger.info(
            "Saved %d feature rows for token %d (out of %d total rows)",
            rows_inserted,
            instrument_token,
            len(save_df),
        )
        return rows_inserted

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_latest_features(self, instrument_token: int) -> pd.Series:
        """Return the most recent feature row for a stock from the DB.

        Args:
            instrument_token: Kite instrument token.

        Returns:
            A pandas Series with all feature columns for the most recent
            date.  Returns an empty Series if no data exists.
        """
        query = (
            "SELECT * FROM features "
            "WHERE instrument_token = ? "
            "ORDER BY date DESC LIMIT 1"
        )
        df = pd.read_sql_query(query, self.conn, params=[instrument_token])

        if df.empty:
            logger.warning(
                "No features found in DB for token %d", instrument_token
            )
            return pd.Series(dtype="float64")

        return df.iloc[0]

    def get_feature_matrix(
        self,
        instrument_tokens: list[int],
        date: str,
    ) -> pd.DataFrame:
        """Build a cross-sectional feature matrix for a given date.

        Each row represents one stock; columns are the feature values.
        This matrix is used by the ensemble model to score all candidate
        stocks simultaneously.

        Args:
            instrument_tokens: List of Kite instrument tokens.
            date: Target date string (YYYY-MM-DD).

        Returns:
            DataFrame indexed by ``instrument_token`` with one row per
            stock that has features for the requested date.  Stocks
            without data are silently omitted.
        """
        if not instrument_tokens:
            return pd.DataFrame()

        placeholders = ", ".join(["?"] * len(instrument_tokens))
        query = (
            f"SELECT * FROM features "
            f"WHERE instrument_token IN ({placeholders}) "
            f"AND date = ?"
        )
        params = list(instrument_tokens) + [date]

        df = pd.read_sql_query(query, self.conn, params=params)

        if df.empty:
            logger.warning(
                "No feature rows found for date %s across %d tokens",
                date,
                len(instrument_tokens),
            )
            return df

        df = df.set_index("instrument_token")

        logger.info(
            "Built feature matrix for date %s: %d stocks, %d features",
            date,
            len(df),
            len(df.columns),
        )
        return df
