"""Walk-forward analysis with purged cross-validation.

Implements rolling train/test splits with a purge gap to avoid look-ahead
bias.  Supports both ML models (that require training) and pure TA-based
signal generators (that only need a test pass).
"""
import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, Optional

from backtest.engine import BacktestEngine, BacktestResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Protocols for pluggable models
# ---------------------------------------------------------------------- #
class TrainableModel(Protocol):
    """Any model that can be trained and then used to generate signals."""

    def train(self, ohlcv_data: dict[int, pd.DataFrame],
              feature_data: dict[int, pd.DataFrame],
              start_date: pd.Timestamp,
              end_date: pd.Timestamp) -> None: ...

    def generate_signals(self, ohlcv_data: dict[int, pd.DataFrame],
                         feature_data: dict[int, pd.DataFrame],
                         start_date: pd.Timestamp,
                         end_date: pd.Timestamp) -> pd.DataFrame: ...


class TAModel(Protocol):
    """A technical-analysis model that does not require training."""

    def generate_signals(self, ohlcv_data: dict[int, pd.DataFrame],
                         feature_data: dict[int, pd.DataFrame],
                         start_date: pd.Timestamp,
                         end_date: pd.Timestamp) -> pd.DataFrame: ...


# ---------------------------------------------------------------------- #
# Result containers
# ---------------------------------------------------------------------- #
@dataclass
class SplitResult:
    """Result for a single walk-forward split."""
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    backtest_result: BacktestResult


@dataclass
class WalkForwardResult:
    """Aggregated result across all walk-forward splits."""
    splits: list[SplitResult]
    combined_equity_curve: pd.Series
    combined_trades: pd.DataFrame
    out_of_sample_metrics: dict


# ---------------------------------------------------------------------- #
# Walk-forward analyzer
# ---------------------------------------------------------------------- #
class WalkForwardAnalyzer:
    """Rolling walk-forward back-test with purged gap.

    Parameters
    ----------
    train_days : int
        Number of trading days in each training window (~504 = 2 years).
    test_days : int
        Number of trading days in each test window (~126 = 6 months).
    purge_days : int
        Gap between training end and test start to prevent leakage.
    """

    def __init__(
        self,
        train_days: int = 504,
        test_days: int = 126,
        purge_days: int = 10,
    ):
        self.train_days = train_days
        self.test_days = test_days
        self.purge_days = purge_days

    # ------------------------------------------------------------------ #
    # Split generation
    # ------------------------------------------------------------------ #
    def generate_splits(
        self, dates: pd.DatetimeIndex
    ) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """Generate (train_start, train_end, test_start, test_end) tuples.

        The window rolls forward by *test_days* each iteration, with a
        *purge_days* gap inserted between the training and test sets.
        """
        dates = dates.sort_values()
        n = len(dates)
        splits: list[tuple] = []

        cursor = 0
        while True:
            train_start_idx = cursor
            train_end_idx = cursor + self.train_days - 1

            test_start_idx = train_end_idx + 1 + self.purge_days
            test_end_idx = test_start_idx + self.test_days - 1

            if test_end_idx >= n:
                # Not enough data for a full test window; stop.
                break

            splits.append((
                dates[train_start_idx],
                dates[train_end_idx],
                dates[test_start_idx],
                dates[test_end_idx],
            ))

            # Roll forward by test_days.
            cursor += self.test_days

        logger.info(
            "Generated %d walk-forward splits from %s to %s",
            len(splits),
            dates[0].date(),
            dates[-1].date(),
        )
        return splits

    # ------------------------------------------------------------------ #
    # Run with trainable (ML) model
    # ------------------------------------------------------------------ #
    def run(
        self,
        model: Any,
        ohlcv_data: dict[int, pd.DataFrame],
        feature_data: dict[int, pd.DataFrame],
        engine: BacktestEngine,
    ) -> WalkForwardResult:
        """Execute walk-forward analysis with a trainable model.

        For each split the model is trained on the training window, then
        signals are generated on the test window and fed to the backtest
        engine.
        """
        dates = self._collect_dates(ohlcv_data)
        splits = self.generate_splits(dates)

        if not splits:
            raise ValueError(
                "Not enough data to create even one walk-forward split. "
                f"Need at least {self.train_days + self.purge_days + self.test_days} "
                "trading days."
            )

        split_results: list[SplitResult] = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(splits):
            logger.info(
                "Split %d/%d  train=[%s, %s]  test=[%s, %s]",
                i + 1, len(splits),
                train_start.date(), train_end.date(),
                test_start.date(), test_end.date(),
            )

            # 1. Train on training window.
            model.train(ohlcv_data, feature_data, train_start, train_end)

            # 2. Generate signals on test window.
            signals = model.generate_signals(
                ohlcv_data, feature_data, test_start, test_end
            )

            # 3. Filter OHLCV data to test window (with some look-ahead for
            #    exits that may occur after test_end).
            test_ohlcv = self._slice_ohlcv(ohlcv_data, test_start, test_end)

            # 4. Backtest.
            result = engine.run(signals, test_ohlcv)

            split_results.append(SplitResult(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                backtest_result=result,
            ))

        return self._aggregate(split_results)

    # ------------------------------------------------------------------ #
    # Run with TA (non-trainable) model
    # ------------------------------------------------------------------ #
    def run_for_ta_model(
        self,
        model: Any,
        ohlcv_data: dict[int, pd.DataFrame],
        feature_data: dict[int, pd.DataFrame],
        engine: BacktestEngine,
    ) -> WalkForwardResult:
        """Walk-forward for TA models that do not require training.

        Uses the same split structure for consistency and fair comparison
        with ML models, but skips the training step.
        """
        dates = self._collect_dates(ohlcv_data)
        splits = self.generate_splits(dates)

        if not splits:
            raise ValueError(
                "Not enough data to create even one walk-forward split. "
                f"Need at least {self.train_days + self.purge_days + self.test_days} "
                "trading days."
            )

        split_results: list[SplitResult] = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(splits):
            logger.info(
                "Split %d/%d  test=[%s, %s]  (TA model, no training)",
                i + 1, len(splits),
                test_start.date(), test_end.date(),
            )

            # Generate signals on test window only.
            signals = model.generate_signals(
                ohlcv_data, feature_data, test_start, test_end
            )

            test_ohlcv = self._slice_ohlcv(ohlcv_data, test_start, test_end)
            result = engine.run(signals, test_ohlcv)

            split_results.append(SplitResult(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                backtest_result=result,
            ))

        return self._aggregate(split_results)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _collect_dates(ohlcv_data: dict[int, pd.DataFrame]) -> pd.DatetimeIndex:
        """Union of all dates across instruments, sorted."""
        all_dates: set[pd.Timestamp] = set()
        for df in ohlcv_data.values():
            all_dates.update(df.index)
        return pd.DatetimeIndex(sorted(all_dates))

    @staticmethod
    def _slice_ohlcv(
        ohlcv_data: dict[int, pd.DataFrame],
        start: pd.Timestamp,
        end: pd.Timestamp,
        extra_days: int = 15,
    ) -> dict[int, pd.DataFrame]:
        """Slice OHLCV data to [start, end + extra_days] for exit look-ahead."""
        sliced: dict[int, pd.DataFrame] = {}
        for token, df in ohlcv_data.items():
            mask = (df.index >= start) & (
                df.index <= end + pd.Timedelta(days=extra_days)
            )
            subset = df.loc[mask]
            if not subset.empty:
                sliced[token] = subset
        return sliced

    @staticmethod
    def _aggregate(split_results: list[SplitResult]) -> WalkForwardResult:
        """Combine per-split results into a single WalkForwardResult."""
        from backtest.performance import calculate_metrics

        # Concatenate equity curves (re-base each split to continue from
        # where the previous one ended).
        equity_parts: list[pd.Series] = []
        offset = 0.0
        for sr in split_results:
            curve = sr.backtest_result.equity_curve.copy()
            if len(curve) > 0:
                if equity_parts:
                    # Shift so the start of this split matches end of previous.
                    offset = equity_parts[-1].iloc[-1] - curve.iloc[0]
                curve = curve + offset
                equity_parts.append(curve)

        combined_equity = (
            pd.concat(equity_parts) if equity_parts
            else pd.Series(dtype=float)
        )
        # Remove duplicate indices (overlap at boundaries).
        combined_equity = combined_equity[~combined_equity.index.duplicated(keep="last")]

        # Concatenate trades.
        trade_frames = [
            sr.backtest_result.trades for sr in split_results
            if len(sr.backtest_result.trades) > 0
        ]
        combined_trades = (
            pd.concat(trade_frames, ignore_index=True) if trade_frames
            else pd.DataFrame()
        )

        # Calculate out-of-sample metrics on combined results.
        try:
            oos_metrics = calculate_metrics(combined_equity, combined_trades)
        except Exception:
            logger.warning("Could not compute OOS metrics", exc_info=True)
            oos_metrics = {}

        return WalkForwardResult(
            splits=split_results,
            combined_equity_curve=combined_equity,
            combined_trades=combined_trades,
            out_of_sample_metrics=oos_metrics,
        )
