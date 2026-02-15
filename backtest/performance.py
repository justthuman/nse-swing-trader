"""Performance metrics and reporting for back-test results.

Calculates standard risk-adjusted return metrics and produces human-readable
reports.  Optionally uses *quantstats* for rich HTML output when available.
"""
import numpy as np
import pandas as pd
import logging
from typing import Optional

from backtest.engine import BacktestResult

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------- #
# Core metrics
# ---------------------------------------------------------------------- #
def calculate_metrics(
    equity_curve: pd.Series,
    trades: pd.DataFrame,
    risk_free_rate: float = 0.06,
) -> dict:
    """Compute a comprehensive set of performance metrics.

    Parameters
    ----------
    equity_curve : pd.Series
        Daily portfolio equity indexed by date.
    trades : pd.DataFrame
        Completed trades with at least a ``pnl`` and ``days_held`` column.
    risk_free_rate : float
        Annualized risk-free rate (default 6 % for Indian markets).

    Returns
    -------
    dict  Metric name -> value.
    """
    metrics: dict = {}

    # ---- Return metrics ------------------------------------------------ #
    if len(equity_curve) < 2:
        metrics.update(
            total_return=0.0, annualized_return=0.0,
            sharpe_ratio=0.0, sortino_ratio=0.0,
            max_drawdown=0.0, max_drawdown_duration=0,
        )
    else:
        initial = equity_curve.iloc[0]
        final = equity_curve.iloc[-1]
        total_return = (final - initial) / initial
        trading_days = len(equity_curve)

        annualized_return = (
            (1 + total_return) ** (TRADING_DAYS_PER_YEAR / trading_days) - 1
        )

        # Daily returns
        daily_returns = equity_curve.pct_change().dropna()
        ann_vol = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

        # Sharpe
        sharpe = (
            (annualized_return - risk_free_rate) / ann_vol
            if ann_vol > 0 else 0.0
        )

        # Sortino (downside deviation)
        downside = daily_returns[daily_returns < 0]
        downside_std = downside.std() * np.sqrt(TRADING_DAYS_PER_YEAR) if len(downside) > 0 else 0.0
        sortino = (
            (annualized_return - risk_free_rate) / downside_std
            if downside_std > 0 else 0.0
        )

        # Drawdown
        cummax = equity_curve.cummax()
        drawdown = (equity_curve - cummax) / cummax
        max_drawdown = drawdown.min()  # most negative

        # Drawdown duration (longest streak below previous peak)
        is_dd = drawdown < 0
        dd_groups = (~is_dd).cumsum()
        if is_dd.any():
            dd_durations = is_dd.groupby(dd_groups).sum()
            max_drawdown_duration = int(dd_durations.max())
        else:
            max_drawdown_duration = 0

        metrics.update(
            total_return=total_return,
            annualized_return=annualized_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_drawdown,
            max_drawdown_duration=max_drawdown_duration,
        )

    # ---- Trade metrics ------------------------------------------------- #
    num_trades = len(trades)
    metrics["num_trades"] = num_trades

    if num_trades == 0:
        metrics.update(
            win_rate=0.0, profit_factor=0.0,
            avg_win=0.0, avg_loss=0.0,
            avg_holding_days=0.0, expectancy=0.0,
        )
    else:
        pnl = trades["pnl"]
        winners = pnl[pnl > 0]
        losers = pnl[pnl < 0]

        win_rate = len(winners) / num_trades
        gross_profit = winners.sum() if len(winners) > 0 else 0.0
        gross_loss = abs(losers.sum()) if len(losers) > 0 else 0.0

        profit_factor = (
            gross_profit / gross_loss if gross_loss > 0 else float("inf")
        )

        avg_win = winners.mean() if len(winners) > 0 else 0.0
        avg_loss = losers.mean() if len(losers) > 0 else 0.0  # negative value

        avg_holding_days = (
            trades["days_held"].mean() if "days_held" in trades.columns else 0.0
        )

        expectancy = avg_win * win_rate + avg_loss * (1 - win_rate)

        metrics.update(
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            avg_holding_days=avg_holding_days,
            expectancy=expectancy,
        )

    return metrics


# ---------------------------------------------------------------------- #
# Report generation
# ---------------------------------------------------------------------- #
def generate_report(
    result: BacktestResult,
    benchmark: Optional[pd.Series] = None,
    output_path: Optional[str] = None,
) -> str:
    """Produce a human-readable text report and optionally an HTML report.

    Parameters
    ----------
    result : BacktestResult
        Output from ``BacktestEngine.run``.
    benchmark : pd.Series, optional
        Benchmark equity curve (e.g. Nifty 50) for relative comparison.
    output_path : str, optional
        If provided, attempt to generate an HTML report via *quantstats*.

    Returns
    -------
    str  Formatted text summary.
    """
    metrics = calculate_metrics(result.equity_curve, result.trades)

    lines = [
        "=" * 60,
        "  BACKTEST PERFORMANCE REPORT",
        "=" * 60,
        "",
        f"  Initial capital     : {result.initial_capital:>12,.2f}",
        f"  Final capital       : {result.final_capital:>12,.2f}",
        f"  Total return        : {metrics['total_return']:>12.2%}",
        f"  Annualized return   : {metrics['annualized_return']:>12.2%}",
        "",
        "  --- Risk Metrics ---",
        f"  Sharpe ratio        : {metrics['sharpe_ratio']:>12.2f}",
        f"  Sortino ratio       : {metrics['sortino_ratio']:>12.2f}",
        f"  Max drawdown        : {metrics['max_drawdown']:>12.2%}",
        f"  Max DD duration     : {metrics['max_drawdown_duration']:>12d} days",
        "",
        "  --- Trade Metrics ---",
        f"  Number of trades    : {metrics['num_trades']:>12d}",
        f"  Win rate            : {metrics['win_rate']:>12.2%}",
        f"  Profit factor       : {metrics['profit_factor']:>12.2f}",
        f"  Avg winning trade   : {metrics['avg_win']:>12,.2f}",
        f"  Avg losing trade    : {metrics['avg_loss']:>12,.2f}",
        f"  Avg holding days    : {metrics['avg_holding_days']:>12.1f}",
        f"  Expectancy          : {metrics['expectancy']:>12,.2f}",
        "",
        f"  Open positions      : {len(result.open_positions):>12d}",
        "=" * 60,
    ]

    # Benchmark comparison (if available).
    if benchmark is not None and len(benchmark) >= 2:
        bench_ret = (benchmark.iloc[-1] - benchmark.iloc[0]) / benchmark.iloc[0]
        alpha = metrics["total_return"] - bench_ret
        lines.insert(-1, "")
        lines.insert(-1, "  --- Benchmark ---")
        lines.insert(-1, f"  Benchmark return    : {bench_ret:>12.2%}")
        lines.insert(-1, f"  Alpha               : {alpha:>12.2%}")

    report_text = "\n".join(lines)

    # HTML report via quantstats (optional dependency).
    if output_path:
        try:
            import quantstats as qs

            daily_returns = result.equity_curve.pct_change().dropna()
            daily_returns.index = pd.to_datetime(daily_returns.index)

            bench_returns = None
            if benchmark is not None and len(benchmark) >= 2:
                bench_returns = benchmark.pct_change().dropna()
                bench_returns.index = pd.to_datetime(bench_returns.index)

            qs.reports.html(
                daily_returns,
                benchmark=bench_returns,
                output=output_path,
                title="NSE Swing Trader Backtest",
            )
            logger.info("HTML report saved to %s", output_path)
        except ImportError:
            logger.warning(
                "quantstats is not installed; skipping HTML report. "
                "Install with: pip install quantstats"
            )
        except Exception:
            logger.warning("Failed to generate HTML report", exc_info=True)

    return report_text


# ---------------------------------------------------------------------- #
# Model comparison
# ---------------------------------------------------------------------- #
def compare_models(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Compare metrics across multiple models side by side.

    Parameters
    ----------
    results : dict[str, BacktestResult]
        Mapping of model name to its ``BacktestResult``.

    Returns
    -------
    pd.DataFrame  Rows = metric names, columns = model names.
    """
    records: dict[str, dict] = {}
    for name, res in results.items():
        metrics = calculate_metrics(res.equity_curve, res.trades)
        records[name] = metrics

    df = pd.DataFrame(records)

    # Reorder rows for readability.
    preferred_order = [
        "total_return", "annualized_return", "sharpe_ratio", "sortino_ratio",
        "max_drawdown", "max_drawdown_duration", "num_trades", "win_rate",
        "profit_factor", "avg_win", "avg_loss", "avg_holding_days",
        "expectancy",
    ]
    existing = [m for m in preferred_order if m in df.index]
    extra = [m for m in df.index if m not in preferred_order]
    df = df.loc[existing + extra]

    return df
