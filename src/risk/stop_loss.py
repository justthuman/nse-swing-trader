"""
ATR-based stop-loss, target, and trailing-stop calculations.

All functions are stateless and operate on individual position data,
making them easy to test and compose inside the RiskManager.
"""

import logging

logger = logging.getLogger(__name__)


def calculate_initial_stop(
    entry_price: float,
    atr: float,
    multiplier: float = 2.0,
) -> float:
    """Return the initial stop-loss price using an ATR envelope.

    The multiplier is adaptive:
      - Volatile regime  (ATR/price > 4%): multiplier bumped to 2.5
      - Calm regime      (ATR/price < 2%): multiplier tightened to 1.5
      - Normal regime    : use supplied *multiplier* (default 2.0)

    Args:
        entry_price: The planned entry / fill price.
        atr: The current Average True Range value.
        multiplier: Base multiplier (overridden by adaptive logic).

    Returns:
        The stop-loss price (always below entry_price for longs).
    """
    if entry_price <= 0:
        logger.warning("entry_price <= 0; returning 0 as stop")
        return 0.0

    atr_pct = atr / entry_price

    if atr_pct > 0.04:
        effective_multiplier = 2.5
        logger.debug(
            "Volatile regime (ATR%%=%.2f%%): multiplier adjusted to 2.5",
            atr_pct * 100,
        )
    elif atr_pct < 0.02:
        effective_multiplier = 1.5
        logger.debug(
            "Calm regime (ATR%%=%.2f%%): multiplier tightened to 1.5",
            atr_pct * 100,
        )
    else:
        effective_multiplier = multiplier
        logger.debug(
            "Normal regime (ATR%%=%.2f%%): multiplier %.1f",
            atr_pct * 100,
            multiplier,
        )

    stop = entry_price - effective_multiplier * atr
    stop = round(stop, 2)

    logger.info(
        "Initial stop: entry=%.2f  ATR=%.2f  mult=%.1f  stop=%.2f",
        entry_price,
        atr,
        effective_multiplier,
        stop,
    )
    return stop


def calculate_target(
    entry_price: float,
    atr: float,
    multiplier: float = 3.0,
) -> float:
    """Return the profit-target price using an ATR envelope.

    Args:
        entry_price: The planned entry / fill price.
        atr: The current Average True Range value.
        multiplier: ATR multiplier for the target (default 3.0).

    Returns:
        The target price (always above entry_price for longs).
    """
    target = entry_price + multiplier * atr
    target = round(target, 2)
    logger.info(
        "Target: entry=%.2f  ATR=%.2f  mult=%.1f  target=%.2f",
        entry_price,
        atr,
        multiplier,
        target,
    )
    return target


def calculate_trailing_stop(
    entry_price: float,
    current_price: float,
    atr: float,
    days_held: int,
    current_stop: float,
) -> float:
    """Return an updated trailing stop, ratcheting up only.

    Rules:
      1. Only begin trailing after the position has been held >= 3 days
         **and** is in profit (current_price > entry_price).
      2. New candidate stop = current_price - 2 * atr.
      3. Never lower the stop: return max(current_stop, candidate).

    Args:
        entry_price: Original fill price.
        current_price: Latest market price.
        atr: Current ATR value.
        days_held: Calendar / trading days the position has been open.
        current_stop: The existing stop-loss price.

    Returns:
        The (possibly updated) stop-loss price.
    """
    in_profit = current_price > entry_price

    if days_held < 3 or not in_profit:
        logger.debug(
            "Trailing stop not active: days_held=%d, in_profit=%s, "
            "keeping current_stop=%.2f",
            days_held,
            in_profit,
            current_stop,
        )
        return current_stop

    new_stop = round(current_price - 2 * atr, 2)
    final_stop = max(current_stop, new_stop)

    if final_stop > current_stop:
        logger.info(
            "Trailing stop ratcheted: %.2f -> %.2f  "
            "(price=%.2f, ATR=%.2f, days=%d)",
            current_stop,
            final_stop,
            current_price,
            atr,
            days_held,
        )
    else:
        logger.debug(
            "Trailing stop unchanged at %.2f  (candidate=%.2f)",
            current_stop,
            new_stop,
        )

    return final_stop


def should_stop_out(current_low: float, stop_loss: float) -> bool:
    """Return True if the candle's low has breached the stop-loss level.

    Args:
        current_low: The low price of the current bar / candle.
        stop_loss: The active stop-loss price.

    Returns:
        True if the position should be stopped out.
    """
    triggered = current_low <= stop_loss
    if triggered:
        logger.info(
            "Stop-loss triggered: low=%.2f <= stop=%.2f",
            current_low,
            stop_loss,
        )
    return triggered
