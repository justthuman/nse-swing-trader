"""
NSE trading calendar utilities for NSE Swing Trader.

Provides holiday lists for 2024-2026 and helper functions to determine
whether a given date is a trading day, and to navigate to the next or
previous trading day.
"""

from datetime import date, time, timedelta

# ---------------------------------------------------------------------------
# Market hours
# ---------------------------------------------------------------------------
MARKET_OPEN: time = time(9, 15)
MARKET_CLOSE: time = time(15, 30)
PRE_OPEN: time = time(9, 0)

# ---------------------------------------------------------------------------
# NSE holidays (settlement holidays when equity segment is closed)
# Sources: NSE circulars for each year
# ---------------------------------------------------------------------------

NSE_HOLIDAYS_2024: list[date] = [
    date(2024, 1, 26),   # Republic Day
    date(2024, 3, 8),    # Maha Shivaratri
    date(2024, 3, 25),   # Holi
    date(2024, 3, 29),   # Good Friday
    date(2024, 4, 11),   # Id-Ul-Fitr (Eid)
    date(2024, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2024, 4, 17),   # Ram Navami
    date(2024, 4, 21),   # Mahavir Jayanti
    date(2024, 5, 1),    # Maharashtra Day
    date(2024, 5, 23),   # Buddha Purnima
    date(2024, 6, 17),   # Eid-Ul-Adha (Bakri Eid)
    date(2024, 7, 17),   # Muharram
    date(2024, 8, 15),   # Independence Day
    date(2024, 9, 16),   # Milad-Un-Nabi
    date(2024, 10, 2),   # Mahatma Gandhi Jayanti
    date(2024, 10, 12),  # Dussehra
    date(2024, 11, 1),   # Diwali (Laxmi Puja)
    date(2024, 11, 15),  # Gurunanak Jayanti
    date(2024, 12, 25),  # Christmas
]

NSE_HOLIDAYS_2025: list[date] = [
    date(2025, 2, 26),   # Maha Shivaratri
    date(2025, 3, 14),   # Holi
    date(2025, 3, 31),   # Id-Ul-Fitr (Eid)
    date(2025, 4, 10),   # Mahavir Jayanti
    date(2025, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2025, 4, 18),   # Good Friday
    date(2025, 5, 1),    # Maharashtra Day
    date(2025, 5, 12),   # Buddha Purnima
    date(2025, 6, 7),    # Eid-Ul-Adha (Bakri Eid)
    date(2025, 7, 6),    # Muharram
    date(2025, 8, 15),   # Independence Day
    date(2025, 8, 16),   # Janmashtami
    date(2025, 8, 27),   # Ganesh Chaturthi
    date(2025, 9, 5),    # Milad-Un-Nabi
    date(2025, 10, 2),   # Mahatma Gandhi Jayanti / Dussehra
    date(2025, 10, 20),  # Diwali (Laxmi Puja)
    date(2025, 10, 21),  # Diwali (Balipratipada)
    date(2025, 11, 5),   # Gurunanak Jayanti
    date(2025, 12, 25),  # Christmas
]

NSE_HOLIDAYS_2026: list[date] = [
    date(2026, 1, 26),   # Republic Day
    date(2026, 2, 17),   # Maha Shivaratri
    date(2026, 3, 3),    # Holi
    date(2026, 3, 20),   # Id-Ul-Fitr (Eid)
    date(2026, 3, 30),   # Mahavir Jayanti
    date(2026, 4, 3),    # Good Friday
    date(2026, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2026, 5, 1),    # Maharashtra Day
    date(2026, 5, 2),    # Buddha Purnima
    date(2026, 5, 27),   # Eid-Ul-Adha (Bakri Eid)
    date(2026, 6, 25),   # Muharram
    date(2026, 8, 6),    # Janmashtami
    date(2026, 8, 15),   # Independence Day
    date(2026, 8, 17),   # Ganesh Chaturthi
    date(2026, 8, 25),   # Milad-Un-Nabi
    date(2026, 10, 2),   # Mahatma Gandhi Jayanti
    date(2026, 10, 19),  # Dussehra
    date(2026, 11, 8),   # Diwali (Laxmi Puja)
    date(2026, 11, 24),  # Gurunanak Jayanti
    date(2026, 12, 25),  # Christmas
]

# Combined lookup set for fast membership checks.
_ALL_HOLIDAYS: set[date] = set(
    NSE_HOLIDAYS_2024 + NSE_HOLIDAYS_2025 + NSE_HOLIDAYS_2026
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def is_trading_day(d: date) -> bool:
    """
    Return True if *d* is an NSE trading day (not a weekend and not
    a declared holiday).
    """
    if d.weekday() >= 5:          # Saturday=5, Sunday=6
        return False
    if d in _ALL_HOLIDAYS:
        return False
    return True


def next_trading_day(d: date) -> date:
    """
    Return the first trading day strictly after *d*.
    """
    candidate = d + timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def previous_trading_day(d: date) -> date:
    """
    Return the most recent trading day strictly before *d*.
    """
    candidate = d - timedelta(days=1)
    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate
