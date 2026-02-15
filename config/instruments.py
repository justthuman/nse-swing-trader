"""
Stock universe filter constants for NSE Swing Trader.

These thresholds are used when building / refreshing the tradeable
instrument list from the NSE / Kite instruments dump.
"""

# ---------------------------------------------------------------------------
# Price band filters (in INR)
# ---------------------------------------------------------------------------
MIN_PRICE: float = 50       # Ignore penny stocks below Rs 50
MAX_PRICE: float = 5000     # Ignore very high-priced stocks above Rs 5000

# ---------------------------------------------------------------------------
# Liquidity filter
# ---------------------------------------------------------------------------
MIN_TURNOVER: float = 5e7   # Rs 5 crore minimum daily turnover

# ---------------------------------------------------------------------------
# Listing age filter
# ---------------------------------------------------------------------------
MIN_LISTING_DAYS: int = 365  # Stock must be listed for at least 1 year

# ---------------------------------------------------------------------------
# Excluded segments / instrument types
# ---------------------------------------------------------------------------
EXCLUDED_SEGMENTS: set[str] = {
    "INDICES",
    "ETF",
    "MF",          # mutual fund units
    "SGBs",        # sovereign gold bonds
    "SGB",
    "IT",          # InvITs / REITs often tagged this way
    "GS",          # government securities
    "TB",          # treasury bills
}

# ---------------------------------------------------------------------------
# Benchmark index
# ---------------------------------------------------------------------------
NIFTY_200_INDEX: str = "NIFTY 200"

# ---------------------------------------------------------------------------
# Exchange constant
# ---------------------------------------------------------------------------
NSE_EXCHANGE: str = "NSE"
