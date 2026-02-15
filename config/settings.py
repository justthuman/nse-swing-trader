"""
Central configuration for NSE Swing Trader.

Reads secrets and tunables from a .env file at the project root,
then exposes them through a singleton Settings instance.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)


# ---------------------------------------------------------------------------
# Settings (singleton)
# ---------------------------------------------------------------------------
class _Settings:
    """Read-once configuration container."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self):
        if self._initialised:
            return
        self._initialised = True
        self._load()

    # -- loaders -----------------------------------------------------------

    def _load(self):
        # ---- Kite Connect credentials ------------------------------------
        self.KITE_API_KEY: str = os.getenv("KITE_API_KEY", "")
        self.KITE_API_SECRET: str = os.getenv("KITE_API_SECRET", "")
        self.KITE_USER_ID: str = os.getenv("KITE_USER_ID", "")
        self.KITE_PASSWORD: str = os.getenv("KITE_PASSWORD", "")
        self.KITE_TOTP_SECRET: str = os.getenv("KITE_TOTP_SECRET", "")

        # ---- Telegram notifications --------------------------------------
        self.TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")

        # ---- Trading mode & capital --------------------------------------
        self.TRADING_MODE: str = os.getenv("TRADING_MODE", "paper")  # paper | live
        self.CAPITAL: float = float(os.getenv("CAPITAL", "10000"))

        # ---- Database & logging ------------------------------------------
        self.DB_PATH: str = os.getenv(
            "DB_PATH",
            str(PROJECT_ROOT / "data" / "nse_swing.db"),
        )
        self.LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

        # ---- Directory paths ---------------------------------------------
        self.PROJECT_ROOT: Path = PROJECT_ROOT
        self.DATA_DIR: Path = PROJECT_ROOT / "data"
        self.LOGS_DIR: Path = PROJECT_ROOT / "logs"
        self.MODELS_DIR: Path = PROJECT_ROOT / "data" / "models"

        # Create directories if they don't exist
        for d in (self.DATA_DIR, self.LOGS_DIR, self.MODELS_DIR):
            d.mkdir(parents=True, exist_ok=True)

        # ---- Risk parameters ---------------------------------------------
        self.MAX_RISK_PER_TRADE: float = 0.02       # 2% of capital per trade
        self.MAX_POSITION_PCT: float = 0.40          # 40% of capital in one stock
        self.MAX_POSITIONS: int = self._max_positions(self.CAPITAL)
        self.DAILY_LOSS_LIMIT: float = 0.03          # 3% daily loss halt
        self.DRAWDOWN_REDUCE: float = 0.05           # 5% drawdown -> reduce size
        self.DRAWDOWN_HALT: float = 0.10             # 10% drawdown -> halt trading
        self.MAX_SECTOR_EXPOSURE: int = 2            # max stocks from same sector

        # ---- Order parameters --------------------------------------------
        self.AMO_LIMIT_BUFFER: float = 1.005         # 0.5% above close for AMO
        self.TRANSACTION_COST_PCT: float = 0.0012    # ~0.12% total brokerage+taxes
        self.TIME_EXIT_DAYS: int = 10                # force-exit after N days

    @staticmethod
    def _max_positions(capital: float) -> int:
        """Scale the max simultaneous positions by available capital."""
        if capital <= 10_000:
            return 2
        if capital <= 50_000:
            return 4
        if capital <= 200_000:
            return 6
        return 8


# Singleton accessor -- import this everywhere.
settings = _Settings()


# ---------------------------------------------------------------------------
# Logging bootstrap
# ---------------------------------------------------------------------------
def setup_logging(name: str = "nse_swing_trader") -> logging.Logger:
    """
    Return a project-wide logger that writes to both console and a rotating
    log file under ``logs/``.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured (e.g. module imported twice).
        return logger

    logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler (rotating)
    from logging.handlers import RotatingFileHandler

    log_file = settings.LOGS_DIR / f"{name}.log"
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
