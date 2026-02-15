#!/usr/bin/env python3
"""Backfill historical OHLCV data for all universe stocks."""
import sys
import logging
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings, setup_logging
from src.auth.kite_auth import KiteAuthenticator
from src.data.database import init_db
from src.data.universe import UniverseSelector
from src.data.fetcher import DataFetcher

logger = logging.getLogger(__name__)

def main():
    setup_logging()
    logger.info("Starting historical data backfill...")

    # Initialize
    init_db()
    auth = KiteAuthenticator()
    kite = auth.get_kite()

    # Get universe
    universe = UniverseSelector(kite)
    universe.refresh()
    tokens = universe.get_universe()
    logger.info(f"Universe: {len(tokens)} stocks")

    # Backfill
    fetcher = DataFetcher(kite)
    fetcher.backfill_universe(tokens, years=5)

    logger.info("Backfill complete!")

if __name__ == "__main__":
    main()
