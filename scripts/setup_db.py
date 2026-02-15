#!/usr/bin/env python3
"""Initialize the SQLite database with all required tables."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.database import init_db
from config.settings import settings, setup_logging

def main():
    setup_logging()
    print(f"Initializing database at: {settings.DB_PATH}")
    init_db()
    print("Database initialized successfully.")
    print("Tables created: instruments, daily_ohlcv, features, signals, orders, positions, portfolio_snapshots, system_log")

if __name__ == "__main__":
    main()
