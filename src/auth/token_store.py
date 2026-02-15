"""
Token persistence for Kite Connect API.

Stores and retrieves access tokens from a JSON file.
Kite tokens expire daily at 6:00 AM IST, so validation
checks against that boundary.
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# IST is UTC+5:30
IST = timezone(timedelta(hours=5, minutes=30))

# Kite tokens expire at 6:00 AM IST daily
TOKEN_EXPIRY_HOUR = 6
TOKEN_EXPIRY_MINUTE = 0

# Token file path relative to project root
TOKEN_FILE = Path(settings.BASE_DIR) / "data" / "kite_token.json"


def save_token(access_token: str) -> None:
    """Save the access token to a JSON file with current date and timestamp.

    Args:
        access_token: The Kite Connect access token to persist.
    """
    now_ist = datetime.now(IST)

    token_data = {
        "access_token": access_token,
        "token_date": now_ist.strftime("%Y-%m-%d"),
        "timestamp": now_ist.isoformat(),
    }

    # Ensure the data directory exists
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(TOKEN_FILE, "w") as f:
        json.dump(token_data, f, indent=2)

    logger.info("Access token saved successfully for date %s", token_data["token_date"])


def load_token() -> Optional[str]:
    """Load the access token from the JSON file if it is still valid.

    Returns the stored access token if it was saved today and the current
    time is before 6:00 AM IST the next day. Returns None if the token
    file does not exist, is corrupted, or the token has expired.

    Returns:
        The access token string if valid, None otherwise.
    """
    if not is_token_valid():
        return None

    try:
        with open(TOKEN_FILE, "r") as f:
            token_data = json.load(f)
        access_token = token_data.get("access_token")
        if not access_token:
            logger.warning("Token file exists but access_token field is empty")
            return None
        logger.info("Loaded valid access token from cache (date: %s)", token_data.get("token_date"))
        return access_token
    except (json.JSONDecodeError, KeyError) as e:
        logger.error("Failed to read token file: %s", e)
        return None


def is_token_valid() -> bool:
    """Check if the stored token is still valid.

    A token is considered valid if:
    - The token file exists and is readable
    - The token was saved on the current trading date
    - The current time has not passed 6:00 AM IST of the next calendar day

    Kite Connect tokens are issued per trading session and expire at
    6:00 AM IST the following day.

    Returns:
        True if the stored token is still valid, False otherwise.
    """
    if not TOKEN_FILE.exists():
        logger.debug("Token file does not exist at %s", TOKEN_FILE)
        return False

    try:
        with open(TOKEN_FILE, "r") as f:
            token_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error("Failed to read token file for validation: %s", e)
        return False

    token_date_str = token_data.get("token_date")
    if not token_date_str:
        logger.warning("Token file missing token_date field")
        return False

    try:
        token_date = datetime.strptime(token_date_str, "%Y-%m-%d").date()
    except ValueError:
        logger.error("Invalid token_date format: %s", token_date_str)
        return False

    now_ist = datetime.now(IST)

    # The token expires at 6:00 AM IST on the day after it was issued
    expiry_time = datetime(
        year=token_date.year,
        month=token_date.month,
        day=token_date.day,
        hour=TOKEN_EXPIRY_HOUR,
        minute=TOKEN_EXPIRY_MINUTE,
        tzinfo=IST,
    ) + timedelta(days=1)

    if now_ist >= expiry_time:
        logger.info(
            "Token from %s has expired (expiry was %s, current time is %s)",
            token_date_str,
            expiry_time.isoformat(),
            now_ist.isoformat(),
        )
        return False

    logger.debug("Token from %s is still valid (expires at %s)", token_date_str, expiry_time.isoformat())
    return True
