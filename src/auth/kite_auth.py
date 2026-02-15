"""
Automated Kite Connect authentication.

Handles the full login flow including two-factor authentication
via TOTP, token caching, and session management.
"""

import logging
from urllib.parse import parse_qs, urlparse

import pyotp
import requests
from kiteconnect import KiteConnect

from config.settings import settings
from src.auth.token_store import load_token, save_token

logger = logging.getLogger(__name__)

# Kite API endpoints for login flow
KITE_SESSION_URL = "https://kite.zerodha.com/api/session"
KITE_TWOFA_URL = "https://kite.zerodha.com/api/twofa"


class KiteAuthenticator:
    """Manages Kite Connect authentication with automatic token caching.

    Handles the complete login flow:
    1. Check for a valid cached token
    2. If none exists, perform automated login with password + TOTP
    3. Cache the new token for reuse within the trading session
    """

    def __init__(self) -> None:
        """Initialize the authenticator with credentials from settings."""
        self.api_key: str = settings.KITE_API_KEY
        self.api_secret: str = settings.KITE_API_SECRET
        self.user_id: str = settings.KITE_USER_ID
        self.password: str = settings.KITE_PASSWORD
        self.totp_secret: str = settings.KITE_TOTP_SECRET

    def get_kite(self) -> KiteConnect:
        """Return an authenticated KiteConnect instance.

        First attempts to load a valid cached token. If no valid token
        is available, performs a fresh login to obtain one.

        Returns:
            An authenticated KiteConnect instance ready for API calls.

        Raises:
            Exception: If authentication fails after all attempts.
        """
        # Try to use a cached token first
        cached_token = load_token()
        if cached_token:
            logger.info("Using cached access token")
            kite = KiteConnect(api_key=self.api_key)
            kite.set_access_token(cached_token)
            return kite

        # No valid cached token, perform fresh login
        logger.info("No valid cached token found, performing fresh login")
        return self._login()

    def _login(self) -> KiteConnect:
        """Perform the full Kite Connect login flow.

        Steps:
        1. Create a KiteConnect instance
        2. POST credentials to obtain a session
        3. Generate and submit TOTP for two-factor auth
        4. Extract the request_token from the redirect
        5. Exchange request_token for an access_token
        6. Cache the token and return the authenticated instance

        Returns:
            An authenticated KiteConnect instance.

        Raises:
            requests.RequestException: If any HTTP request fails.
            Exception: If login flow fails at any step.
        """
        kite = KiteConnect(api_key=self.api_key)
        session = requests.Session()

        try:
            # Step 1: Get the login URL (used to determine redirect patterns)
            login_url = kite.login_url()
            logger.debug("Kite login URL: %s", login_url)

            # Step 2: POST user_id and password to session endpoint
            logger.info("Submitting login credentials for user %s", self.user_id)
            login_response = session.post(
                KITE_SESSION_URL,
                data={
                    "user_id": self.user_id,
                    "password": self.password,
                },
            )
            login_response.raise_for_status()
            login_data = login_response.json()

            if login_data.get("status") != "success":
                error_msg = login_data.get("message", "Unknown login error")
                logger.error("Login failed: %s", error_msg)
                raise Exception(f"Kite login failed: {error_msg}")

            request_id = login_data.get("data", {}).get("request_id")
            if not request_id:
                raise Exception("No request_id received from login response")

            logger.info("Login step 1 successful, proceeding to 2FA")

            # Step 3: Generate TOTP
            totp = pyotp.TOTP(self.totp_secret)
            totp_value = totp.now()
            logger.debug("TOTP generated successfully")

            # Step 4: POST TOTP for two-factor authentication
            twofa_response = session.post(
                KITE_TWOFA_URL,
                data={
                    "user_id": self.user_id,
                    "request_id": request_id,
                    "twofa_value": totp_value,
                    "twofa_type": "totp",
                },
            )
            twofa_response.raise_for_status()
            twofa_data = twofa_response.json()

            if twofa_data.get("status") != "success":
                error_msg = twofa_data.get("message", "Unknown 2FA error")
                logger.error("Two-factor authentication failed: %s", error_msg)
                raise Exception(f"Kite 2FA failed: {error_msg}")

            logger.info("Two-factor authentication successful")

            # Step 5: Extract request_token from the redirect URL
            # After 2FA, Kite redirects to the redirect_url with request_token as a query param
            redirect_url = twofa_data.get("data", {}).get("redirect_url", "")
            if not redirect_url:
                # Some flows put the redirect in the response headers or require
                # following the login_url after 2FA
                logger.debug("No redirect_url in 2FA response, attempting login URL redirect")
                redirect_response = session.get(login_url, allow_redirects=False)
                redirect_url = redirect_response.headers.get("Location", "")

            if not redirect_url:
                raise Exception("Could not obtain redirect URL after 2FA")

            parsed_url = urlparse(redirect_url)
            query_params = parse_qs(parsed_url.query)
            request_token = query_params.get("request_token", [None])[0]

            if not request_token:
                raise Exception(
                    f"request_token not found in redirect URL: {redirect_url}"
                )

            logger.info("Successfully extracted request_token from redirect")

            # Step 6: Exchange request_token for access_token
            session_data = kite.generate_session(
                request_token=request_token,
                api_secret=self.api_secret,
            )
            access_token = session_data["access_token"]

            # Step 7: Set the access token and cache it
            kite.set_access_token(access_token)
            save_token(access_token)

            logger.info("Authentication complete. Access token obtained and cached.")
            return kite

        except requests.RequestException as e:
            logger.error("HTTP error during Kite authentication: %s", e)
            raise
        except Exception as e:
            logger.error("Kite authentication failed: %s", e)
            raise
