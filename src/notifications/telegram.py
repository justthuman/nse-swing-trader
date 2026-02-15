import logging
import requests
from config.settings import settings

logger = logging.getLogger(__name__)

class TelegramNotifier:
    """Send notifications via Telegram Bot API."""

    BASE_URL = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self):
        self.token = settings.TELEGRAM_BOT_TOKEN
        self.chat_id = settings.TELEGRAM_CHAT_ID
        self.enabled = bool(self.token and self.chat_id)
        if not self.enabled:
            logger.warning("Telegram notifications disabled: missing token or chat_id")

    def send(self, message: str, parse_mode: str = "HTML") -> bool:
        """Send a message. Returns True on success."""
        if not self.enabled:
            logger.debug(f"Telegram disabled, would send: {message[:100]}")
            return False
        try:
            url = self.BASE_URL.format(token=self.token)
            resp = requests.post(url, json={
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": parse_mode,
            }, timeout=10)
            if resp.status_code == 200:
                return True
            else:
                logger.error(f"Telegram send failed: {resp.status_code} {resp.text}")
                return False
        except Exception as e:
            logger.error(f"Telegram send error: {e}")
            return False

    def send_trade_alert(self, action: str, tradingsymbol: str, quantity: int,
                          price: float, stop_loss: float = None, target: float = None,
                          is_paper: bool = False):
        """Send formatted trade alert."""
        prefix = "[PAPER] " if is_paper else ""
        msg = (
            f"{prefix}<b>{action}: {tradingsymbol}</b>\n"
            f"Qty: {quantity} | Price: ₹{price:.2f}\n"
        )
        if stop_loss:
            msg += f"Stop Loss: ₹{stop_loss:.2f}\n"
        if target:
            msg += f"Target: ₹{target:.2f}\n"
        risk_reward = ""
        if stop_loss and target and price:
            risk = abs(price - stop_loss)
            reward = abs(target - price)
            if risk > 0:
                risk_reward = f"R:R = 1:{reward/risk:.1f}"
                msg += risk_reward
        self.send(msg)

    def send_daily_summary(self, summary: dict, is_paper: bool = False):
        """Send end-of-day portfolio summary.
        summary dict: date, capital, invested, cash, unrealized_pnl, realized_pnl_today,
                      num_positions, drawdown_pct, new_orders, exits, signals_generated
        """
        prefix = "[PAPER] " if is_paper else ""
        msg = (
            f"{prefix}<b>📊 Daily Summary - {summary.get('date', 'N/A')}</b>\n\n"
            f"Capital: ₹{summary.get('capital', 0):,.2f}\n"
            f"Invested: ₹{summary.get('invested', 0):,.2f}\n"
            f"Cash: ₹{summary.get('cash', 0):,.2f}\n"
            f"Unrealized P&L: ₹{summary.get('unrealized_pnl', 0):,.2f}\n"
            f"Today's Realized P&L: ₹{summary.get('realized_pnl_today', 0):,.2f}\n"
            f"Open Positions: {summary.get('num_positions', 0)}\n"
            f"Drawdown: {summary.get('drawdown_pct', 0):.1f}%\n\n"
            f"Signals: {summary.get('signals_generated', 0)} | "
            f"New Orders: {summary.get('new_orders', 0)} | "
            f"Exits: {summary.get('exits', 0)}"
        )
        self.send(msg)

    def send_morning_status(self, fills: list, gtt_triggers: list, is_paper: bool = False):
        """Send morning sync status."""
        prefix = "[PAPER] " if is_paper else ""
        msg = f"{prefix}<b>🌅 Morning Sync</b>\n\n"
        if fills:
            msg += "<b>AMO Fills:</b>\n"
            for f in fills:
                msg += f"  {f['transaction_type']} {f['tradingsymbol']} qty={f['quantity']} @ ₹{f.get('filled_price', 'N/A')}\n"
        else:
            msg += "No AMO fills today.\n"
        if gtt_triggers:
            msg += "\n<b>GTT Triggered:</b>\n"
            for g in gtt_triggers:
                msg += f"  {g['tradingsymbol']} @ ₹{g.get('trigger_price', 'N/A')}\n"
        self.send(msg)

    def send_error(self, error_msg: str, module: str = ""):
        """Send critical error alert."""
        msg = (
            f"🚨 <b>ERROR</b> {'in ' + module if module else ''}\n\n"
            f"<code>{error_msg[:500]}</code>"
        )
        self.send(msg)

    def send_health_check(self, status: dict):
        """Send system health status."""
        emoji = "✅" if status.get("healthy") else "❌"
        msg = f"{emoji} <b>Health Check</b>\n\n"
        for key, val in status.items():
            if key != "healthy":
                msg += f"{key}: {val}\n"
        self.send(msg)

    def test(self) -> bool:
        """Send a test message."""
        return self.send("🤖 NSE Swing Trader: System alive and connected!")
