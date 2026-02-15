import logging
from datetime import datetime, timezone, timedelta
from config.settings import settings
from src.data.database import get_connection

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))

class OrderManager:
    """Manage order placement via Kite Connect API."""

    def __init__(self, kite):
        """kite: authenticated KiteConnect instance."""
        self.kite = kite
        self.tag = "NSWING"

    def place_amo_buy(self, tradingsymbol: str, quantity: int, limit_price: float,
                       instrument_token: int) -> dict:
        """Place After Market Order (AMO) for buying.
        limit_price should be close * 1.005 (0.5% buffer for fill probability).
        Returns order dict with order_id."""
        try:
            order_id = self.kite.place_order(
                variety="amo",
                exchange="NSE",
                tradingsymbol=tradingsymbol,
                transaction_type="BUY",
                quantity=quantity,
                product="CNC",  # Delivery
                order_type="LIMIT",
                price=round(limit_price, 1),  # NSE tick size 0.05
                tag=self.tag,
            )
            # Save to orders table
            self._save_order(order_id, instrument_token, tradingsymbol, "AMO", "BUY",
                           quantity, limit_price, None, "PLACED")
            logger.info(f"AMO BUY placed: {tradingsymbol} qty={quantity} price={limit_price:.2f} order_id={order_id}")
            return {"order_id": order_id, "status": "PLACED"}
        except Exception as e:
            logger.error(f"Failed to place AMO BUY for {tradingsymbol}: {e}")
            return {"order_id": None, "status": "FAILED", "error": str(e)}

    def place_amo_sell(self, tradingsymbol: str, quantity: int, limit_price: float,
                        instrument_token: int) -> dict:
        """Place AMO sell order. limit_price = close * 0.995 (slight discount for fill)."""
        try:
            order_id = self.kite.place_order(
                variety="amo",
                exchange="NSE",
                tradingsymbol=tradingsymbol,
                transaction_type="SELL",
                quantity=quantity,
                product="CNC",
                order_type="LIMIT",
                price=round(limit_price, 1),
                tag=self.tag,
            )
            self._save_order(order_id, instrument_token, tradingsymbol, "AMO", "SELL",
                           quantity, limit_price, None, "PLACED")
            logger.info(f"AMO SELL placed: {tradingsymbol} qty={quantity} price={limit_price:.2f}")
            return {"order_id": order_id, "status": "PLACED"}
        except Exception as e:
            logger.error(f"Failed to place AMO SELL for {tradingsymbol}: {e}")
            return {"order_id": None, "status": "FAILED", "error": str(e)}

    def place_gtt_stop_loss(self, tradingsymbol: str, quantity: int, trigger_price: float,
                             sell_price: float, instrument_token: int) -> dict:
        """Place GTT (Good Till Triggered) stop-loss order.
        trigger_price: price at which order activates
        sell_price: limit price for the sell order (slightly below trigger)."""
        try:
            gtt_id = self.kite.place_gtt(
                trigger_type=self.kite.GTT_TYPE_SINGLE,
                tradingsymbol=tradingsymbol,
                exchange="NSE",
                trigger_values=[round(trigger_price, 1)],
                last_price=trigger_price * 1.05,  # approximate current price
                orders=[{
                    "transaction_type": "SELL",
                    "quantity": quantity,
                    "product": "CNC",
                    "order_type": "LIMIT",
                    "price": round(sell_price, 1),
                }],
            )
            self._save_order(str(gtt_id), instrument_token, tradingsymbol, "GTT", "SELL",
                           quantity, sell_price, trigger_price, "PLACED")
            logger.info(f"GTT SL placed: {tradingsymbol} trigger={trigger_price:.2f} qty={quantity}")
            return {"gtt_id": gtt_id, "status": "PLACED"}
        except Exception as e:
            logger.error(f"Failed to place GTT for {tradingsymbol}: {e}")
            return {"gtt_id": None, "status": "FAILED", "error": str(e)}

    def place_gtt_oco(self, tradingsymbol: str, quantity: int,
                       stop_trigger: float, stop_price: float,
                       target_trigger: float, target_price: float,
                       instrument_token: int, last_price: float) -> dict:
        """Place GTT OCO (One Cancels Other) with stop-loss and target."""
        try:
            gtt_id = self.kite.place_gtt(
                trigger_type=self.kite.GTT_TYPE_OCO,
                tradingsymbol=tradingsymbol,
                exchange="NSE",
                trigger_values=[round(stop_trigger, 1), round(target_trigger, 1)],
                last_price=round(last_price, 1),
                orders=[
                    {
                        "transaction_type": "SELL",
                        "quantity": quantity,
                        "product": "CNC",
                        "order_type": "LIMIT",
                        "price": round(stop_price, 1),
                    },
                    {
                        "transaction_type": "SELL",
                        "quantity": quantity,
                        "product": "CNC",
                        "order_type": "LIMIT",
                        "price": round(target_price, 1),
                    },
                ],
            )
            self._save_order(str(gtt_id), instrument_token, tradingsymbol, "GTT", "SELL",
                           quantity, target_price, stop_trigger, "PLACED")
            logger.info(f"GTT OCO placed: {tradingsymbol} stop={stop_trigger:.2f} target={target_trigger:.2f}")
            return {"gtt_id": gtt_id, "status": "PLACED"}
        except Exception as e:
            logger.error(f"Failed to place GTT OCO for {tradingsymbol}: {e}")
            return {"gtt_id": None, "status": "FAILED", "error": str(e)}

    def cancel_gtt(self, gtt_id: int) -> bool:
        """Cancel an existing GTT order."""
        try:
            self.kite.delete_gtt(gtt_id)
            logger.info(f"GTT cancelled: {gtt_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel GTT {gtt_id}: {e}")
            return False

    def get_order_status(self, order_id: str) -> dict:
        """Get status of a regular order."""
        try:
            orders = self.kite.orders()
            for order in orders:
                if str(order["order_id"]) == str(order_id):
                    return order
            return {"status": "NOT_FOUND"}
        except Exception as e:
            logger.error(f"Failed to get order status for {order_id}: {e}")
            return {"status": "ERROR", "error": str(e)}

    def get_gtt_orders(self) -> list:
        """Get all active GTT orders."""
        try:
            return self.kite.get_gtts()
        except Exception as e:
            logger.error(f"Failed to get GTT orders: {e}")
            return []

    def _save_order(self, order_id, instrument_token, tradingsymbol, order_type,
                     transaction_type, quantity, price, trigger_price, status):
        """Save order to database."""
        conn = get_connection()
        try:
            now = datetime.now(IST).isoformat()
            conn.execute(
                """INSERT INTO orders (order_id, instrument_token, tradingsymbol, order_type,
                   transaction_type, quantity, price, trigger_price, status, is_paper, tag, placed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (order_id, instrument_token, tradingsymbol, order_type, transaction_type,
                 quantity, price, trigger_price, status, 0, self.tag, now),
            )
            conn.commit()
        finally:
            conn.close()
