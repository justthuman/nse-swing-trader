"""Tests for execution engine."""
import pytest

class TestPaperTrader:
    def test_place_amo_buy(self, in_memory_db, monkeypatch):
        from src.execution.paper_trader import PaperTrader
        import src.execution.paper_trader as pt_module
        # Monkeypatch get_connection to return in-memory DB
        monkeypatch.setattr(pt_module, "get_connection", lambda: in_memory_db)

        trader = PaperTrader()
        result = trader.place_amo_buy("INFY", 10, 155.0, 12345)
        assert result["status"] == "PLACED"
        assert result["order_id"] is not None

    def test_place_gtt_stop(self, in_memory_db, monkeypatch):
        from src.execution.paper_trader import PaperTrader
        import src.execution.paper_trader as pt_module
        monkeypatch.setattr(pt_module, "get_connection", lambda: in_memory_db)

        trader = PaperTrader()
        result = trader.place_gtt_stop_loss("INFY", 10, 142.0, 141.5, 12345)
        assert result["status"] == "PLACED"

class TestOrderManager:
    def test_place_amo_buy_calls_kite(self, mock_kite, in_memory_db, monkeypatch):
        from src.execution.order_manager import OrderManager
        import src.execution.order_manager as om_module
        monkeypatch.setattr(om_module, "get_connection", lambda: in_memory_db)

        mgr = OrderManager(mock_kite)
        result = mgr.place_amo_buy("INFY", 10, 155.0, 12345)
        assert result["status"] == "PLACED"
        mock_kite.place_order.assert_called_once()
