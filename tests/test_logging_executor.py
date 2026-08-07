"""Tests for the logging executor wrapper — mock executor, real trade store."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from engine.logging_executor import LoggingOrderExecutor
from engine.order_executor import OrderResult
from engine.trade_store import TradeStore


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test_trades.db"
    s = TradeStore(db_path=db)
    yield s
    s.close()


def _make_order_result(success=True, **overrides):
    defaults = dict(
        retcode=10009 if success else 10016,
        order_ticket=200001,
        deal_ticket=300001,
        symbol="EURUSD",
        order_type=0,
        volume=0.01,
        price=1.10050,
        comment="",
        retcode_external=0,
    )
    defaults.update(overrides)
    return OrderResult(success=success, **defaults)


def _make_mock_executor(open_result=None, close_result=None):
    executor = MagicMock()
    if open_result is not None:
        executor.open_market_order.return_value = open_result
    if close_result is not None:
        executor.close_position.return_value = close_result
    return executor


# ---------------------------------------------------------------------------
# Open order
# ---------------------------------------------------------------------------

class TestLoggingOpenOrder:
    def test_delegates_to_executor(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01, magic=100000)

        mock_exec.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01, magic=100000,
        )

    def test_logs_on_success(self, store):
        result = _make_order_result(success=True, order_ticket=55555)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        trade = store.get_trade(55555)
        assert trade is not None
        assert trade.status == "open"
        assert trade.symbol == "EURUSD"
        assert trade.order_type == 0

    def test_does_not_log_on_failure(self, store):
        result = _make_order_result(success=False, order_ticket=55555)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert store.get_trade(55555) is None

    def test_returns_same_result(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        returned = logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert returned is result

    def test_log_failure_does_not_raise(self, store, caplog):
        result = _make_order_result(success=True, order_ticket=55555)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)

        # First call succeeds and logs the trade
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        # Now close the DB connection to force a write failure
        store._conn.close()

        result2 = _make_order_result(
            success=True, order_ticket=66666, deal_ticket=400001,
        )
        mock_exec.open_market_order.return_value = result2

        with caplog.at_level(logging.ERROR, logger="engine.logging_executor"):
            returned = logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        # Trade still returned even though logging failed
        assert returned is result2
        assert "Failed to log open trade" in caplog.text


# ---------------------------------------------------------------------------
# Close position
# ---------------------------------------------------------------------------

class TestLoggingClosePosition:
    def test_delegates_to_executor(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(close_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.close_position(100001, magic=100000)

        mock_exec.close_position.assert_called_once_with(
            100001, magic=100000,
        )

    def test_logs_close_on_success(self, store):
        # First, insert an open trade in the store
        store.record_open(
            ticket=100001,
            symbol="EURUSD",
            order_type=0,
            volume=0.01,
            open_price=1.10000,
            open_time="2024-06-01T12:00:00",
            open_order_ticket=100001,
            open_deal_ticket=100002,
        )

        result = _make_order_result(
            success=True, order_ticket=200001, deal_ticket=300001,
            price=1.11000,
        )
        mock_exec = _make_mock_executor(close_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.close_position(100001)

        trade = store.get_trade(100001)
        assert trade.status == "closed"
        assert trade.closed_by == "bot"
        assert trade.close_price == 1.11000

    def test_does_not_log_on_failure(self, store):
        store.record_open(
            ticket=100001,
            symbol="EURUSD",
            order_type=0,
            volume=0.01,
            open_price=1.10000,
            open_time="2024-06-01T12:00:00",
            open_order_ticket=100001,
            open_deal_ticket=100002,
        )

        result = _make_order_result(success=False)
        mock_exec = _make_mock_executor(close_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.close_position(100001)

        trade = store.get_trade(100001)
        assert trade.status == "open"  # not closed

    def test_returns_same_result(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(close_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        returned = logging_exec.close_position(100001)

        assert returned is result

    def test_log_failure_does_not_raise(self, store, caplog):
        # No trade in the store for ticket 100001, so record_close
        # will raise ValueError — but LoggingOrderExecutor should catch it
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(close_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)

        with caplog.at_level(logging.ERROR, logger="engine.logging_executor"):
            returned = logging_exec.close_position(100001)

        assert returned is result
        assert "Failed to log close" in caplog.text


# ---------------------------------------------------------------------------
# SL/TP recording
# ---------------------------------------------------------------------------

class TestLoggingSLTPRecording:
    def test_buy_sl_tp_recorded(self, store):
        """BUY with SL/TP distances records correct absolute prices."""
        result = _make_order_result(
            success=True, order_ticket=77777, order_type=0, price=1.10000,
        )
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        trade = store.get_trade(77777)
        assert trade.sl == pytest.approx(1.09500)   # 1.10000 - 0.0050
        assert trade.tp == pytest.approx(1.11000)   # 1.10000 + 0.0100

    def test_sell_sl_tp_recorded(self, store):
        """SELL with SL/TP records SL above entry, TP below."""
        result = _make_order_result(
            success=True, order_ticket=88888, order_type=1, price=1.10000,
        )
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order(
            "EURUSD", "SELL", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        trade = store.get_trade(88888)
        assert trade.sl == pytest.approx(1.10500)   # 1.10000 + 0.0050
        assert trade.tp == pytest.approx(1.09000)   # 1.10000 - 0.0100

    def test_no_sl_tp_records_zero(self, store):
        """Without SL/TP kwargs, trade log records 0.0."""
        result = _make_order_result(success=True, order_ticket=99999)
        mock_exec = _make_mock_executor(open_result=result)

        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        trade = store.get_trade(99999)
        assert trade.sl == 0.0
        assert trade.tp == 0.0


# ---------------------------------------------------------------------------
# Trade notification callbacks
# ---------------------------------------------------------------------------

class TestTradeCallbacks:
    def test_callback_fired_on_open(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(open_result=result)
        logging_exec = LoggingOrderExecutor(mock_exec, store)

        notifications = []
        logging_exec.add_trade_callback(notifications.append)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert len(notifications) == 1
        assert "OPENED" in notifications[0]
        assert "EURUSD" in notifications[0]
        assert "BUY" in notifications[0]

    def test_callback_fired_on_close(self, store):
        # First open a trade
        open_result = _make_order_result(success=True, order_ticket=555)
        mock_exec = _make_mock_executor(open_result=open_result)
        logging_exec = LoggingOrderExecutor(mock_exec, store)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        # Now set up close
        close_result = _make_order_result(success=True, order_ticket=555)
        mock_exec.close_position.return_value = close_result

        notifications = []
        logging_exec.add_trade_callback(notifications.append)
        logging_exec.close_position(555)

        assert len(notifications) == 1
        assert "CLOSED" in notifications[0]

    def test_no_callback_on_failure(self, store):
        result = _make_order_result(success=False)
        mock_exec = _make_mock_executor(open_result=result)
        logging_exec = LoggingOrderExecutor(mock_exec, store)

        notifications = []
        logging_exec.add_trade_callback(notifications.append)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert len(notifications) == 0

    def test_callback_exception_does_not_crash(self, store, caplog):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(open_result=result)
        logging_exec = LoggingOrderExecutor(mock_exec, store)

        def bad_callback(text):
            raise RuntimeError("callback error")

        logging_exec.add_trade_callback(bad_callback)

        with caplog.at_level(logging.ERROR):
            logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert "Trade notification callback failed" in caplog.text

    def test_multiple_callbacks(self, store):
        result = _make_order_result(success=True)
        mock_exec = _make_mock_executor(open_result=result)
        logging_exec = LoggingOrderExecutor(mock_exec, store)

        cb1, cb2 = [], []
        logging_exec.add_trade_callback(cb1.append)
        logging_exec.add_trade_callback(cb2.append)
        logging_exec.open_market_order("EURUSD", "BUY", 0.01)

        assert len(cb1) == 1
        assert len(cb2) == 1
