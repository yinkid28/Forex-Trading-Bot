"""Tests for SignalExecutor — all mocked, no MT5.

Uses MagicMock for RiskGuard, real TradeStore with tmp_path.
"""

import logging
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from engine.order_executor import OrderResult
from engine.trade_store import TradeStore
from strategy.ma_crossover import Signal
from strategy.signal_executor import ExecutionResult, SignalExecutor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(sig: str) -> Signal:
    """Create a Signal with sensible defaults."""
    return Signal(
        signal=sig,
        fast_ma=1.100,
        slow_ma=1.050,
        timestamp=datetime(2024, 6, 1, 12, 0, 0),
    )


def _make_order_result(success: bool, symbol: str = "EURUSD",
                       order_type: int = 0, ticket: int = 1001,
                       **kwargs) -> OrderResult:
    """Create an OrderResult with sensible defaults."""
    return OrderResult(
        success=success,
        retcode=10009 if success else -1,
        order_ticket=ticket,
        deal_ticket=ticket + 1,
        symbol=symbol,
        order_type=order_type,
        volume=kwargs.get("volume", 0.01),
        price=kwargs.get("price", 1.10000),
        comment=kwargs.get("comment", "" if success else "Risk guard: blocked"),
        retcode_external=0,
    )


def _insert_open_trade(store: TradeStore, symbol: str = "EURUSD",
                       order_type: int = 0, ticket: int = 500) -> None:
    """Insert an open trade into the store."""
    store.record_open(
        ticket=ticket,
        symbol=symbol,
        order_type=order_type,
        volume=0.01,
        open_price=1.10000,
        open_time="2024-06-01T10:00:00",
        open_order_ticket=ticket,
        open_deal_ticket=ticket + 1,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def trade_store(tmp_path):
    db = tmp_path / "test_trades.db"
    s = TradeStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def risk_guard():
    return MagicMock()


@pytest.fixture
def executor(risk_guard, trade_store):
    return SignalExecutor(risk_guard, trade_store, "EURUSD", 0.01)


# ---------------------------------------------------------------------------
# TestExecutionResult
# ---------------------------------------------------------------------------

class TestExecutionResult:
    def test_frozen(self):
        result = ExecutionResult(
            action="hold",
            signal="HOLD",
            symbol="EURUSD",
            close_result=None,
            open_result=None,
            reason="test",
        )
        with pytest.raises(AttributeError):
            result.action = "changed"


# ---------------------------------------------------------------------------
# TestBuyNoPosition
# ---------------------------------------------------------------------------

class TestBuyNoPosition:
    def test_opens_buy(self, executor, risk_guard):
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "opened_buy"
        assert result.signal == "BUY"
        assert result.open_result.success is True
        assert result.close_result is None
        risk_guard.open_market_order.assert_called_once_with("EURUSD", "BUY", 0.01)

    def test_logs_info(self, executor, risk_guard, caplog):
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        with caplog.at_level(logging.INFO, logger="strategy.signal_executor"):
            executor.execute(_make_signal("BUY"))

        assert "Opened BUY" in caplog.text


# ---------------------------------------------------------------------------
# TestSellNoPosition
# ---------------------------------------------------------------------------

class TestSellNoPosition:
    def test_opens_sell(self, executor, risk_guard):
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=1,
        )

        result = executor.execute(_make_signal("SELL"))

        assert result.action == "opened_sell"
        assert result.signal == "SELL"
        assert result.open_result.success is True
        assert result.close_result is None
        risk_guard.open_market_order.assert_called_once_with("EURUSD", "SELL", 0.01)


# ---------------------------------------------------------------------------
# TestBuySameDirection
# ---------------------------------------------------------------------------

class TestBuySameDirection:
    def test_no_op(self, executor, risk_guard, trade_store):
        _insert_open_trade(trade_store, order_type=0)  # existing BUY

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "no_op"
        assert result.open_result is None
        assert result.close_result is None
        risk_guard.open_market_order.assert_not_called()
        risk_guard.close_position.assert_not_called()

    def test_logs_debug(self, executor, trade_store, caplog):
        _insert_open_trade(trade_store, order_type=0)

        with caplog.at_level(logging.DEBUG, logger="strategy.signal_executor"):
            executor.execute(_make_signal("BUY"))

        assert "no-op" in caplog.text


# ---------------------------------------------------------------------------
# TestSellSameDirection
# ---------------------------------------------------------------------------

class TestSellSameDirection:
    def test_no_op(self, executor, risk_guard, trade_store):
        _insert_open_trade(trade_store, order_type=1)  # existing SELL

        result = executor.execute(_make_signal("SELL"))

        assert result.action == "no_op"
        risk_guard.open_market_order.assert_not_called()
        risk_guard.close_position.assert_not_called()


# ---------------------------------------------------------------------------
# TestBuyReversal
# ---------------------------------------------------------------------------

class TestBuyReversal:
    def test_closes_sell_opens_buy(self, executor, risk_guard, trade_store):
        _insert_open_trade(trade_store, order_type=1, ticket=500)  # SELL

        risk_guard.close_position.return_value = _make_order_result(
            True, order_type=0, ticket=500,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0, ticket=1001,
        )

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "reversed_to_buy"
        assert result.close_result.success is True
        assert result.open_result.success is True
        risk_guard.close_position.assert_called_once_with(500)
        risk_guard.open_market_order.assert_called_once_with("EURUSD", "BUY", 0.01)


# ---------------------------------------------------------------------------
# TestSellReversal
# ---------------------------------------------------------------------------

class TestSellReversal:
    def test_closes_buy_opens_sell(self, executor, risk_guard, trade_store):
        _insert_open_trade(trade_store, order_type=0, ticket=600)  # BUY

        risk_guard.close_position.return_value = _make_order_result(
            True, order_type=1, ticket=600,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=1, ticket=1002,
        )

        result = executor.execute(_make_signal("SELL"))

        assert result.action == "reversed_to_sell"
        assert result.close_result.success is True
        assert result.open_result.success is True
        risk_guard.close_position.assert_called_once_with(600)
        risk_guard.open_market_order.assert_called_once_with("EURUSD", "SELL", 0.01)


# ---------------------------------------------------------------------------
# TestHoldSignal
# ---------------------------------------------------------------------------

class TestHoldSignal:
    def test_hold_no_position(self, executor, risk_guard):
        result = executor.execute(_make_signal("HOLD"))

        assert result.action == "hold"
        assert result.signal == "HOLD"
        assert result.open_result is None
        assert result.close_result is None
        risk_guard.open_market_order.assert_not_called()
        risk_guard.close_position.assert_not_called()

    def test_hold_with_position(self, executor, risk_guard, trade_store):
        _insert_open_trade(trade_store, order_type=0)

        result = executor.execute(_make_signal("HOLD"))

        assert result.action == "hold"
        risk_guard.open_market_order.assert_not_called()
        risk_guard.close_position.assert_not_called()

    def test_logs_debug(self, executor, caplog):
        with caplog.at_level(logging.DEBUG, logger="strategy.signal_executor"):
            executor.execute(_make_signal("HOLD"))

        assert "HOLD" in caplog.text


# ---------------------------------------------------------------------------
# TestCloseFailed
# ---------------------------------------------------------------------------

class TestCloseFailed:
    def test_does_not_open_after_failed_close(self, executor, risk_guard,
                                              trade_store):
        _insert_open_trade(trade_store, order_type=1, ticket=700)  # SELL

        risk_guard.close_position.return_value = _make_order_result(
            False, ticket=700, comment="Close rejected",
        )

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "close_failed"
        assert result.close_result.success is False
        assert result.open_result is None
        risk_guard.open_market_order.assert_not_called()

    def test_logs_warning(self, executor, risk_guard, trade_store, caplog):
        _insert_open_trade(trade_store, order_type=1, ticket=700)

        risk_guard.close_position.return_value = _make_order_result(
            False, ticket=700, comment="Close rejected",
        )

        with caplog.at_level(logging.WARNING, logger="strategy.signal_executor"):
            executor.execute(_make_signal("BUY"))

        assert "Failed to close" in caplog.text


# ---------------------------------------------------------------------------
# TestOpenBlocked
# ---------------------------------------------------------------------------

class TestOpenBlocked:
    def test_blocked_no_prior_position(self, executor, risk_guard):
        """Risk guard blocks the open when there's no existing position."""
        risk_guard.open_market_order.return_value = _make_order_result(
            False, comment="Risk guard: too many positions",
        )

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "open_blocked"
        assert result.open_result.success is False
        assert result.close_result is None

    def test_blocked_after_successful_close(self, executor, risk_guard,
                                            trade_store):
        """Close succeeds but open is blocked — open_blocked with close_result set."""
        _insert_open_trade(trade_store, order_type=1, ticket=800)  # SELL

        risk_guard.close_position.return_value = _make_order_result(
            True, ticket=800,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            False, comment="Risk guard: kill switch",
        )

        result = executor.execute(_make_signal("BUY"))

        assert result.action == "open_blocked"
        assert result.close_result.success is True
        assert result.open_result.success is False


# ---------------------------------------------------------------------------
# TestMultipleOpenTrades
# ---------------------------------------------------------------------------

class TestMultipleOpenTrades:
    def test_uses_first_logs_warning(self, executor, risk_guard, trade_store,
                                     caplog):
        _insert_open_trade(trade_store, order_type=0, ticket=900)
        _insert_open_trade(trade_store, order_type=0, ticket=901)

        with caplog.at_level(logging.WARNING, logger="strategy.signal_executor"):
            result = executor.execute(_make_signal("BUY"))

        assert result.action == "no_op"
        assert "Multiple open positions" in caplog.text
        assert "2 found" in caplog.text


# ---------------------------------------------------------------------------
# TestSymbolIsolation
# ---------------------------------------------------------------------------

class TestSymbolIsolation:
    def test_other_symbol_ignored(self, risk_guard, trade_store):
        """A position on GBPUSD doesn't affect the EURUSD executor."""
        _insert_open_trade(trade_store, symbol="GBPUSD", order_type=0,
                           ticket=950)

        eurusd_exec = SignalExecutor(risk_guard, trade_store, "EURUSD", 0.01)
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        result = eurusd_exec.execute(_make_signal("BUY"))

        assert result.action == "opened_buy"
        risk_guard.close_position.assert_not_called()


# ---------------------------------------------------------------------------
# TestVolume
# ---------------------------------------------------------------------------

class TestVolume:
    def test_configured_volume_passed(self, risk_guard, trade_store):
        """The volume set at construction time is passed to open_market_order."""
        exec_big = SignalExecutor(risk_guard, trade_store, "EURUSD", 0.05)
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0, volume=0.05,
        )

        exec_big.execute(_make_signal("BUY"))

        risk_guard.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.05,
        )


# ---------------------------------------------------------------------------
# TestSLTPPassthrough
# ---------------------------------------------------------------------------

class TestSLTPPassthrough:
    """SL/TP distances forwarded as kwargs to open_market_order."""

    def test_sl_tp_passed_to_open(self, risk_guard, trade_store):
        """Both distances forwarded as kwargs."""
        exec_sltp = SignalExecutor(
            risk_guard, trade_store, "EURUSD", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        exec_sltp.execute(_make_signal("BUY"))

        risk_guard.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

    def test_no_sl_tp_no_extra_kwargs(self, executor, risk_guard):
        """Without SL/TP, no extra kwargs passed (backward compat)."""
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        executor.execute(_make_signal("BUY"))

        risk_guard.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01,
        )

    def test_only_sl_passed(self, risk_guard, trade_store):
        """Only stop_loss configured — only stop_loss in kwargs."""
        exec_sl = SignalExecutor(
            risk_guard, trade_store, "EURUSD", 0.01,
            stop_loss=0.0030,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0,
        )

        exec_sl.execute(_make_signal("BUY"))

        risk_guard.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0030,
        )

    def test_reversal_passes_sl_tp(self, risk_guard, trade_store):
        """On reversal, the new open still gets SL/TP kwargs."""
        _insert_open_trade(trade_store, order_type=1, ticket=500)
        exec_sltp = SignalExecutor(
            risk_guard, trade_store, "EURUSD", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        risk_guard.close_position.return_value = _make_order_result(
            True, ticket=500,
        )
        risk_guard.open_market_order.return_value = _make_order_result(
            True, order_type=0, ticket=1001,
        )

        exec_sltp.execute(_make_signal("BUY"))

        risk_guard.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )
