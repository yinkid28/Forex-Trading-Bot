"""Tests for the order executor — all mock-based, no MT5 required."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, call, patch

import pytest

from engine.order_executor import (
    DEFAULT_DEVIATION,
    DEFAULT_MAGIC,
    FILLING_FLAG_FOK,
    FILLING_FLAG_IOC,
    OPPOSITE_TYPE,
    ORDER_CHECK_RETCODE_OK,
    ORDER_FILLING_FOK,
    ORDER_FILLING_IOC,
    ORDER_TIME_GTC,
    ORDER_TYPE_BUY,
    ORDER_TYPE_LABELS,
    ORDER_TYPE_MAP,
    ORDER_TYPE_SELL,
    RETRYABLE_RETCODES,
    RETRY_BASE_DELAY,
    TRADE_ACTION_DEAL,
    TRADE_RETCODE_DONE,
    OrderExecutor,
    OrderPreCheckError,
    OrderResult,
    _detect_filling_mode,
)


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mock_tick(**overrides):
    """Return a SimpleNamespace mimicking mt5.symbol_info_tick() output."""
    defaults = dict(ask=1.10050, bid=1.10000)
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_mock_order_result(**overrides):
    """Return a SimpleNamespace mimicking mt5.order_send() output."""
    defaults = dict(
        retcode=TRADE_RETCODE_DONE,
        order=200001,
        deal=300001,
        volume=0.01,
        price=1.10050,
        comment="",
        retcode_external=0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_mock_position(**overrides):
    """Return a SimpleNamespace mimicking one element from mt5.positions_get()."""
    defaults = dict(
        ticket=100001,
        symbol="EURUSD",
        type=ORDER_TYPE_BUY,
        volume=0.01,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_mock_symbol_info(**overrides):
    """Return a SimpleNamespace mimicking mt5.symbol_info() output."""
    defaults = dict(filling_mode=3)  # both FOK and IOC supported
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_mock_order_check(**overrides):
    """Return a SimpleNamespace mimicking mt5.order_check() output."""
    defaults = dict(retcode=0, comment="Done")
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_connected_mock():
    """Return a MagicMock connection with is_connected=True."""
    mock_conn = MagicMock()
    type(mock_conn).is_connected = PropertyMock(return_value=True)
    return mock_conn


def _make_disconnected_mock():
    """Return a MagicMock connection with is_connected=False."""
    mock_conn = MagicMock()
    type(mock_conn).is_connected = PropertyMock(return_value=False)
    return mock_conn


def _setup_happy_path(mock_mt5):
    """Wire up symbol_info and order_check so happy-path tests pass."""
    mock_mt5.symbol_info.return_value = _make_mock_symbol_info()
    mock_mt5.order_check.return_value = _make_mock_order_check()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    def test_order_type_map_has_buy_and_sell(self):
        assert "BUY" in ORDER_TYPE_MAP
        assert "SELL" in ORDER_TYPE_MAP
        assert ORDER_TYPE_MAP["BUY"] == 0
        assert ORDER_TYPE_MAP["SELL"] == 1

    def test_opposite_type_maps_correctly(self):
        assert OPPOSITE_TYPE[ORDER_TYPE_BUY] == ORDER_TYPE_SELL
        assert OPPOSITE_TYPE[ORDER_TYPE_SELL] == ORDER_TYPE_BUY

    def test_labels_match_map(self):
        for label, type_int in ORDER_TYPE_MAP.items():
            assert ORDER_TYPE_LABELS[type_int] == label

    def test_trade_retcode_done_value(self):
        assert TRADE_RETCODE_DONE == 10009

    def test_trade_action_deal_value(self):
        assert TRADE_ACTION_DEAL == 1


# ---------------------------------------------------------------------------
# OrderResult dataclass
# ---------------------------------------------------------------------------

class TestOrderResultDataclass:
    def test_field_access(self):
        r = OrderResult(
            success=True, retcode=10009, order_ticket=1, deal_ticket=2,
            symbol="EURUSD", order_type=0, volume=0.01, price=1.1,
            comment="ok", retcode_external=0,
        )
        assert r.success is True
        assert r.retcode == 10009
        assert r.order_ticket == 1
        assert r.deal_ticket == 2
        assert r.symbol == "EURUSD"
        assert r.order_type == 0
        assert r.volume == 0.01
        assert r.price == 1.1
        assert r.comment == "ok"
        assert r.retcode_external == 0

    def test_frozen_immutability(self):
        r = OrderResult(
            success=True, retcode=10009, order_ticket=1, deal_ticket=2,
            symbol="EURUSD", order_type=0, volume=0.01, price=1.1,
            comment="", retcode_external=0,
        )
        with pytest.raises(AttributeError):
            r.success = False
        with pytest.raises(AttributeError):
            r.price = 9.99


# ---------------------------------------------------------------------------
# _ensure_connected
# ---------------------------------------------------------------------------

class TestEnsureConnected:
    def test_connected_does_not_raise(self):
        executor = OrderExecutor(_make_connected_mock())
        executor._ensure_connected()  # should not raise

    def test_disconnected_raises_connection_error(self):
        executor = OrderExecutor(_make_disconnected_mock())
        with pytest.raises(ConnectionError, match="not connected"):
            executor._ensure_connected()


# ---------------------------------------------------------------------------
# _detect_filling_mode (pure function)
# ---------------------------------------------------------------------------

class TestDetectFillingMode:
    def test_ioc_preferred_when_both_supported(self):
        assert _detect_filling_mode(FILLING_FLAG_IOC | FILLING_FLAG_FOK) == ORDER_FILLING_IOC

    def test_ioc_only(self):
        assert _detect_filling_mode(FILLING_FLAG_IOC) == ORDER_FILLING_IOC

    def test_fok_fallback_when_ioc_unsupported(self):
        assert _detect_filling_mode(FILLING_FLAG_FOK) == ORDER_FILLING_FOK

    def test_neither_supported_raises(self):
        with pytest.raises(RuntimeError, match="neither IOC nor FOK"):
            _detect_filling_mode(0)

    def test_extra_bits_ignored(self):
        # Higher bits set, IOC still detected
        assert _detect_filling_mode(0b11110010) == ORDER_FILLING_IOC
        # Higher bits set, FOK detected when IOC bit clear
        assert _detect_filling_mode(0b11110001) == ORDER_FILLING_FOK


# ---------------------------------------------------------------------------
# OrderPreCheckError
# ---------------------------------------------------------------------------

class TestOrderPreCheckError:
    def test_is_runtime_error_subclass(self):
        err = OrderPreCheckError(retcode=10016, comment="Bad volume")
        assert isinstance(err, RuntimeError)

    def test_stores_retcode_and_comment(self):
        err = OrderPreCheckError(retcode=10016, comment="Bad volume")
        assert err.retcode == 10016
        assert err.comment == "Bad volume"

    def test_message_includes_details(self):
        err = OrderPreCheckError(retcode=10016, comment="Bad volume")
        assert "10016" in str(err)
        assert "Bad volume" in str(err)

    def test_caught_by_except_runtime_error(self):
        with pytest.raises(RuntimeError):
            raise OrderPreCheckError(retcode=1, comment="test")

    def test_caught_specifically(self):
        with pytest.raises(OrderPreCheckError):
            raise OrderPreCheckError(retcode=1, comment="test")


# ---------------------------------------------------------------------------
# open_market_order
# ---------------------------------------------------------------------------

@patch("engine.order_executor.mt5")
class TestOpenMarketOrder:
    # --- Validation ---

    def test_empty_symbol_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="symbol"):
            executor.open_market_order("", "BUY", 0.01)

    def test_whitespace_symbol_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="symbol"):
            executor.open_market_order("   ", "BUY", 0.01)

    def test_bad_order_type_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="order_type"):
            executor.open_market_order("EURUSD", "LIMIT", 0.01)

    def test_zero_volume_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="volume"):
            executor.open_market_order("EURUSD", "BUY", 0)

    def test_negative_volume_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="volume"):
            executor.open_market_order("EURUSD", "BUY", -0.01)

    def test_disconnected_raises_connection_error(self, mock_mt5):
        executor = OrderExecutor(_make_disconnected_mock())
        with pytest.raises(ConnectionError):
            executor.open_market_order("EURUSD", "BUY", 0.01)
        mock_mt5.symbol_info_tick.assert_not_called()

    # --- Tick failures ---

    def test_tick_none_raises_runtime_error(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = None
        mock_mt5.last_error.return_value = (-1, "No tick")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="symbol_info_tick.*returned None"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

    # --- Price selection ---

    def test_buy_uses_ask_price(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(
            ask=1.20000, bid=1.19950,
        )
        mock_mt5.order_send.return_value = _make_mock_order_result(
            price=1.20000,
        )

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["price"] == 1.20000

    def test_sell_uses_bid_price(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(
            ask=1.20000, bid=1.19950,
        )
        mock_mt5.order_send.return_value = _make_mock_order_result(
            price=1.19950,
        )

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "SELL", 0.01)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["price"] == 1.19950

    # --- Success path ---

    def test_success_returns_correct_order_result(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=TRADE_RETCODE_DONE,
            order=555,
            deal=666,
            volume=0.02,
            price=1.10050,
            comment="filled",
            retcode_external=0,
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order("EURUSD", "BUY", 0.02)

        assert isinstance(result, OrderResult)
        assert result.success is True
        assert result.retcode == TRADE_RETCODE_DONE
        assert result.order_ticket == 555
        assert result.deal_ticket == 666
        assert result.symbol == "EURUSD"
        assert result.order_type == ORDER_TYPE_BUY
        assert result.volume == 0.02
        assert result.price == 1.10050
        assert result.comment == "filled"
        assert result.retcode_external == 0

    # --- Rejection path ---

    def test_rejection_returns_success_false(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10016,
            order=0,
            deal=0,
            volume=0.01,
            price=0.0,
            comment="Invalid volume",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order("EURUSD", "BUY", 0.01)

        assert result.success is False
        assert result.retcode == 10016
        assert result.comment == "Invalid volume"

    # --- order_send returns None ---

    def test_order_send_none_raises_runtime_error(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = None
        mock_mt5.last_error.return_value = (-1, "Send failed")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="order_send.*returned None"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

    # --- Request dict completeness ---

    def test_request_has_all_required_fields(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["action"] == TRADE_ACTION_DEAL
        assert request["symbol"] == "EURUSD"
        assert request["volume"] == 0.01
        assert request["type"] == ORDER_TYPE_BUY
        assert "price" in request
        assert request["deviation"] == DEFAULT_DEVIATION
        assert request["magic"] == DEFAULT_MAGIC
        assert request["type_time"] == ORDER_TIME_GTC
        assert request["type_filling"] == ORDER_FILLING_IOC

    # --- Custom parameters ---

    def test_custom_deviation_magic_comment_passed_through(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order(
            "GBPUSD", "SELL", 0.05,
            deviation=50, magic=999, comment="test-order",
        )

        request = mock_mt5.order_send.call_args[0][0]
        assert request["deviation"] == 50
        assert request["magic"] == 999
        assert request["comment"] == "test-order"
        assert request["symbol"] == "GBPUSD"
        assert request["type"] == ORDER_TYPE_SELL

    # --- Case insensitivity ---

    def test_order_type_is_case_insensitive(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())

        for variant in ("buy", "Buy", "BUY", "bUy"):
            result = executor.open_market_order("EURUSD", variant, 0.01)
            assert result.order_type == ORDER_TYPE_BUY

        for variant in ("sell", "Sell", "SELL", "sElL"):
            result = executor.open_market_order("EURUSD", variant, 0.01)
            assert result.order_type == ORDER_TYPE_SELL

    # --- Logging ---

    def test_logs_info_on_success(self, mock_mt5, caplog):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        with caplog.at_level(logging.INFO, logger="engine.order_executor"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

        assert "Sending BUY EURUSD" in caplog.text
        assert "Filled BUY EURUSD" in caplog.text

    def test_logs_warning_on_rejection(self, mock_mt5, caplog):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10016, comment="Invalid volume",
        )

        executor = OrderExecutor(_make_connected_mock())
        with caplog.at_level(logging.WARNING, logger="engine.order_executor"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

        assert "Rejected BUY EURUSD" in caplog.text
        assert "Invalid volume" in caplog.text


# ---------------------------------------------------------------------------
# close_position
# ---------------------------------------------------------------------------

@patch("engine.order_executor.mt5")
class TestClosePosition:
    # --- Validation ---

    def test_invalid_ticket_zero_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="ticket"):
            executor.close_position(0)

    def test_invalid_ticket_negative_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="ticket"):
            executor.close_position(-5)

    def test_invalid_ticket_string_raises_value_error(self, mock_mt5):
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="ticket"):
            executor.close_position("abc")

    def test_position_not_found_none_raises_value_error(self, mock_mt5):
        mock_mt5.positions_get.return_value = None

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="No open position"):
            executor.close_position(99999)

    def test_position_not_found_empty_raises_value_error(self, mock_mt5):
        mock_mt5.positions_get.return_value = ()

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="No open position"):
            executor.close_position(99999)

    def test_disconnected_raises_connection_error(self, mock_mt5):
        executor = OrderExecutor(_make_disconnected_mock())
        with pytest.raises(ConnectionError):
            executor.close_position(100001)
        mock_mt5.positions_get.assert_not_called()

    # --- Tick failure ---

    def test_tick_none_raises_runtime_error(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = None
        mock_mt5.last_error.return_value = (-1, "No tick")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="symbol_info_tick.*returned None"):
            executor.close_position(100001)

    # --- Close direction and price ---

    def test_buy_position_closed_with_sell_at_bid(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY, volume=0.05),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(
            ask=1.30000, bid=1.29950,
        )
        mock_mt5.order_send.return_value = _make_mock_order_result(
            price=1.29950,
        )

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["type"] == ORDER_TYPE_SELL
        assert request["price"] == 1.29950
        assert request["volume"] == 0.05

    def test_sell_position_closed_with_buy_at_ask(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_SELL, volume=0.10),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(
            ask=1.30000, bid=1.29950,
        )
        mock_mt5.order_send.return_value = _make_mock_order_result(
            price=1.30000,
        )

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["type"] == ORDER_TYPE_BUY
        assert request["price"] == 1.30000
        assert request["volume"] == 0.10

    # --- Success path ---

    def test_success_returns_correct_order_result(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(
                ticket=100001, symbol="GBPUSD",
                type=ORDER_TYPE_BUY, volume=0.03,
            ),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=TRADE_RETCODE_DONE,
            order=777,
            deal=888,
            volume=0.03,
            price=1.10000,
            comment="closed",
            retcode_external=0,
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.close_position(100001)

        assert isinstance(result, OrderResult)
        assert result.success is True
        assert result.order_ticket == 777
        assert result.deal_ticket == 888
        assert result.symbol == "GBPUSD"
        assert result.order_type == ORDER_TYPE_SELL  # opposite of BUY
        assert result.volume == 0.03

    # --- Rejection path ---

    def test_rejection_returns_success_false(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10016,
            order=0,
            deal=0,
            comment="Market closed",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.close_position(100001)

        assert result.success is False
        assert result.retcode == 10016
        assert result.comment == "Market closed"

    # --- Request includes position field ---

    def test_request_includes_position_ticket(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(ticket=54321),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(54321)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["position"] == 54321

    # --- order_send returns None ---

    def test_order_send_none_raises_runtime_error(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = None
        mock_mt5.last_error.return_value = (-1, "Send failed")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="order_send.*returned None"):
            executor.close_position(100001)

    # --- Logging ---

    def test_logs_info_on_close_success(self, mock_mt5, caplog):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(
                ticket=100001, symbol="EURUSD",
                type=ORDER_TYPE_BUY, volume=0.01,
            ),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        with caplog.at_level(logging.INFO, logger="engine.order_executor"):
            executor.close_position(100001)

        assert "Closing #100001" in caplog.text
        assert "Closed #100001" in caplog.text

    def test_logs_warning_on_close_rejection(self, mock_mt5, caplog):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(
                ticket=100001, symbol="EURUSD",
                type=ORDER_TYPE_SELL, volume=0.01,
            ),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10016, comment="Market closed",
        )

        executor = OrderExecutor(_make_connected_mock())
        with caplog.at_level(logging.WARNING, logger="engine.order_executor"):
            executor.close_position(100001)

        assert "Close rejected #100001" in caplog.text
        assert "Market closed" in caplog.text


# ---------------------------------------------------------------------------
# order_check pre-validation
# ---------------------------------------------------------------------------

@patch("engine.order_executor.mt5")
class TestOrderCheck:
    def test_check_none_raises_runtime_error(self, mock_mt5):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info()
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_check.return_value = None
        mock_mt5.last_error.return_value = (-1, "Check failed")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="order_check.*returned None"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

    def test_check_nonzero_retcode_raises_precheck_error(self, mock_mt5):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info()
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_check.return_value = _make_mock_order_check(
            retcode=10016, comment="Invalid volume",
        )

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(OrderPreCheckError) as exc_info:
            executor.open_market_order("EURUSD", "BUY", 0.01)

        assert exc_info.value.retcode == 10016
        assert exc_info.value.comment == "Invalid volume"

    def test_check_called_before_send(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        mock_mt5.order_check.assert_called_once()
        mock_mt5.order_send.assert_called_once()

    def test_close_position_also_checks(self, mock_mt5):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        mock_mt5.order_check.assert_called_once()

    def test_check_none_on_close_raises_runtime_error(self, mock_mt5):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info()
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_check.return_value = None
        mock_mt5.last_error.return_value = (-1, "Check failed")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="order_check.*returned None"):
            executor.close_position(100001)


# ---------------------------------------------------------------------------
# symbol_info for filling mode
# ---------------------------------------------------------------------------

@patch("engine.order_executor.mt5")
class TestSymbolInfoForFilling:
    def test_symbol_info_none_raises_runtime_error(self, mock_mt5):
        mock_mt5.symbol_info.return_value = None
        mock_mt5.last_error.return_value = (-1, "No symbol")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="symbol_info.*returned None"):
            executor.open_market_order("BADPAIR", "BUY", 0.01)

    def test_fok_used_when_ioc_unsupported(self, mock_mt5):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info(
            filling_mode=FILLING_FLAG_FOK,
        )
        mock_mt5.order_check.return_value = _make_mock_order_check()
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["type_filling"] == ORDER_FILLING_FOK

    def test_close_position_uses_detected_filling(self, mock_mt5):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info(
            filling_mode=FILLING_FLAG_FOK,
        )
        mock_mt5.order_check.return_value = _make_mock_order_check()
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["type_filling"] == ORDER_FILLING_FOK

    def test_symbol_info_none_on_close_raises_runtime_error(self, mock_mt5):
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info.return_value = None
        mock_mt5.last_error.return_value = (-1, "No symbol")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="symbol_info.*returned None"):
            executor.close_position(100001)


# ---------------------------------------------------------------------------
# Retry — open_market_order
# ---------------------------------------------------------------------------

@patch("engine.order_executor.time")
@patch("engine.order_executor.mt5")
class TestRetryOpenMarketOrder:
    def test_retry_on_requote_then_succeed(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004, comment="Requote"),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order("EURUSD", "BUY", 0.01)

        assert result.success is True
        assert mock_mt5.order_send.call_count == 2
        mock_time.sleep.assert_called_once_with(RETRY_BASE_DELAY)

    def test_max_retries_exhausted(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        # All 4 attempts (1 initial + 3 retries) fail with requote
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10004, comment="Requote",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order("EURUSD", "BUY", 0.01)

        assert result.success is False
        assert result.retcode == 10004
        assert mock_mt5.order_send.call_count == 4  # 1 + 3 retries

    def test_non_retryable_not_retried(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10016, comment="Invalid volume",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order("EURUSD", "BUY", 0.01)

        assert result.success is False
        assert mock_mt5.order_send.call_count == 1
        mock_time.sleep.assert_not_called()

    def test_exponential_backoff_delays(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        assert mock_time.sleep.call_args_list == [
            call(0.5),   # 0.5 * 2^0
            call(1.0),   # 0.5 * 2^1
            call(2.0),   # 0.5 * 2^2
        ]

    def test_price_refreshed_on_retry(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.side_effect = [
            _make_mock_tick(ask=1.10000),  # initial
            _make_mock_tick(ask=1.10100),  # retry refresh
        ]
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        # The second order_send should use the refreshed price
        second_request = mock_mt5.order_send.call_args_list[1][0][0]
        assert second_request["price"] == 1.10100

    def test_order_check_failure_during_retry_raises(self, mock_mt5, mock_time):
        mock_mt5.symbol_info.return_value = _make_mock_symbol_info()
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        # First check passes, send returns retryable; second check fails
        mock_mt5.order_check.side_effect = [
            _make_mock_order_check(retcode=0),
            _make_mock_order_check(retcode=10016, comment="Margin too low"),
        ]
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10004, comment="Requote",
        )

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(OrderPreCheckError) as exc_info:
            executor.open_market_order("EURUSD", "BUY", 0.01)

        assert exc_info.value.retcode == 10016
        assert exc_info.value.comment == "Margin too low"
        assert mock_mt5.order_send.call_count == 1  # only first attempt

    def test_max_retries_zero_no_retry(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10004, comment="Requote",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.open_market_order(
            "EURUSD", "BUY", 0.01, max_retries=0,
        )

        assert result.success is False
        assert mock_mt5.order_send.call_count == 1
        mock_time.sleep.assert_not_called()

    def test_retry_warnings_logged(self, mock_mt5, mock_time, caplog):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004, comment="Requote"),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        with caplog.at_level(logging.WARNING, logger="engine.order_executor"):
            executor.open_market_order("EURUSD", "BUY", 0.01)

        assert "Retryable failure retcode=10004" in caplog.text

    def test_order_send_none_on_retry_raises(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),
            None,
        ]
        mock_mt5.last_error.return_value = (-1, "Bridge down")

        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(RuntimeError, match="order_send.*returned None"):
            executor.open_market_order("EURUSD", "BUY", 0.01)


# ---------------------------------------------------------------------------
# Retry — close_position
# ---------------------------------------------------------------------------

@patch("engine.order_executor.time")
@patch("engine.order_executor.mt5")
class TestRetryClosePosition:
    def test_retry_succeeds(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004, comment="Requote"),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        result = executor.close_position(100001)

        assert result.success is True
        assert mock_mt5.order_send.call_count == 2

    def test_exhausted_returns_failure(self, mock_mt5, mock_time):
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result(
            retcode=10004, comment="Requote",
        )

        executor = OrderExecutor(_make_connected_mock())
        result = executor.close_position(100001)

        assert result.success is False
        assert result.retcode == 10004
        assert mock_mt5.order_send.call_count == 4

    def test_price_uses_correct_direction_on_refresh(self, mock_mt5, mock_time):
        """Closing a BUY position uses bid; verify the refreshed price is bid."""
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_BUY),
        )
        mock_mt5.symbol_info_tick.side_effect = [
            _make_mock_tick(bid=1.10000, ask=1.10050),  # initial
            _make_mock_tick(bid=1.10100, ask=1.10150),  # retry refresh
        ]
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        # Closing a BUY = sell at bid, refreshed bid is 1.10100
        second_request = mock_mt5.order_send.call_args_list[1][0][0]
        assert second_request["price"] == 1.10100

    def test_close_sell_price_refreshed_with_ask(self, mock_mt5, mock_time):
        """Closing a SELL position uses ask; verify refreshed price is ask."""
        _setup_happy_path(mock_mt5)
        mock_mt5.positions_get.return_value = (
            _make_mock_position(type=ORDER_TYPE_SELL),
        )
        mock_mt5.symbol_info_tick.side_effect = [
            _make_mock_tick(bid=1.10000, ask=1.10050),  # initial
            _make_mock_tick(bid=1.10100, ask=1.10150),  # retry refresh
        ]
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE),
        ]

        executor = OrderExecutor(_make_connected_mock())
        executor.close_position(100001)

        # Closing a SELL = buy at ask, refreshed ask is 1.10150
        second_request = mock_mt5.order_send.call_args_list[1][0][0]
        assert second_request["price"] == 1.10150


# ---------------------------------------------------------------------------
# SL/TP on open_market_order
# ---------------------------------------------------------------------------

@patch("engine.order_executor.mt5")
class TestOpenMarketOrderWithSLTP:
    """SL/TP distance → absolute prices in MT5 request dict."""

    def test_buy_sl_tp_in_request(self, mock_mt5):
        """BUY: SL = ask - distance, TP = ask + distance."""
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(ask=1.10000)
        mock_mt5.order_send.return_value = _make_mock_order_result(price=1.10000)

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        request = mock_mt5.order_send.call_args[0][0]
        assert request["sl"] == pytest.approx(1.09500)
        assert request["tp"] == pytest.approx(1.11000)

    def test_sell_sl_tp_in_request(self, mock_mt5):
        """SELL: SL = bid + distance, TP = bid - distance."""
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(bid=1.10000)
        mock_mt5.order_send.return_value = _make_mock_order_result(price=1.10000)

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order(
            "EURUSD", "SELL", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        request = mock_mt5.order_send.call_args[0][0]
        assert request["sl"] == pytest.approx(1.10500)
        assert request["tp"] == pytest.approx(1.09000)

    def test_no_sl_tp_omitted_from_request(self, mock_mt5):
        """When no SL/TP specified, keys should not be in request."""
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick()
        mock_mt5.order_send.return_value = _make_mock_order_result()

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01)

        request = mock_mt5.order_send.call_args[0][0]
        assert "sl" not in request
        assert "tp" not in request

    def test_only_sl_no_tp(self, mock_mt5):
        """SL only — tp key should not be in request."""
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(ask=1.10000)
        mock_mt5.order_send.return_value = _make_mock_order_result(price=1.10000)

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01, stop_loss=0.0050)

        request = mock_mt5.order_send.call_args[0][0]
        assert request["sl"] == pytest.approx(1.09500)
        assert "tp" not in request

    def test_only_tp_no_sl(self, mock_mt5):
        """TP only — sl key should not be in request."""
        _setup_happy_path(mock_mt5)
        mock_mt5.symbol_info_tick.return_value = _make_mock_tick(ask=1.10000)
        mock_mt5.order_send.return_value = _make_mock_order_result(price=1.10000)

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order("EURUSD", "BUY", 0.01, take_profit=0.0100)

        request = mock_mt5.order_send.call_args[0][0]
        assert "sl" not in request
        assert request["tp"] == pytest.approx(1.11000)

    @patch("engine.order_executor.time")
    def test_sl_tp_recalculated_on_retry(self, mock_time, mock_mt5):
        """On retry with refreshed price, SL/TP should be recalculated."""
        _setup_happy_path(mock_mt5)
        # First tick: ask=1.10000, retry tick: ask=1.10100
        mock_mt5.symbol_info_tick.side_effect = [
            _make_mock_tick(ask=1.10000),   # initial price
            _make_mock_tick(ask=1.10100),   # retry price
        ]
        mock_mt5.order_send.side_effect = [
            _make_mock_order_result(retcode=10004),      # retryable failure
            _make_mock_order_result(retcode=TRADE_RETCODE_DONE, price=1.10100),
        ]

        executor = OrderExecutor(_make_connected_mock())
        executor.open_market_order(
            "EURUSD", "BUY", 0.01,
            stop_loss=0.0050, take_profit=0.0100,
        )

        # Check the retried request has recalculated SL/TP
        second_request = mock_mt5.order_send.call_args_list[1][0][0]
        assert second_request["price"] == 1.10100
        assert second_request["sl"] == pytest.approx(1.09600)  # 1.10100 - 0.0050
        assert second_request["tp"] == pytest.approx(1.11100)  # 1.10100 + 0.0100

    def test_invalid_stop_loss_zero_raises(self, mock_mt5):
        """stop_loss=0 should raise ValueError."""
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="stop_loss must be > 0"):
            executor.open_market_order("EURUSD", "BUY", 0.01, stop_loss=0)

    def test_invalid_stop_loss_negative_raises(self, mock_mt5):
        """Negative stop_loss should raise ValueError."""
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="stop_loss must be > 0"):
            executor.open_market_order("EURUSD", "BUY", 0.01, stop_loss=-0.005)

    def test_invalid_take_profit_raises(self, mock_mt5):
        """Negative take_profit should raise ValueError."""
        executor = OrderExecutor(_make_connected_mock())
        with pytest.raises(ValueError, match="take_profit must be > 0"):
            executor.open_market_order("EURUSD", "BUY", 0.01, take_profit=-1)
