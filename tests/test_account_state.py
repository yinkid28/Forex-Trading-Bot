"""Tests for the account state reader — all mock-based, no MT5 required."""

import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from engine.account_state import (
    AccountInfo,
    AccountSnapshot,
    AccountStateReader,
    Position,
    POSITION_TYPE_LABELS,
    position_type_label,
)


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

def _make_mock_mt5_account(**overrides):
    """Return a SimpleNamespace mimicking mt5.account_info() output."""
    defaults = dict(
        login=12345678,
        server="HFM-Demo",
        currency="USD",
        balance=10000.0,
        equity=10050.0,
        margin=200.0,
        margin_free=9850.0,
        profit=50.0,
        leverage=500,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_mock_mt5_position(**overrides):
    """Return a SimpleNamespace mimicking one element from mt5.positions_get()."""
    defaults = dict(
        ticket=100001,
        symbol="EURUSD",
        type=0,
        volume=0.1,
        price_open=1.10000,
        price_current=1.10050,
        profit=5.0,
        sl=1.09500,
        tp=1.11000,
        time=1700000000,  # epoch seconds
        magic=0,
        comment="",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# position_type_label
# ---------------------------------------------------------------------------

class TestPositionTypeLabel:
    def test_buy_label(self):
        assert position_type_label(0) == "BUY"

    def test_sell_label(self):
        assert position_type_label(1) == "SELL"

    def test_unknown_type_returns_fallback(self):
        result = position_type_label(99)
        assert "UNKNOWN" in result
        assert "99" in result

    def test_labels_dict_has_buy_and_sell(self):
        assert 0 in POSITION_TYPE_LABELS
        assert 1 in POSITION_TYPE_LABELS


# ---------------------------------------------------------------------------
# Dataclasses — field access & frozen immutability
# ---------------------------------------------------------------------------

class TestDataclasses:
    def test_account_info_fields(self):
        info = AccountInfo(
            login=1, server="S", currency="USD", balance=100.0,
            equity=100.0, margin=0.0, margin_free=100.0,
            profit=0.0, leverage=100,
        )
        assert info.login == 1
        assert info.currency == "USD"
        assert info.leverage == 100

    def test_account_info_is_frozen(self):
        info = AccountInfo(
            login=1, server="S", currency="USD", balance=100.0,
            equity=100.0, margin=0.0, margin_free=100.0,
            profit=0.0, leverage=100,
        )
        with pytest.raises(AttributeError):
            info.balance = 999.0

    def test_position_fields(self):
        now = datetime.now(timezone.utc)
        pos = Position(
            ticket=1, symbol="EURUSD", type=0, volume=0.1,
            price_open=1.1, price_current=1.2, profit=10.0,
            sl=1.0, tp=1.3, time_open=now, magic=0, comment="test",
        )
        assert pos.ticket == 1
        assert pos.symbol == "EURUSD"
        assert pos.comment == "test"

    def test_position_is_frozen(self):
        now = datetime.now(timezone.utc)
        pos = Position(
            ticket=1, symbol="EURUSD", type=0, volume=0.1,
            price_open=1.1, price_current=1.2, profit=10.0,
            sl=1.0, tp=1.3, time_open=now, magic=0, comment="",
        )
        with pytest.raises(AttributeError):
            pos.profit = 999.0

    def test_account_snapshot_fields(self):
        now = datetime.now(timezone.utc)
        info = AccountInfo(
            login=1, server="S", currency="USD", balance=100.0,
            equity=100.0, margin=0.0, margin_free=100.0,
            profit=0.0, leverage=100,
        )
        snap = AccountSnapshot(account=info, positions=[], timestamp=now)
        assert snap.account is info
        assert snap.positions == []
        assert snap.timestamp == now

    def test_account_snapshot_is_frozen(self):
        now = datetime.now(timezone.utc)
        info = AccountInfo(
            login=1, server="S", currency="USD", balance=100.0,
            equity=100.0, margin=0.0, margin_free=100.0,
            profit=0.0, leverage=100,
        )
        snap = AccountSnapshot(account=info, positions=[], timestamp=now)
        with pytest.raises(AttributeError):
            snap.timestamp = now


# ---------------------------------------------------------------------------
# _ensure_connected
# ---------------------------------------------------------------------------

class TestEnsureConnected:
    def test_connected_does_not_raise(self):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)

        reader = AccountStateReader(mock_conn)
        reader._ensure_connected()  # should not raise

    def test_disconnected_raises_connection_error(self):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=False)

        reader = AccountStateReader(mock_conn)
        with pytest.raises(ConnectionError, match="not connected"):
            reader._ensure_connected()


# ---------------------------------------------------------------------------
# get_account_info
# ---------------------------------------------------------------------------

@patch("engine.account_state.mt5")
class TestGetAccountInfo:
    def test_success_maps_fields(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account(
            balance=5000.0, equity=5100.0,
        )

        reader = AccountStateReader(mock_conn)
        info = reader.get_account_info()

        assert isinstance(info, AccountInfo)
        assert info.balance == 5000.0
        assert info.equity == 5100.0
        assert info.login == 12345678
        assert info.server == "HFM-Demo"
        assert info.currency == "USD"

    def test_none_raises_runtime_error(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = None
        mock_mt5.last_error.return_value = (-1, "No account")

        reader = AccountStateReader(mock_conn)
        with pytest.raises(RuntimeError, match="account_info.*returned None"):
            reader.get_account_info()

    def test_disconnected_raises_connection_error(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=False)

        reader = AccountStateReader(mock_conn)
        with pytest.raises(ConnectionError):
            reader.get_account_info()

        mock_mt5.account_info.assert_not_called()


# ---------------------------------------------------------------------------
# get_positions
# ---------------------------------------------------------------------------

@patch("engine.account_state.mt5")
class TestGetPositions:
    def test_success_with_multiple_positions(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.positions_get.return_value = (
            _make_mock_mt5_position(ticket=1, symbol="EURUSD", type=0),
            _make_mock_mt5_position(ticket=2, symbol="GBPUSD", type=1),
        )

        reader = AccountStateReader(mock_conn)
        positions = reader.get_positions()

        assert len(positions) == 2
        assert positions[0].ticket == 1
        assert positions[0].symbol == "EURUSD"
        assert positions[1].ticket == 2
        assert positions[1].symbol == "GBPUSD"
        assert positions[1].type == 1

    def test_empty_tuple_returns_empty_list(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.positions_get.return_value = ()

        reader = AccountStateReader(mock_conn)
        positions = reader.get_positions()

        assert positions == []

    def test_none_raises_runtime_error(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.positions_get.return_value = None
        mock_mt5.last_error.return_value = (-1, "Positions error")

        reader = AccountStateReader(mock_conn)
        with pytest.raises(RuntimeError, match="positions_get.*returned None"):
            reader.get_positions()

    def test_epoch_to_utc_datetime_conversion(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.positions_get.return_value = (
            _make_mock_mt5_position(time=1700000000),
        )

        reader = AccountStateReader(mock_conn)
        positions = reader.get_positions()

        expected = datetime.fromtimestamp(1700000000, tz=timezone.utc)
        assert positions[0].time_open == expected
        assert positions[0].time_open.tzinfo == timezone.utc

    def test_disconnected_raises_connection_error(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=False)

        reader = AccountStateReader(mock_conn)
        with pytest.raises(ConnectionError):
            reader.get_positions()

        mock_mt5.positions_get.assert_not_called()


# ---------------------------------------------------------------------------
# get_snapshot
# ---------------------------------------------------------------------------

@patch("engine.account_state.mt5")
class TestGetSnapshot:
    def test_returns_combined_snapshot(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = (
            _make_mock_mt5_position(ticket=1),
        )

        reader = AccountStateReader(mock_conn)
        snap = reader.get_snapshot()

        assert isinstance(snap, AccountSnapshot)
        assert isinstance(snap.account, AccountInfo)
        assert len(snap.positions) == 1
        assert snap.positions[0].ticket == 1

    def test_timestamp_is_recent_utc(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = ()

        before = datetime.now(timezone.utc)
        reader = AccountStateReader(mock_conn)
        snap = reader.get_snapshot()
        after = datetime.now(timezone.utc)

        assert snap.timestamp.tzinfo == timezone.utc
        assert before <= snap.timestamp <= after

    def test_account_info_error_propagates(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = None
        mock_mt5.last_error.return_value = (-1, "fail")

        reader = AccountStateReader(mock_conn)
        with pytest.raises(RuntimeError):
            reader.get_snapshot()

    def test_positions_error_propagates(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = None
        mock_mt5.last_error.return_value = (-1, "fail")

        reader = AccountStateReader(mock_conn)
        with pytest.raises(RuntimeError):
            reader.get_snapshot()


# ---------------------------------------------------------------------------
# reconcile
# ---------------------------------------------------------------------------

@patch("engine.account_state.mt5")
class TestReconcile:
    def test_returns_snapshot(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = ()

        reader = AccountStateReader(mock_conn)
        snap = reader.reconcile()

        assert isinstance(snap, AccountSnapshot)

    def test_logs_account_summary(self, mock_mt5, caplog):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account(
            login=99999, balance=10000.0, currency="USD",
        )
        mock_mt5.positions_get.return_value = ()

        reader = AccountStateReader(mock_conn)
        with caplog.at_level(logging.INFO, logger="engine.account_state"):
            reader.reconcile()

        assert "99999" in caplog.text
        assert "10000.00" in caplog.text
        assert "USD" in caplog.text

    def test_logs_position_details(self, mock_mt5, caplog):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = (
            _make_mock_mt5_position(ticket=55555, symbol="XAUUSD", profit=42.0),
        )

        reader = AccountStateReader(mock_conn)
        with caplog.at_level(logging.INFO, logger="engine.account_state"):
            reader.reconcile()

        assert "55555" in caplog.text
        assert "XAUUSD" in caplog.text
        assert "42.00" in caplog.text

    def test_logs_floating_pl(self, mock_mt5, caplog):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account(currency="USD")
        mock_mt5.positions_get.return_value = (
            _make_mock_mt5_position(profit=10.0),
            _make_mock_mt5_position(profit=-3.0),
        )

        reader = AccountStateReader(mock_conn)
        with caplog.at_level(logging.INFO, logger="engine.account_state"):
            reader.reconcile()

        assert "floating P/L: 7.00" in caplog.text

    def test_logs_no_positions_when_empty(self, mock_mt5, caplog):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = _make_mock_mt5_account()
        mock_mt5.positions_get.return_value = ()

        reader = AccountStateReader(mock_conn)
        with caplog.at_level(logging.INFO, logger="engine.account_state"):
            reader.reconcile()

        assert "No open positions" in caplog.text

    def test_error_propagates(self, mock_mt5):
        mock_conn = MagicMock()
        type(mock_conn).is_connected = PropertyMock(return_value=True)
        mock_mt5.account_info.return_value = None
        mock_mt5.last_error.return_value = (-1, "fail")

        reader = AccountStateReader(mock_conn)
        with pytest.raises(RuntimeError):
            reader.reconcile()
