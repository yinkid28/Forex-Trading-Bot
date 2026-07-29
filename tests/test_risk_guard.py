"""Tests for RiskGuard — mock executor and account state reader."""

import logging
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from engine.account_state import AccountInfo, Position
from engine.order_executor import OrderResult
from engine.risk_guard import (
    RISK_GUARD_RETCODE,
    RiskCheckResult,
    RiskGuard,
)


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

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


def _make_account_info(equity=10000.0, **kwargs):
    defaults = dict(
        login=12345,
        server="Demo",
        currency="USD",
        balance=10000.0,
        margin=0.0,
        margin_free=10000.0,
        profit=0.0,
        leverage=100,
    )
    defaults.update(kwargs)
    return AccountInfo(equity=equity, **defaults)


def _make_position(ticket=100001, symbol="EURUSD", **kwargs):
    defaults = dict(
        type=0,
        volume=0.01,
        price_open=1.10000,
        price_current=1.10050,
        profit=0.50,
        sl=0.0,
        tp=0.0,
        time_open=datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
        magic=100000,
        comment="",
    )
    defaults.update(kwargs)
    return Position(ticket=ticket, symbol=symbol, **defaults)


def _make_mock_executor(open_result=None, close_result=None):
    executor = MagicMock()
    if open_result is not None:
        executor.open_market_order.return_value = open_result
    if close_result is not None:
        executor.close_position.return_value = close_result
    return executor


def _make_mock_reader(equity=10000.0, positions=None):
    reader = MagicMock()
    reader.get_account_info.return_value = _make_account_info(equity=equity)
    reader.get_positions.return_value = positions or []
    return reader


def _make_guard(executor=None, reader=None, **kwargs):
    """Build a RiskGuard with sensible defaults."""
    if executor is None:
        executor = _make_mock_executor()
    if reader is None:
        reader = _make_mock_reader()
    return RiskGuard(executor, reader, **kwargs)


# ---------------------------------------------------------------------------
# RiskCheckResult
# ---------------------------------------------------------------------------

class TestRiskCheckResult:
    def test_frozen(self):
        result = RiskCheckResult(allowed=True, reason="")
        with pytest.raises(AttributeError):
            result.allowed = False

    def test_allowed_has_empty_reason(self):
        result = RiskCheckResult(allowed=True, reason="")
        assert result.allowed is True
        assert result.reason == ""

    def test_blocked_has_nonempty_reason(self):
        result = RiskCheckResult(allowed=False, reason="too big")
        assert result.allowed is False
        assert result.reason != ""


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestRiskGuardConstruction:
    def test_reads_equity_on_init(self):
        reader = _make_mock_reader(equity=5000.0)
        guard = _make_guard(reader=reader)

        assert guard._day_start_equity == 5000.0
        reader.get_account_info.assert_called_once()

    def test_stores_custom_parameters(self):
        guard = _make_guard(
            max_position_size=0.50,
            max_daily_loss=500.0,
            max_open_trades=10,
        )
        assert guard._max_position_size == 0.50
        assert guard._max_daily_loss == 500.0
        assert guard._max_open_trades == 10


# ---------------------------------------------------------------------------
# Max position size
# ---------------------------------------------------------------------------

class TestMaxPositionSize:
    def test_within_limit_allowed(self):
        guard = _make_guard(max_position_size=0.10)
        result = guard.check_risk(0.05)
        assert result.allowed is True

    def test_at_limit_allowed(self):
        guard = _make_guard(max_position_size=0.10)
        result = guard.check_risk(0.10)
        assert result.allowed is True

    def test_exceeds_limit_blocked(self):
        guard = _make_guard(max_position_size=0.10)
        result = guard.check_risk(0.20)
        assert result.allowed is False
        assert "max position size" in result.reason.lower()

    def test_blocked_result_has_sentinel_retcode_and_comment(self):
        executor = _make_mock_executor()
        guard = _make_guard(executor=executor, max_position_size=0.10)

        order_result = guard.open_market_order("EURUSD", "BUY", 0.20)

        assert order_result.success is False
        assert order_result.retcode == RISK_GUARD_RETCODE
        assert "Risk guard:" in order_result.comment


# ---------------------------------------------------------------------------
# Max open trades
# ---------------------------------------------------------------------------

class TestMaxOpenTrades:
    def test_under_limit_allowed(self):
        reader = _make_mock_reader(positions=[_make_position(ticket=1)])
        guard = _make_guard(reader=reader, max_open_trades=3)

        result = guard.check_risk(0.01)
        assert result.allowed is True

    def test_at_limit_blocked(self):
        positions = [
            _make_position(ticket=1),
            _make_position(ticket=2),
            _make_position(ticket=3),
        ]
        reader = _make_mock_reader(positions=positions)
        guard = _make_guard(reader=reader, max_open_trades=3)

        result = guard.check_risk(0.01)
        assert result.allowed is False
        assert "open positions" in result.reason.lower()

    def test_zero_positions_allowed(self):
        reader = _make_mock_reader(positions=[])
        guard = _make_guard(reader=reader, max_open_trades=3)

        result = guard.check_risk(0.01)
        assert result.allowed is True


# ---------------------------------------------------------------------------
# Max daily loss
# ---------------------------------------------------------------------------

class TestMaxDailyLoss:
    def test_no_loss_allowed(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        result = guard.check_risk(0.01)
        assert result.allowed is True

    def test_under_limit_allowed(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        # Simulate equity dropping by 50
        reader.get_account_info.return_value = _make_account_info(equity=9950.0)
        result = guard.check_risk(0.01)
        assert result.allowed is True

    def test_at_limit_blocked(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        # Equity dropped by exactly 100
        reader.get_account_info.return_value = _make_account_info(equity=9900.0)
        result = guard.check_risk(0.01)
        assert result.allowed is False
        assert "daily loss" in result.reason.lower()

    def test_over_limit_blocked(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        # Equity dropped by 150
        reader.get_account_info.return_value = _make_account_info(equity=9850.0)
        result = guard.check_risk(0.01)
        assert result.allowed is False

    def test_profit_day_allowed(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        # Equity went UP
        reader.get_account_info.return_value = _make_account_info(equity=10200.0)
        result = guard.check_risk(0.01)
        assert result.allowed is True


# ---------------------------------------------------------------------------
# Daily equity reset
# ---------------------------------------------------------------------------

class TestDailyEquityReset:
    def test_resets_on_new_utc_day(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        # Simulate equity dropped to 9850 (150 loss — would be blocked)
        reader.get_account_info.return_value = _make_account_info(equity=9850.0)

        # Force a new day
        yesterday = date(2024, 1, 1)
        guard._day_start_date = yesterday

        # check_risk should reset baseline to 9850, so loss is 0
        result = guard.check_risk(0.01)
        assert result.allowed is True
        assert guard._day_start_equity == 9850.0

    def test_does_not_reset_same_day(self):
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(reader=reader, max_daily_loss=100.0)

        original_equity = guard._day_start_equity
        original_date = guard._day_start_date

        # Equity dropped but same day — should NOT reset
        reader.get_account_info.return_value = _make_account_info(equity=9850.0)

        guard._maybe_reset_daily_baseline()
        assert guard._day_start_equity == original_equity
        assert guard._day_start_date == original_date


# ---------------------------------------------------------------------------
# Kill switch integration
# ---------------------------------------------------------------------------

class TestKillSwitchIntegration:
    def test_killed_blocks_opens(self):
        guard = _make_guard()
        guard.kill_switch._killed = True

        result = guard.check_risk(0.01)
        assert result.allowed is False
        assert "kill switch" in result.reason.lower()

    def test_killed_does_not_block_closes(self):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        guard = _make_guard(executor=executor)
        guard.kill_switch._killed = True

        result = guard.close_position(100001)
        assert result.success is True
        executor.close_position.assert_called_once_with(100001)

    def test_reset_allows_opens_again(self):
        guard = _make_guard()
        guard.kill_switch._killed = True

        blocked = guard.check_risk(0.01)
        assert blocked.allowed is False

        guard.kill_switch.reset()

        allowed = guard.check_risk(0.01)
        assert allowed.allowed is True


# ---------------------------------------------------------------------------
# open_market_order delegation
# ---------------------------------------------------------------------------

class TestOpenMarketOrder:
    def test_delegates_when_allowed(self):
        expected_result = _make_order_result(success=True)
        executor = _make_mock_executor(open_result=expected_result)
        guard = _make_guard(executor=executor)

        result = guard.open_market_order("EURUSD", "BUY", 0.01)

        assert result is expected_result
        executor.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01,
        )

    def test_passes_kwargs(self):
        expected_result = _make_order_result(success=True)
        executor = _make_mock_executor(open_result=expected_result)
        guard = _make_guard(executor=executor)

        guard.open_market_order(
            "EURUSD", "BUY", 0.01, magic=99999, comment="test",
        )

        executor.open_market_order.assert_called_once_with(
            "EURUSD", "BUY", 0.01, magic=99999, comment="test",
        )

    def test_returns_executor_result_on_success(self):
        expected_result = _make_order_result(
            success=True, order_ticket=55555, price=1.12345,
        )
        executor = _make_mock_executor(open_result=expected_result)
        guard = _make_guard(executor=executor)

        result = guard.open_market_order("EURUSD", "BUY", 0.01)
        assert result.success is True
        assert result.order_ticket == 55555
        assert result.price == 1.12345

    def test_returns_blocked_result_when_rejected(self):
        guard = _make_guard(max_position_size=0.10)

        result = guard.open_market_order("EURUSD", "BUY", 0.50)

        assert result.success is False
        assert result.retcode == RISK_GUARD_RETCODE
        assert "Risk guard:" in result.comment
        assert result.symbol == "EURUSD"
        assert result.volume == 0.50

    def test_logs_warning_on_block(self, caplog):
        guard = _make_guard(max_position_size=0.10)

        with caplog.at_level(logging.WARNING, logger="engine.risk_guard"):
            guard.open_market_order("EURUSD", "BUY", 0.50)

        assert "BLOCKED" in caplog.text
        assert "EURUSD" in caplog.text


# ---------------------------------------------------------------------------
# close_position delegation
# ---------------------------------------------------------------------------

class TestClosePosition:
    def test_always_delegates(self):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        guard = _make_guard(executor=executor)

        result = guard.close_position(100001)

        assert result is close_result
        executor.close_position.assert_called_once_with(100001)

    def test_passes_kwargs(self):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        guard = _make_guard(executor=executor)

        guard.close_position(100001, magic=99999, comment="closing")

        executor.close_position.assert_called_once_with(
            100001, magic=99999, comment="closing",
        )

    def test_never_blocked_even_when_kill_switch_active(self):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        guard = _make_guard(executor=executor)
        guard.kill_switch._killed = True

        result = guard.close_position(100001)
        assert result.success is True

    def test_never_blocked_when_daily_loss_exceeded(self):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        reader = _make_mock_reader(equity=10000.0)
        guard = _make_guard(executor=executor, reader=reader, max_daily_loss=100.0)

        # Equity dropped beyond limit
        reader.get_account_info.return_value = _make_account_info(equity=9800.0)

        result = guard.close_position(100001)
        assert result.success is True


# ---------------------------------------------------------------------------
# check_risk order
# ---------------------------------------------------------------------------

class TestCheckRiskOrder:
    def test_kill_switch_checked_first(self):
        """Even if volume is fine, kill switch blocks first."""
        guard = _make_guard(max_position_size=1.0)
        guard.kill_switch._killed = True

        result = guard.check_risk(0.01)
        assert result.allowed is False
        assert "kill switch" in result.reason.lower()

    def test_volume_before_positions(self):
        """Volume check runs before position count check."""
        reader = _make_mock_reader(positions=[])
        guard = _make_guard(reader=reader, max_position_size=0.10)

        result = guard.check_risk(0.50)
        assert result.allowed is False
        assert "max position size" in result.reason.lower()
        # Positions were NOT queried because volume failed first
        reader.get_positions.assert_not_called()

    def test_positions_before_daily_loss(self):
        """Position check runs before daily loss check."""
        positions = [_make_position(ticket=i) for i in range(3)]
        reader = _make_mock_reader(equity=10000.0, positions=positions)
        guard = _make_guard(
            reader=reader, max_position_size=1.0,
            max_open_trades=3, max_daily_loss=100.0,
        )

        result = guard.check_risk(0.01)
        assert result.allowed is False
        assert "open positions" in result.reason.lower()
        # get_account_info was called once during __init__ but should NOT
        # be called again during check_risk since positions blocked first.
        # (The init call is the only one.)
        assert reader.get_account_info.call_count == 1
