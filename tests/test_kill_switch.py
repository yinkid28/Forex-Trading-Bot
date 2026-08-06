"""Tests for the KillSwitch — mock executor and account state reader."""

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from engine.account_state import Position
from engine.order_executor import OrderResult
from engine.risk_guard import (
    FlattenReport,
    FlattenResult,
    KillSwitch,
)

from datetime import datetime, timezone


@pytest.fixture
def kill_file(tmp_path):
    """Temporary kill switch file path for testing."""
    return tmp_path / "kill.switch"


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


def _make_mock_executor(close_result=None):
    executor = MagicMock()
    if close_result is not None:
        executor.close_position.return_value = close_result
    return executor


def _make_mock_reader(positions=None):
    reader = MagicMock()
    reader.get_positions.return_value = positions or []
    return reader


# ---------------------------------------------------------------------------
# FlattenResult and FlattenReport dataclasses
# ---------------------------------------------------------------------------

class TestFlattenResultAndReport:
    def test_flatten_result_frozen(self):
        result = FlattenResult(
            ticket=100001, symbol="EURUSD", success=True,
            order_result=None, error="",
        )
        with pytest.raises(AttributeError):
            result.success = False

    def test_flatten_report_frozen(self):
        report = FlattenReport(
            total_positions=1, closed_count=1, failed_count=0,
            results=[], all_closed=True,
        )
        with pytest.raises(AttributeError):
            report.all_closed = False

    def test_all_closed_true_when_no_failures(self):
        report = FlattenReport(
            total_positions=2, closed_count=2, failed_count=0,
            results=[], all_closed=True,
        )
        assert report.all_closed is True

    def test_all_closed_false_when_failures(self):
        report = FlattenReport(
            total_positions=2, closed_count=1, failed_count=1,
            results=[], all_closed=False,
        )
        assert report.all_closed is False

    def test_counts_correct(self):
        r1 = FlattenResult(
            ticket=1, symbol="EURUSD", success=True,
            order_result=None, error="",
        )
        r2 = FlattenResult(
            ticket=2, symbol="GBPUSD", success=False,
            order_result=None, error="fail",
        )
        report = FlattenReport(
            total_positions=2, closed_count=1, failed_count=1,
            results=[r1, r2], all_closed=False,
        )
        assert report.total_positions == 2
        assert report.closed_count == 1
        assert report.failed_count == 1
        assert len(report.results) == 2


# ---------------------------------------------------------------------------
# KillSwitch activation
# ---------------------------------------------------------------------------

class TestKillSwitchActivation:
    def test_flag_set_before_closing(self, kill_file):
        """The kill flag must be True before close_position is called."""
        executor = MagicMock()
        reader = _make_mock_reader(positions=[_make_position(ticket=1)])

        flag_values_during_close = []

        ks = KillSwitch(executor, reader, kill_file=kill_file)

        def capture_flag(*args, **kwargs):
            flag_values_during_close.append(ks.is_killed)
            return _make_order_result(success=True)

        executor.close_position.side_effect = capture_flag

        ks.activate()

        assert flag_values_during_close == [True]

    def test_no_positions_returns_empty_report(self, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        report = ks.activate()

        assert report.total_positions == 0
        assert report.closed_count == 0
        assert report.failed_count == 0
        assert report.results == []
        assert report.all_closed is True
        executor.close_position.assert_not_called()

    def test_single_position_closed(self, kill_file):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        reader = _make_mock_reader(positions=[_make_position(ticket=1)])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        report = ks.activate()

        assert report.total_positions == 1
        assert report.closed_count == 1
        assert report.failed_count == 0
        assert report.all_closed is True
        assert report.results[0].ticket == 1
        assert report.results[0].success is True

    def test_multiple_positions_all_closed(self, kill_file):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        pos1 = _make_position(ticket=1, symbol="EURUSD")
        pos2 = _make_position(ticket=2, symbol="GBPUSD")
        pos3 = _make_position(ticket=3, symbol="USDJPY")
        reader = _make_mock_reader(positions=[pos1, pos2, pos3])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        report = ks.activate()

        assert report.total_positions == 3
        assert report.closed_count == 3
        assert report.failed_count == 0
        assert report.all_closed is True
        assert executor.close_position.call_count == 3

    def test_partial_failure_continues_closing_others(self, kill_file):
        executor = MagicMock()
        success_result = _make_order_result(success=True)
        fail_result = _make_order_result(success=False, retcode=10016,
                                         comment="Market closed")

        # First succeeds, second fails, third succeeds
        executor.close_position.side_effect = [
            success_result, fail_result, success_result,
        ]

        pos1 = _make_position(ticket=1, symbol="EURUSD")
        pos2 = _make_position(ticket=2, symbol="GBPUSD")
        pos3 = _make_position(ticket=3, symbol="USDJPY")
        reader = _make_mock_reader(positions=[pos1, pos2, pos3])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        report = ks.activate()

        assert report.total_positions == 3
        assert report.closed_count == 2
        assert report.failed_count == 1
        assert report.all_closed is False
        # All three positions were attempted
        assert executor.close_position.call_count == 3

    def test_exception_during_close_caught_and_recorded(self, kill_file):
        executor = MagicMock()
        success_result = _make_order_result(success=True)

        # First raises, second succeeds
        executor.close_position.side_effect = [
            RuntimeError("MT5 connection lost"),
            success_result,
        ]

        pos1 = _make_position(ticket=1, symbol="EURUSD")
        pos2 = _make_position(ticket=2, symbol="GBPUSD")
        reader = _make_mock_reader(positions=[pos1, pos2])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        report = ks.activate()

        assert report.total_positions == 2
        assert report.closed_count == 1
        assert report.failed_count == 1
        assert report.all_closed is False
        # The exception is recorded in the result
        assert report.results[0].success is False
        assert report.results[0].order_result is None
        assert "MT5 connection lost" in report.results[0].error
        # Second position still attempted and succeeded
        assert report.results[1].success is True


# ---------------------------------------------------------------------------
# KillSwitch state
# ---------------------------------------------------------------------------

class TestKillSwitchState:
    def test_not_killed_initially(self, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader()

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        assert ks.is_killed is False

    def test_killed_after_activation(self, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()
        assert ks.is_killed is True

    def test_sticky_after_activation(self, kill_file):
        """Kill flag stays True even after all positions are closed."""
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        reader = _make_mock_reader(positions=[_make_position()])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()

        # Flag stays on — manual reset required
        assert ks.is_killed is True

    def test_reset_clears_flag(self, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()
        assert ks.is_killed is True

        ks.reset()
        assert ks.is_killed is False

    def test_can_reactivate_after_reset(self, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()
        ks.reset()
        assert ks.is_killed is False

        ks.activate()
        assert ks.is_killed is True


# ---------------------------------------------------------------------------
# KillSwitch logging
# ---------------------------------------------------------------------------

class TestKillSwitchLogging:
    def test_critical_on_activation(self, caplog, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        with caplog.at_level(logging.CRITICAL, logger="engine.risk_guard"):
            ks.activate()

        assert "KILL SWITCH ACTIVATED" in caplog.text

    def test_critical_on_all_closed(self, caplog, kill_file):
        close_result = _make_order_result(success=True)
        executor = _make_mock_executor(close_result=close_result)
        reader = _make_mock_reader(positions=[_make_position()])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        with caplog.at_level(logging.CRITICAL, logger="engine.risk_guard"):
            ks.activate()

        assert "closed successfully" in caplog.text

    def test_critical_on_partial_failure(self, caplog, kill_file):
        executor = MagicMock()
        executor.close_position.side_effect = [
            _make_order_result(success=True),
            _make_order_result(success=False, retcode=10016),
        ]
        reader = _make_mock_reader(positions=[
            _make_position(ticket=1),
            _make_position(ticket=2),
        ])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        with caplog.at_level(logging.CRITICAL, logger="engine.risk_guard"):
            ks.activate()

        assert "FAILED" in caplog.text
        assert "manual intervention" in caplog.text

    def test_warning_on_reset(self, caplog, kill_file):
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()

        with caplog.at_level(logging.WARNING, logger="engine.risk_guard"):
            ks.reset()

        assert "RESET" in caplog.text


# ---------------------------------------------------------------------------
# KillSwitch persistence
# ---------------------------------------------------------------------------

class TestKillSwitchPersistence:
    def test_file_created_on_activate(self, kill_file):
        """Activate writes the kill switch file."""
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()

        assert kill_file.exists()
        contents = kill_file.read_text()
        assert "activated:" in contents

    def test_file_deleted_on_reset(self, kill_file):
        """Reset removes the kill switch file."""
        executor = _make_mock_executor()
        reader = _make_mock_reader(positions=[])

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.activate()
        assert kill_file.exists()

        ks.reset()
        assert not kill_file.exists()

    def test_killed_on_startup_when_file_exists(self, kill_file):
        """KillSwitch reads file on construction — starts killed."""
        kill_file.write_text("activated: 2024-01-01T00:00:00+00:00\n")

        executor = _make_mock_executor()
        reader = _make_mock_reader()

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        assert ks.is_killed is True

    def test_not_killed_on_startup_when_no_file(self, kill_file):
        """No file on startup means not killed."""
        assert not kill_file.exists()

        executor = _make_mock_executor()
        reader = _make_mock_reader()

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        assert ks.is_killed is False

    def test_reset_without_file_no_error(self, kill_file):
        """Reset when no file exists doesn't raise."""
        executor = _make_mock_executor()
        reader = _make_mock_reader()

        ks = KillSwitch(executor, reader, kill_file=kill_file)
        ks.reset()  # no file, no error
        assert ks.is_killed is False

    def test_startup_log_when_file_found(self, kill_file, caplog):
        """CRITICAL log on startup when kill file exists."""
        kill_file.write_text("activated: 2024-01-01T00:00:00+00:00\n")

        executor = _make_mock_executor()
        reader = _make_mock_reader()

        with caplog.at_level(logging.CRITICAL, logger="engine.risk_guard"):
            KillSwitch(executor, reader, kill_file=kill_file)

        assert "Kill switch file found on startup" in caplog.text
