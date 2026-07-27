"""Tests for the candle scheduler — all mock-based, no MT5 required."""

from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest

from data.scheduler import CandleScheduler, get_fetch_interval, FETCH_INTERVALS


# -- get_fetch_interval -------------------------------------------------------

class TestGetFetchInterval:
    def test_known_timeframes_return_correct_values(self):
        assert get_fetch_interval("H1") == 300
        assert get_fetch_interval("D1") == 3600
        assert get_fetch_interval("M1") == 60

    def test_case_insensitive(self):
        assert get_fetch_interval("h1") == 300
        assert get_fetch_interval("d1") == 3600
        assert get_fetch_interval("m5") == 300

    def test_whitespace_stripped(self):
        assert get_fetch_interval("  H1  ") == 300

    def test_invalid_timeframe_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown timeframe"):
            get_fetch_interval("X99")

    def test_all_intervals_present(self):
        for tf, expected in FETCH_INTERVALS.items():
            assert get_fetch_interval(tf) == expected


# -- Config validation --------------------------------------------------------

class TestConfigValidation:
    @patch("data.scheduler.MT5Connection")
    def test_default_pairs_are_valid(self, mock_mt5_cls):
        # Should not raise — default SYNC_PAIRS all have valid timeframes.
        CandleScheduler()

    @patch("data.scheduler.MT5Connection")
    def test_custom_pairs_accepted(self, mock_mt5_cls):
        sched = CandleScheduler(sync_pairs=[("XAUUSD", "M15")])
        assert sched.sync_pairs == [("XAUUSD", "M15")]

    @patch("data.scheduler.MT5Connection")
    def test_invalid_timeframe_rejected(self, mock_mt5_cls):
        with pytest.raises(ValueError, match="Unknown timeframe"):
            CandleScheduler(sync_pairs=[("EURUSD", "NOPE")])

    @patch("data.scheduler.MT5Connection")
    def test_empty_pairs_list_accepted(self, mock_mt5_cls):
        sched = CandleScheduler(sync_pairs=[])
        assert sched.sync_pairs == []


# -- _ensure_connected --------------------------------------------------------

class TestEnsureConnected:
    @patch("data.scheduler.MT5Connection")
    def test_already_connected_returns_true_without_reconnect(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=True)

        sched = CandleScheduler(sync_pairs=[])
        result = sched._ensure_connected()

        assert result is True
        mock_mt5.connect.assert_not_called()

    @patch("data.scheduler.MT5Connection")
    def test_disconnected_triggers_reconnect_success(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=False)
        mock_mt5.connect.return_value = True

        sched = CandleScheduler(sync_pairs=[])
        result = sched._ensure_connected()

        assert result is True
        mock_mt5.connect.assert_called_once()

    @patch("data.scheduler.MT5Connection")
    def test_failed_reconnect_returns_false(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=False)
        mock_mt5.connect.return_value = False

        sched = CandleScheduler(sync_pairs=[])
        result = sched._ensure_connected()

        assert result is False

    @patch("data.scheduler.MT5Connection")
    def test_reconnect_exception_returns_false(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=False)
        mock_mt5.connect.side_effect = RuntimeError("crash")

        sched = CandleScheduler(sync_pairs=[])
        result = sched._ensure_connected()

        assert result is False


# -- _sync_one ----------------------------------------------------------------

class TestSyncOne:
    @patch("data.scheduler.MT5Connection")
    def test_calls_fetch_and_store_when_connected(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=True)

        sched = CandleScheduler(sync_pairs=[])
        sched._store = MagicMock()
        sched._store.fetch_and_store.return_value = pd.DataFrame({"a": [1, 2, 3]})

        sched._sync_one("EURUSD", "H1")

        sched._store.fetch_and_store.assert_called_once_with("EURUSD", "H1")

    @patch("data.scheduler.MT5Connection")
    def test_skips_when_disconnected(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=False)
        mock_mt5.connect.return_value = False

        sched = CandleScheduler(sync_pairs=[])
        sched._store = MagicMock()

        sched._sync_one("EURUSD", "H1")

        sched._store.fetch_and_store.assert_not_called()

    @patch("data.scheduler.MT5Connection")
    def test_reconnects_on_connection_drop(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=False)
        mock_mt5.connect.return_value = True

        sched = CandleScheduler(sync_pairs=[])
        sched._store = MagicMock()
        sched._store.fetch_and_store.return_value = pd.DataFrame({"a": [1]})

        sched._sync_one("EURUSD", "H1")

        mock_mt5.connect.assert_called_once()
        sched._store.fetch_and_store.assert_called_once()

    @patch("data.scheduler.MT5Connection")
    def test_exception_does_not_propagate(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=True)

        sched = CandleScheduler(sync_pairs=[])
        sched._store = MagicMock()
        sched._store.fetch_and_store.side_effect = RuntimeError("db broke")

        # Should not raise.
        sched._sync_one("EURUSD", "H1")

    @patch("data.scheduler.MT5Connection")
    def test_skips_when_store_is_none(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value
        type(mock_mt5).is_connected = PropertyMock(return_value=True)

        sched = CandleScheduler(sync_pairs=[])
        sched._store = None

        # Should not raise.
        sched._sync_one("EURUSD", "H1")


# -- stop / cleanup -----------------------------------------------------------

class TestStop:
    @patch("data.scheduler.MT5Connection")
    def test_cleans_up_all_resources(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value

        sched = CandleScheduler(sync_pairs=[])
        sched._store = MagicMock()
        sched._scheduler = MagicMock()

        sched.stop()

        sched._scheduler is None  # cleared
        mock_mt5.disconnect.assert_called_once()

    @patch("data.scheduler.MT5Connection")
    def test_handles_none_scheduler_gracefully(self, mock_mt5_cls):
        mock_mt5 = mock_mt5_cls.return_value

        sched = CandleScheduler(sync_pairs=[])
        sched._scheduler = None
        sched._store = None

        # Should not raise.
        sched.stop()
        mock_mt5.disconnect.assert_called_once()

    @patch("data.scheduler.MT5Connection")
    def test_stop_sets_stop_event(self, mock_mt5_cls):
        sched = CandleScheduler(sync_pairs=[])

        assert not sched._stop_event.is_set()
        sched.stop()
        assert sched._stop_event.is_set()
