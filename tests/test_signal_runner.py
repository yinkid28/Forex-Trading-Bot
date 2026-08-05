"""Tests for SignalRunner — all synthetic data, no MT5.

Uses small periods (fast=3, slow=5) so test DataFrames stay small.
Uses tmp_path for SQLite (same pattern as test_candle_store.py).
"""

import logging
import threading
from unittest.mock import patch

import pandas as pd
import pytest

from data.candle_store import CandleStore
from strategy.ma_crossover import MACrossoverStrategy, Signal
from strategy.signal_runner import SignalRunner


FAST = 3
SLOW = 5


@pytest.fixture
def store(tmp_path):
    """Create a CandleStore backed by a temporary database."""
    db = tmp_path / "test_candles.db"
    s = CandleStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def strategy():
    return MACrossoverStrategy(fast_period=FAST, slow_period=SLOW)


@pytest.fixture
def runner(store, strategy):
    return SignalRunner(store, strategy, "EURUSD", "H1")


def _save_candles(store, closes, start="2024-01-01", freq="h"):
    """Build a candle DataFrame from closes and save to store."""
    n = len(closes)
    times = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [100] * n,
        "spread": [2] * n,
        "real_volume": [0] * n,
    }, index=times)
    df.index.name = "time"
    store.save(df, "EURUSD", "H1")
    return df


# ---------------------------------------------------------------------------
# TestScan
# ---------------------------------------------------------------------------

class TestScan:
    def test_buy_detected(self, store, runner):
        """A clear upward crossover produces a BUY signal."""
        # Flat at 1.0 for slow period, then a jump to push fast above slow
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        _save_candles(store, closes)

        signals = runner.scan()
        buy_signals = [s for s in signals if s.signal == "BUY"]
        assert len(buy_signals) >= 1

    def test_sell_detected(self, store, runner):
        """A clear downward crossover produces a SELL signal."""
        # High values then a drop
        closes = [2.0] * (SLOW + 1) + [1.5, 1.0, 0.5]
        _save_candles(store, closes)

        signals = runner.scan()
        sell_signals = [s for s in signals if s.signal == "SELL"]
        assert len(sell_signals) >= 1

    def test_flat_data_returns_empty(self, store, runner):
        """Flat prices produce no crossovers."""
        closes = [1.0] * 20
        _save_candles(store, closes)

        signals = runner.scan()
        assert signals == []

    def test_only_buy_sell_returned(self, store, runner):
        """scan() never returns HOLD signals."""
        # Mix: flat then up then down
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)

        signals = runner.scan()
        for sig in signals:
            assert sig.signal in ("BUY", "SELL")

    def test_chronological_order(self, store, runner):
        """Signals are returned in chronological order."""
        # Up then back down — should get BUY followed by SELL
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)

        signals = runner.scan()
        if len(signals) >= 2:
            for i in range(len(signals) - 1):
                assert signals[i].timestamp <= signals[i + 1].timestamp

    def test_start_end_filters(self, store, runner):
        """scan() respects start/end date filters."""
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        _save_candles(store, closes, start="2024-01-01")

        # Filter to only the first few hours — should miss the crossover
        signals = runner.scan(
            start="2024-01-01T00:00:00",
            end="2024-01-01T03:00:00",
        )
        # Only 4 candles, less than SLOW+1=6, so no signals possible
        assert signals == []

    def test_returns_signal_instances(self, store, runner):
        """Each item in the result is a Signal dataclass."""
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        _save_candles(store, closes)

        signals = runner.scan()
        for sig in signals:
            assert isinstance(sig, Signal)
            assert hasattr(sig, "signal")
            assert hasattr(sig, "fast_ma")
            assert hasattr(sig, "slow_ma")
            assert hasattr(sig, "timestamp")


# ---------------------------------------------------------------------------
# TestScanEdgeCases
# ---------------------------------------------------------------------------

class TestScanEdgeCases:
    def test_too_few_candles_returns_empty(self, store, runner):
        """Less than slow_period + 1 candles returns []."""
        closes = [1.0] * SLOW  # exactly slow_period, need slow_period + 1
        _save_candles(store, closes)

        signals = runner.scan()
        assert signals == []

    def test_empty_store_returns_empty(self, runner):
        """No data at all returns []."""
        signals = runner.scan()
        assert signals == []

    def test_exactly_minimum_rows_works(self, store, runner):
        """Exactly slow_period + 1 rows can produce signals if there's a crossover."""
        # Need to craft data where a crossover happens at exactly the last pair
        # With fast=3, slow=5, need 6 rows
        # Rows 0-4 have close=1.0, row 5 jumps to 2.0
        # sma_3 at row 5 = (1.0 + 1.0 + 2.0)/3 = 1.333
        # sma_5 at row 5 = (1.0 + 1.0 + 1.0 + 1.0 + 2.0)/5 = 1.2
        # sma_3 at row 4 = (1.0 + 1.0 + 1.0)/3 = 1.0
        # sma_5 at row 4 = (1.0 + 1.0 + 1.0 + 1.0 + 1.0)/5 = 1.0
        # Row 4: fast(1.0) <= slow(1.0), Row 5: fast(1.333) > slow(1.2) → BUY
        closes = [1.0] * (SLOW) + [2.0]
        assert len(closes) == SLOW + 1
        _save_candles(store, closes)

        signals = runner.scan()
        # Should get a BUY signal
        assert len(signals) == 1
        assert signals[0].signal == "BUY"


# ---------------------------------------------------------------------------
# TestLatest
# ---------------------------------------------------------------------------

class TestLatest:
    def test_returns_signal(self, store, runner):
        """latest() returns a Signal instance."""
        closes = [1.0] * 20
        _save_candles(store, closes)

        sig = runner.latest()
        assert isinstance(sig, Signal)

    def test_hold_on_flat(self, store, runner):
        """Flat data produces a HOLD signal."""
        closes = [1.0] * 20
        _save_candles(store, closes)

        sig = runner.latest()
        assert sig.signal == "HOLD"

    def test_too_few_candles_raises(self, store, runner):
        """Not enough data raises ValueError."""
        closes = [1.0] * 3  # less than SLOW + 1 = 6
        _save_candles(store, closes)

        with pytest.raises(ValueError):
            runner.latest()

    def test_empty_store_raises(self, runner):
        """No data at all raises ValueError."""
        with pytest.raises(ValueError):
            runner.latest()

    def test_timestamp_matches_last_candle(self, store, runner):
        """Signal timestamp should match the last candle."""
        closes = [1.0] * 20
        _save_candles(store, closes, start="2024-06-01")

        sig = runner.latest()
        # The last candle is at 2024-06-01 + 19 hours
        expected_ts = pd.Timestamp("2024-06-01 19:00:00", tz="UTC")
        assert sig.timestamp == expected_ts


# ---------------------------------------------------------------------------
# TestWatch
# ---------------------------------------------------------------------------

class TestWatch:
    def test_stops_on_event(self, store, runner):
        """watch() exits when stop_event is set."""
        closes = [1.0] * 20
        _save_candles(store, closes)

        stop = threading.Event()
        # Set the stop event immediately so it exits after one tick
        stop.set()

        # Should return without hanging
        runner.watch(interval=1, stop_event=stop)

    def test_logs_on_new_candle(self, store, runner, caplog):
        """watch() logs when it evaluates a candle."""
        closes = [1.0] * 20
        _save_candles(store, closes)

        stop = threading.Event()
        stop.set()

        with caplog.at_level(logging.DEBUG, logger="strategy.signal_runner"):
            runner.watch(interval=1, stop_event=stop)

        # Should have logged the watch start and a signal
        assert "Watching" in caplog.text

    def test_handles_empty_store(self, runner):
        """watch() survives when the store has no data."""
        stop = threading.Event()
        stop.set()

        # Should not raise — ValueError is caught internally
        runner.watch(interval=1, stop_event=stop)


# ---------------------------------------------------------------------------
# TestScanPerformance
# ---------------------------------------------------------------------------

class TestScanPerformance:
    def test_add_sma_called_once(self, store, runner):
        """scan() computes SMAs once, not per slice."""
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        _save_candles(store, closes)

        with patch("strategy.signal_runner.add_sma", wraps=__import__(
            "data.indicators", fromlist=["add_sma"]
        ).add_sma) as mock_sma:
            runner.scan()
            assert mock_sma.call_count == 1
