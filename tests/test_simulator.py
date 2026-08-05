"""Tests for backtest.simulator — trade simulation logic.

All tests use synthetic signals and candle_closes dicts. No database,
no MT5, no pandas required.
"""

from datetime import datetime, timezone

import pytest

from backtest.simulator import SimulatedTrade, TradeSimulator, _calculate_profit
from strategy.ma_crossover import Signal


def _ts(hour: int) -> datetime:
    """Shorthand for UTC timestamps on 2024-01-01 at the given hour."""
    return datetime(2024, 1, 1, hour, tzinfo=timezone.utc)


def _signal(direction: str, hour: int) -> Signal:
    """Build a Signal at _ts(hour) with dummy MA values."""
    return Signal(signal=direction, fast_ma=0.0, slow_ma=0.0, timestamp=_ts(hour))


# ---------------------------------------------------------------------------
# TestSimulatedTrade
# ---------------------------------------------------------------------------

class TestSimulatedTrade:
    def test_frozen(self):
        """SimulatedTrade instances are immutable."""
        trade = SimulatedTrade(
            direction=0, volume=0.01, open_price=1.10, open_time=_ts(0),
            close_price=1.11, close_time=_ts(1), profit=0.01,
        )
        with pytest.raises(AttributeError):
            trade.profit = 999.0


# ---------------------------------------------------------------------------
# TestOpenBuy
# ---------------------------------------------------------------------------

class TestOpenBuy:
    def test_buy_with_no_position(self):
        """BUY with no position opens a trade, force-closed at end."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        assert len(trades) == 1
        assert trades[0].direction == 0
        assert trades[0].open_price == 1.1000
        assert trades[0].close_price == 1.1050


# ---------------------------------------------------------------------------
# TestOpenSell
# ---------------------------------------------------------------------------

class TestOpenSell:
    def test_sell_with_no_position(self):
        """SELL with no position opens a trade, force-closed at end."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("SELL", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.0950, end_time=_ts(5))

        assert len(trades) == 1
        assert trades[0].direction == 1
        assert trades[0].open_price == 1.1000
        assert trades[0].close_price == 1.0950


# ---------------------------------------------------------------------------
# TestSameDirectionNoOp
# ---------------------------------------------------------------------------

class TestSameDirectionNoOp:
    def test_two_buys_one_trade(self):
        """Two consecutive BUYs produce only 1 trade (force-closed at end)."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1), _signal("BUY", 2)]
        closes = {_ts(1): 1.1000, _ts(2): 1.1010}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        assert len(trades) == 1
        # Opened at the first signal, not the second
        assert trades[0].open_price == 1.1000


# ---------------------------------------------------------------------------
# TestConsecutiveSameDirection
# ---------------------------------------------------------------------------

class TestConsecutiveSameDirection:
    def test_buy_buy_sell_sell_buy(self):
        """BUY, BUY, SELL, SELL, BUY -> 3 trades."""
        sim = TradeSimulator(volume=0.01)
        signals = [
            _signal("BUY", 1),
            _signal("BUY", 2),   # no-op
            _signal("SELL", 3),  # closes BUY, opens SELL
            _signal("SELL", 4),  # no-op
            _signal("BUY", 5),   # closes SELL, opens BUY
        ]
        closes = {
            _ts(1): 1.1000, _ts(2): 1.1010, _ts(3): 1.1020,
            _ts(4): 1.1030, _ts(5): 1.1040,
        }

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(6))

        # Trade 1: BUY 1.1000 -> close at 1.1020 (reversal)
        # Trade 2: SELL 1.1020 -> close at 1.1040 (reversal)
        # Trade 3: BUY 1.1040 -> force-close at 1.1050
        assert len(trades) == 3


# ---------------------------------------------------------------------------
# TestReversal
# ---------------------------------------------------------------------------

class TestReversal:
    def test_buy_then_sell(self):
        """BUY then SELL closes the BUY and opens SELL."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1), _signal("SELL", 3)]
        closes = {_ts(1): 1.1000, _ts(3): 1.1020}

        trades = sim.run(signals, closes, end_price=1.0980, end_time=_ts(5))

        assert len(trades) == 2
        # First trade: BUY closed at reversal
        assert trades[0].direction == 0
        assert trades[0].open_price == 1.1000
        assert trades[0].close_price == 1.1020
        # Second trade: SELL force-closed at end
        assert trades[1].direction == 1
        assert trades[1].open_price == 1.1020
        assert trades[1].close_price == 1.0980


# ---------------------------------------------------------------------------
# TestProfitBuy
# ---------------------------------------------------------------------------

class TestProfitBuy:
    def test_buy_profit_calculation(self):
        """BUY profit = (close - open) * volume * point_value."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # (1.1050 - 1.1000) * 0.10 * 100000 = 50.0
        assert trades[0].profit == pytest.approx(50.0)

    def test_buy_loss(self):
        """BUY that loses money has negative profit."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.0950, end_time=_ts(5))

        # (1.0950 - 1.1000) * 0.10 * 100000 = -50.0
        assert trades[0].profit == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# TestProfitSell
# ---------------------------------------------------------------------------

class TestProfitSell:
    def test_sell_profit_calculation(self):
        """SELL profit = (open - close) * volume * point_value."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0)
        signals = [_signal("SELL", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.0950, end_time=_ts(5))

        # (1.1000 - 1.0950) * 0.10 * 100000 = 50.0
        assert trades[0].profit == pytest.approx(50.0)

    def test_sell_loss(self):
        """SELL that loses money has negative profit."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0)
        signals = [_signal("SELL", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # (1.1000 - 1.1050) * 0.10 * 100000 = -50.0
        assert trades[0].profit == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# TestForceClose
# ---------------------------------------------------------------------------

class TestForceClose:
    def test_open_position_force_closed_at_end(self):
        """Open position at end is force-closed at end_price/end_time."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        end_time = _ts(10)
        trades = sim.run(signals, closes, end_price=1.1100, end_time=end_time)

        assert len(trades) == 1
        assert trades[0].close_time == end_time
        assert trades[0].close_price == 1.1100


# ---------------------------------------------------------------------------
# TestEmptySignals
# ---------------------------------------------------------------------------

class TestEmptySignals:
    def test_no_signals_no_trades(self):
        """Empty signals list returns empty trades list."""
        sim = TradeSimulator(volume=0.01)
        trades = sim.run([], {}, end_price=1.0, end_time=_ts(0))
        assert trades == []


# ---------------------------------------------------------------------------
# TestSingleSignal
# ---------------------------------------------------------------------------

class TestSingleSignal:
    def test_one_signal_one_trade(self):
        """A single signal produces exactly one force-closed trade."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        assert len(trades) == 1
        assert trades[0].open_time == _ts(1)
        assert trades[0].close_time == _ts(5)


# ---------------------------------------------------------------------------
# TestMultipleReversals
# ---------------------------------------------------------------------------

class TestMultipleReversals:
    def test_buy_sell_buy_sell(self):
        """BUY->SELL->BUY->SELL = 4 trades (3 reversals + 1 force-close)."""
        sim = TradeSimulator(volume=0.01)
        signals = [
            _signal("BUY", 1),
            _signal("SELL", 2),
            _signal("BUY", 3),
            _signal("SELL", 4),
        ]
        closes = {
            _ts(1): 1.1000, _ts(2): 1.1020,
            _ts(3): 1.1010, _ts(4): 1.1030,
        }

        trades = sim.run(signals, closes, end_price=1.1040, end_time=_ts(5))

        assert len(trades) == 4
        # Directions alternate: BUY, SELL, BUY, SELL
        assert trades[0].direction == 0
        assert trades[1].direction == 1
        assert trades[2].direction == 0
        assert trades[3].direction == 1


# ---------------------------------------------------------------------------
# TestVolumeValidation
# ---------------------------------------------------------------------------

class TestVolumeValidation:
    def test_zero_volume_raises(self):
        with pytest.raises(ValueError, match="volume must be > 0"):
            TradeSimulator(volume=0.0)

    def test_negative_volume_raises(self):
        with pytest.raises(ValueError, match="volume must be > 0"):
            TradeSimulator(volume=-0.01)


# ---------------------------------------------------------------------------
# TestPointValueValidation
# ---------------------------------------------------------------------------

class TestPointValueValidation:
    def test_zero_point_value_raises(self):
        with pytest.raises(ValueError, match="point_value must be > 0"):
            TradeSimulator(volume=0.01, point_value=0.0)

    def test_negative_point_value_raises(self):
        with pytest.raises(ValueError, match="point_value must be > 0"):
            TradeSimulator(volume=0.01, point_value=-1.0)


# ---------------------------------------------------------------------------
# TestMissingTimestamp
# ---------------------------------------------------------------------------

class TestMissingTimestamp:
    def test_missing_timestamp_raises_keyerror(self):
        """Signal timestamp not in candle_closes raises KeyError."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1)]
        closes = {}  # no timestamps at all

        with pytest.raises(KeyError):
            sim.run(signals, closes, end_price=1.0, end_time=_ts(5))


# ---------------------------------------------------------------------------
# TestCalculateProfit
# ---------------------------------------------------------------------------

class TestCalculateProfit:
    def test_buy_profit(self):
        result = _calculate_profit(0, 1.1000, 1.1050, 0.10, 100000.0)
        assert result == pytest.approx(50.0)

    def test_sell_profit(self):
        result = _calculate_profit(1, 1.1000, 1.0950, 0.10, 100000.0)
        assert result == pytest.approx(50.0)

    def test_default_point_value(self):
        """With point_value=1.0, profit is in raw price terms."""
        result = _calculate_profit(0, 1.1000, 1.1050, 1.0, 1.0)
        assert result == pytest.approx(0.005)
