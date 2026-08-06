"""Tests for backtest.simulator — trade simulation logic.

All tests use synthetic signals and candle_closes dicts. No database,
no MT5, no pandas required.
"""

from datetime import datetime, timezone

import pytest

from backtest.simulator import (
    CandleBar, SimulatedTrade, TradeSimulator, _calculate_profit,
)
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


# ===========================================================================
# SL/TP Tests — use CandleBar OHLC data with distinct high/low
# ===========================================================================

def _ohlc(hours_and_bars: dict[int, tuple]) -> dict:
    """Build candle_ohlc dict from {hour: (open, high, low, close)} mapping."""
    return {_ts(h): CandleBar(*bar) for h, bar in hours_and_bars.items()}


def _closes_from_ohlc(ohlc: dict) -> dict:
    """Extract candle_closes dict from candle_ohlc dict."""
    return {ts: bar.close for ts, bar in ohlc.items()}


# ---------------------------------------------------------------------------
# TestStopLossLong
# ---------------------------------------------------------------------------

class TestStopLossLong:
    def test_buy_stopped_out(self):
        """BUY at 1.1000, SL=0.0050. Candle low hits 1.0950 → stop_loss."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry candle
            2: (1.0990, 1.1000, 1.0940, 1.0960),   # low <= SL level (1.0950)
            3: (1.0960, 1.0970, 1.0950, 1.0965),   # should not be reached
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.0965, end_time=_ts(3),
                         candle_ohlc=candle_ohlc)

        assert len(trades) == 1
        assert trades[0].close_reason == "stop_loss"
        assert trades[0].close_price == pytest.approx(1.0950)
        assert trades[0].close_time == _ts(2)


# ---------------------------------------------------------------------------
# TestStopLossShort
# ---------------------------------------------------------------------------

class TestStopLossShort:
    def test_sell_stopped_out(self):
        """SELL at 1.1000, SL=0.0050. Candle high hits 1.1050 → stop_loss."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry candle
            2: (1.1010, 1.1060, 1.1000, 1.1040),   # high >= SL level (1.1050)
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("SELL", 1)]

        trades = sim.run(signals, closes, end_price=1.1040, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert len(trades) == 1
        assert trades[0].close_reason == "stop_loss"
        assert trades[0].close_price == pytest.approx(1.1050)


# ---------------------------------------------------------------------------
# TestTakeProfitLong
# ---------------------------------------------------------------------------

class TestTakeProfitLong:
    def test_buy_takes_profit(self):
        """BUY at 1.1000, TP=0.0100. Candle high hits 1.1100 → take_profit."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry candle
            2: (1.1010, 1.1050, 1.1000, 1.1040),   # no hit yet
            3: (1.1040, 1.1110, 1.1030, 1.1090),   # high >= TP level (1.1100)
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1090, end_time=_ts(3),
                         candle_ohlc=candle_ohlc)

        assert len(trades) == 1
        assert trades[0].close_reason == "take_profit"
        assert trades[0].close_price == pytest.approx(1.1100)
        assert trades[0].close_time == _ts(3)


# ---------------------------------------------------------------------------
# TestTakeProfitShort
# ---------------------------------------------------------------------------

class TestTakeProfitShort:
    def test_sell_takes_profit(self):
        """SELL at 1.1000, TP=0.0100. Candle low hits 1.0900 → take_profit."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry candle
            2: (1.0990, 1.1000, 1.0890, 1.0920),   # low <= TP level (1.0900)
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("SELL", 1)]

        trades = sim.run(signals, closes, end_price=1.0920, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert len(trades) == 1
        assert trades[0].close_reason == "take_profit"
        assert trades[0].close_price == pytest.approx(1.0900)


# ---------------------------------------------------------------------------
# TestSLTPSameCandle
# ---------------------------------------------------------------------------

class TestSLTPSameCandle:
    def test_buy_both_hit_sl_wins_pessimistic(self):
        """BUY: both SL and TP hit, open between levels → SL wins."""
        # Entry at 1.1000, SL=0.0050 (level 1.0950), TP=0.0100 (level 1.1100)
        # Candle: open=1.1020 (between SL and TP), low=1.0940, high=1.1110
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1020, 1.1110, 1.0940, 1.1050),  # both levels breached
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "stop_loss"

    def test_buy_both_hit_open_past_tp(self):
        """BUY: both hit but open >= TP → TP wins (gapped through TP)."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1110, 1.1120, 1.0940, 1.1050),  # open >= TP level
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "take_profit"

    def test_buy_both_hit_open_past_sl(self):
        """BUY: both hit but open <= SL → SL wins (gapped through SL)."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.0940, 1.1120, 1.0930, 1.1050),  # open <= SL level
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "stop_loss"
        # Gap-through: exit at open (worse than SL level)
        assert trades[0].close_price == pytest.approx(1.0940)


# ---------------------------------------------------------------------------
# TestGapThroughSL
# ---------------------------------------------------------------------------

class TestGapThroughSL:
    def test_buy_gap_down_through_sl(self):
        """BUY: candle opens below SL level → fill at open (gap fill)."""
        # Entry at 1.1000, SL=0.0050 (SL level 1.0950)
        # Next candle opens at 1.0920 — gapped through SL
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.0920, 1.0930, 1.0910, 1.0925),
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.0925, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "stop_loss"
        # Exit at gap price (open), not SL level
        assert trades[0].close_price == pytest.approx(1.0920)

    def test_sell_gap_up_through_sl(self):
        """SELL: candle opens above SL level → fill at open."""
        # Entry at 1.1000, SL=0.0050 (SL level 1.1050)
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1080, 1.1090, 1.1070, 1.1085),
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("SELL", 1)]

        trades = sim.run(signals, closes, end_price=1.1085, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "stop_loss"
        assert trades[0].close_price == pytest.approx(1.1080)


# ---------------------------------------------------------------------------
# TestGapThroughTP
# ---------------------------------------------------------------------------

class TestGapThroughTP:
    def test_buy_gap_up_through_tp(self):
        """BUY: candle opens above TP level → fill at open (better than TP)."""
        # Entry at 1.1000, TP=0.0100 (TP level 1.1100)
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1120, 1.1130, 1.1110, 1.1125),
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1125, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "take_profit"
        # Fill at open (better than TP level)
        assert trades[0].close_price == pytest.approx(1.1120)


# ---------------------------------------------------------------------------
# TestSLTPNotHit
# ---------------------------------------------------------------------------

class TestSLTPNotHit:
    def test_price_in_range_closes_on_signal(self):
        """Price stays within SL/TP range → trade closes on signal."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry
            2: (1.1005, 1.1020, 1.0980, 1.1010),   # within range
            3: (1.1010, 1.1030, 1.0970, 1.1020),   # signal candle, still within
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        # SL=0.0050 (1.0950), TP=0.0100 (1.1100) — neither hit
        sim = TradeSimulator(volume=0.01, stop_loss=0.0050, take_profit=0.0100)
        signals = [_signal("BUY", 1), _signal("SELL", 3)]

        trades = sim.run(signals, closes, end_price=1.1020, end_time=_ts(3),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "signal"


# ---------------------------------------------------------------------------
# TestNoSLTP
# ---------------------------------------------------------------------------

class TestNoSLTP:
    def test_no_sl_tp_preserves_behavior(self):
        """Without SL/TP, behavior is identical to original."""
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1), _signal("SELL", 3)]
        closes = {_ts(1): 1.1000, _ts(3): 1.1020}

        trades = sim.run(signals, closes, end_price=1.0980, end_time=_ts(5))

        assert trades[0].close_reason == "signal"
        assert trades[1].close_reason == "forced"


# ---------------------------------------------------------------------------
# TestSLTPBeforeReversal
# ---------------------------------------------------------------------------

class TestSLTPBeforeReversal:
    def test_sl_before_next_signal_opens_fresh(self):
        """SL hits before next signal → closed, next signal opens fresh."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # BUY entry
            2: (1.0980, 1.0990, 1.0940, 1.0960),   # SL hit (level 1.0950)
            3: (1.0960, 1.0970, 1.0950, 1.0965),   # next signal candle
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1), _signal("BUY", 3)]

        trades = sim.run(signals, closes, end_price=1.0965, end_time=_ts(3),
                         candle_ohlc=candle_ohlc)

        # Trade 1: BUY stopped out at candle 2
        assert trades[0].close_reason == "stop_loss"
        # Trade 2: fresh BUY opened at signal 3, force-closed
        assert len(trades) == 2
        assert trades[1].close_reason == "forced"
        assert trades[1].open_price == pytest.approx(1.0965)


# ---------------------------------------------------------------------------
# TestSLTPOnSignalCandle
# ---------------------------------------------------------------------------

class TestSLTPOnSignalCandle:
    def test_sl_on_signal_candle_overrides_reversal(self):
        """SL triggers on the signal candle → close at SL, not signal close."""
        # BUY at 1.1000, SL=0.0050 (level 1.0950)
        # SELL signal at hour 2, but that candle's low hits SL
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry
            2: (1.0970, 1.0980, 1.0940, 1.0960),   # signal candle, low <= SL
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1), _signal("SELL", 2)]

        trades = sim.run(signals, closes, end_price=1.0960, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        # First trade: SL hit on signal candle (not reversal)
        assert trades[0].close_reason == "stop_loss"
        assert trades[0].close_price == pytest.approx(1.0950)
        # Second trade: SELL opened at signal candle's close
        assert len(trades) == 2
        assert trades[1].direction == 1


# ---------------------------------------------------------------------------
# TestSLTPAfterLastSignal
# ---------------------------------------------------------------------------

class TestSLTPAfterLastSignal:
    def test_sl_after_last_signal(self):
        """SL hits on candles after the final signal (before force-close)."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),  # entry
            2: (1.0990, 1.1000, 1.0980, 1.0985),   # fine
            3: (1.0980, 1.0985, 1.0940, 1.0945),   # SL hit
            4: (1.0945, 1.0950, 1.0930, 1.0940),   # after close
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.0940, end_time=_ts(4),
                         candle_ohlc=candle_ohlc)

        assert len(trades) == 1
        assert trades[0].close_reason == "stop_loss"
        assert trades[0].close_time == _ts(3)

    def test_tp_after_last_signal(self):
        """TP hits after last signal."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1010, 1.1050, 1.1000, 1.1040),
            3: (1.1040, 1.1110, 1.1030, 1.1090),  # TP hit (level 1.1100)
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1090, end_time=_ts(3),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "take_profit"
        assert trades[0].close_price == pytest.approx(1.1100)


# ---------------------------------------------------------------------------
# TestOnlyStopLoss
# ---------------------------------------------------------------------------

class TestOnlyStopLoss:
    def test_only_sl_no_tp(self):
        """Only SL set, TP never triggers even if price rises far."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.1010, 1.1200, 1.1000, 1.1190),  # huge rise, no TP
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.1190, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "forced"  # no SL hit, no TP, force-closed


# ---------------------------------------------------------------------------
# TestOnlyTakeProfit
# ---------------------------------------------------------------------------

class TestOnlyTakeProfit:
    def test_only_tp_no_sl(self):
        """Only TP set, SL never triggers even if price drops far."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.0990, 1.1000, 1.0800, 1.0810),  # huge drop, no SL
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("BUY", 1)]

        trades = sim.run(signals, closes, end_price=1.0810, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        assert trades[0].close_reason == "forced"  # no TP hit, no SL, force-closed


# ---------------------------------------------------------------------------
# TestSLTPValidation
# ---------------------------------------------------------------------------

class TestSLTPValidation:
    def test_zero_stop_loss_raises(self):
        with pytest.raises(ValueError, match="stop_loss must be > 0"):
            TradeSimulator(volume=0.01, stop_loss=0.0)

    def test_negative_stop_loss_raises(self):
        with pytest.raises(ValueError, match="stop_loss must be > 0"):
            TradeSimulator(volume=0.01, stop_loss=-0.001)

    def test_zero_take_profit_raises(self):
        with pytest.raises(ValueError, match="take_profit must be > 0"):
            TradeSimulator(volume=0.01, take_profit=0.0)

    def test_negative_take_profit_raises(self):
        with pytest.raises(ValueError, match="take_profit must be > 0"):
            TradeSimulator(volume=0.01, take_profit=-0.001)


# ---------------------------------------------------------------------------
# TestSLTPMissingOHLC
# ---------------------------------------------------------------------------

class TestSLTPMissingOHLC:
    def test_sl_set_no_ohlc_raises(self):
        """SL set but candle_ohlc not provided → ValueError."""
        sim = TradeSimulator(volume=0.01, stop_loss=0.0050)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        with pytest.raises(ValueError, match="candle_ohlc is required"):
            sim.run(signals, closes, end_price=1.1, end_time=_ts(5))

    def test_tp_set_no_ohlc_raises(self):
        sim = TradeSimulator(volume=0.01, take_profit=0.0100)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        with pytest.raises(ValueError, match="candle_ohlc is required"):
            sim.run(signals, closes, end_price=1.1, end_time=_ts(5))


# ---------------------------------------------------------------------------
# TestCloseReasonOnForceClose
# ---------------------------------------------------------------------------

class TestCloseReasonOnForceClose:
    def test_force_closed_has_forced_reason(self):
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}

        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))
        assert trades[0].close_reason == "forced"


# ---------------------------------------------------------------------------
# TestCloseReasonOnSignal
# ---------------------------------------------------------------------------

class TestCloseReasonOnSignal:
    def test_signal_closed_has_signal_reason(self):
        sim = TradeSimulator(volume=0.01)
        signals = [_signal("BUY", 1), _signal("SELL", 3)]
        closes = {_ts(1): 1.1000, _ts(3): 1.1020}

        trades = sim.run(signals, closes, end_price=1.0980, end_time=_ts(5))
        assert trades[0].close_reason == "signal"
        assert trades[1].close_reason == "forced"


# ---------------------------------------------------------------------------
# TestSpread
# ---------------------------------------------------------------------------

class TestSpread:
    def test_spread_reduces_profit(self):
        """Spread deducted from each trade's profit."""
        # Without spread
        sim_no = TradeSimulator(volume=0.10, point_value=100000.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}
        trades_no = sim_no.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # With spread = 0.00020 (2 pips)
        sim_sp = TradeSimulator(volume=0.10, point_value=100000.0, spread=0.00020)
        trades_sp = sim_sp.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # Cost = 0.00020 * 0.10 * 100000 = 2.0
        assert trades_no[0].profit == pytest.approx(50.0)
        assert trades_sp[0].profit == pytest.approx(48.0)

    def test_spread_on_sell(self):
        """Spread cost is the same for SELL direction."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0, spread=0.00020)
        signals = [_signal("SELL", 1)]
        closes = {_ts(1): 1.1000}
        trades = sim.run(signals, closes, end_price=1.0950, end_time=_ts(5))

        # Raw profit: (1.1000 - 1.0950) * 0.10 * 100000 = 50.0
        # Cost: 0.00020 * 0.10 * 100000 = 2.0
        assert trades[0].profit == pytest.approx(48.0)

    def test_spread_on_multiple_trades(self):
        """Each trade pays spread independently."""
        sim = TradeSimulator(volume=0.01, point_value=100000.0, spread=0.00020)
        signals = [_signal("BUY", 1), _signal("SELL", 2)]
        closes = {_ts(1): 1.1000, _ts(2): 1.1020}
        trades = sim.run(signals, closes, end_price=1.0980, end_time=_ts(5))

        # Trade 1: raw = 0.0020 * 0.01 * 100000 = 2.0, cost = 0.2 → 1.8
        # Trade 2: raw = 0.0040 * 0.01 * 100000 = 4.0, cost = 0.2 → 3.8
        assert len(trades) == 2
        assert trades[0].profit == pytest.approx(1.8)
        assert trades[1].profit == pytest.approx(3.8)

    def test_zero_spread_matches_original(self):
        """Spread=0 gives same result as no spread."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0, spread=0.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}
        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))
        assert trades[0].profit == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# TestCommission
# ---------------------------------------------------------------------------

class TestCommission:
    def test_commission_reduces_profit(self):
        """Commission deducted per trade, scaled by volume."""
        # commission_per_lot=7.0, volume=0.10 → cost = 7.0 * 0.10 = 0.70
        sim = TradeSimulator(volume=0.10, point_value=100000.0,
                             commission_per_lot=7.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}
        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # Raw profit: 50.0, commission: 0.70
        assert trades[0].profit == pytest.approx(49.30)

    def test_commission_plus_spread(self):
        """Both spread and commission stack."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0,
                             spread=0.00020, commission_per_lot=7.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}
        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))

        # Raw: 50.0, spread cost: 2.0, commission: 0.70 → 47.30
        assert trades[0].profit == pytest.approx(47.30)

    def test_zero_commission_matches_original(self):
        """commission_per_lot=0 gives same result as no commission."""
        sim = TradeSimulator(volume=0.10, point_value=100000.0,
                             commission_per_lot=0.0)
        signals = [_signal("BUY", 1)]
        closes = {_ts(1): 1.1000}
        trades = sim.run(signals, closes, end_price=1.1050, end_time=_ts(5))
        assert trades[0].profit == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# TestCostValidation
# ---------------------------------------------------------------------------

class TestCostValidation:
    def test_negative_spread_raises(self):
        with pytest.raises(ValueError, match="spread must be >= 0"):
            TradeSimulator(volume=0.01, spread=-0.001)

    def test_negative_commission_raises(self):
        with pytest.raises(ValueError, match="commission_per_lot must be >= 0"):
            TradeSimulator(volume=0.01, commission_per_lot=-1.0)


# ---------------------------------------------------------------------------
# TestCostWithSLTP
# ---------------------------------------------------------------------------

class TestCostWithSLTP:
    def test_spread_applied_on_sl_exit(self):
        """Spread cost is applied even when trade exits via stop-loss."""
        ohlc = {
            1: (1.1000, 1.1010, 1.0990, 1.1000),
            2: (1.0980, 1.0990, 1.0940, 1.0960),  # SL hit at 1.0950
        }
        candle_ohlc = _ohlc(ohlc)
        closes = _closes_from_ohlc(candle_ohlc)

        sim = TradeSimulator(volume=0.10, point_value=100000.0,
                             stop_loss=0.0050, spread=0.00020)
        signals = [_signal("BUY", 1)]
        trades = sim.run(signals, closes, end_price=1.0960, end_time=_ts(2),
                         candle_ohlc=candle_ohlc)

        # Raw: (1.0950 - 1.1000) * 0.10 * 100000 = -50.0
        # Spread cost: 0.00020 * 0.10 * 100000 = 2.0
        # Net: -52.0
        assert trades[0].close_reason == "stop_loss"
        assert trades[0].profit == pytest.approx(-52.0)
