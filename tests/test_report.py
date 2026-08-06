"""Tests for backtest.report — metrics computation from simulated trades."""

from datetime import datetime, timezone

import pytest

from backtest.report import BacktestReport, EquityPoint, build_report
from backtest.simulator import SimulatedTrade


def _ts(hour: int) -> datetime:
    return datetime(2024, 1, 1, hour, tzinfo=timezone.utc)


def _trade(direction: int, open_price: float, close_price: float,
           open_hour: int, close_hour: int, profit: float) -> SimulatedTrade:
    """Helper to build a SimulatedTrade with fixed volume."""
    return SimulatedTrade(
        direction=direction, volume=0.01,
        open_price=open_price, close_price=close_price,
        open_time=_ts(open_hour), close_time=_ts(close_hour),
        profit=profit,
    )


_COMMON_KWARGS = dict(
    symbol="EURUSD", timeframe="H1",
    start=_ts(0), end=_ts(23),
    fast_period=20, slow_period=50,
    volume=0.01, point_value=1.0,
)


# ---------------------------------------------------------------------------
# TestBacktestReportFrozen
# ---------------------------------------------------------------------------

class TestBacktestReportFrozen:
    def test_immutable(self):
        report = build_report([], **_COMMON_KWARGS)
        with pytest.raises(AttributeError):
            report.total_pnl = 999.0


# ---------------------------------------------------------------------------
# TestEquityPointFrozen
# ---------------------------------------------------------------------------

class TestEquityPointFrozen:
    def test_immutable(self):
        pt = EquityPoint(timestamp=_ts(0), cumulative_pnl=0.0)
        with pytest.raises(AttributeError):
            pt.cumulative_pnl = 999.0


# ---------------------------------------------------------------------------
# TestEmptyTrades
# ---------------------------------------------------------------------------

class TestEmptyTrades:
    def test_all_zeros(self):
        report = build_report([], **_COMMON_KWARGS)

        assert report.total_trades == 0
        assert report.winning_trades == 0
        assert report.losing_trades == 0
        assert report.win_rate == 0.0
        assert report.total_pnl == 0.0
        assert report.average_pnl == 0.0
        assert report.largest_win == 0.0
        assert report.largest_loss == 0.0
        assert report.gross_wins == 0.0
        assert report.gross_losses == 0.0
        assert report.profit_factor == 0.0
        assert report.max_drawdown == 0.0
        assert report.equity_curve == []
        assert report.trades == []


# ---------------------------------------------------------------------------
# TestSingleWin
# ---------------------------------------------------------------------------

class TestSingleWin:
    def test_single_winning_trade(self):
        trades = [_trade(0, 1.1000, 1.1050, 1, 5, profit=100.0)]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.total_trades == 1
        assert report.winning_trades == 1
        assert report.losing_trades == 0
        assert report.win_rate == pytest.approx(1.0)
        assert report.total_pnl == pytest.approx(100.0)
        assert report.average_pnl == pytest.approx(100.0)
        assert report.largest_win == pytest.approx(100.0)
        assert report.largest_loss == 0.0
        assert report.profit_factor == float("inf")
        assert report.max_drawdown == 0.0


# ---------------------------------------------------------------------------
# TestSingleLoss
# ---------------------------------------------------------------------------

class TestSingleLoss:
    def test_single_losing_trade(self):
        trades = [_trade(0, 1.1000, 1.0950, 1, 5, profit=-50.0)]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.total_trades == 1
        assert report.winning_trades == 0
        assert report.losing_trades == 1
        assert report.win_rate == pytest.approx(0.0)
        assert report.total_pnl == pytest.approx(-50.0)
        assert report.profit_factor == 0.0


# ---------------------------------------------------------------------------
# TestMixedTrades
# ---------------------------------------------------------------------------

class TestMixedTrades:
    def test_correct_counts_and_pnl(self):
        trades = [
            _trade(0, 1.10, 1.12, 1, 2, profit=100.0),   # win
            _trade(1, 1.12, 1.13, 2, 3, profit=-50.0),    # loss
            _trade(0, 1.13, 1.15, 3, 4, profit=80.0),     # win
            _trade(1, 1.15, 1.16, 4, 5, profit=-30.0),    # loss
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.total_trades == 4
        assert report.winning_trades == 2
        assert report.losing_trades == 2
        assert report.win_rate == pytest.approx(0.5)
        assert report.total_pnl == pytest.approx(100.0)
        assert report.average_pnl == pytest.approx(25.0)
        assert report.largest_win == pytest.approx(100.0)
        assert report.largest_loss == pytest.approx(-50.0)
        assert report.gross_wins == pytest.approx(180.0)
        assert report.gross_losses == pytest.approx(-80.0)


# ---------------------------------------------------------------------------
# TestMaxDrawdown
# ---------------------------------------------------------------------------

class TestMaxDrawdown:
    def test_known_sequence(self):
        """win 100, lose 80, win 50 -> drawdown = 80."""
        trades = [
            _trade(0, 1.10, 1.11, 1, 2, profit=100.0),
            _trade(1, 1.11, 1.12, 2, 3, profit=-80.0),
            _trade(0, 1.12, 1.13, 3, 4, profit=50.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        # Cumulative: 100, 20, 70
        # Peak:       100, 100, 100
        # Drawdown:   0,   80,  30
        assert report.max_drawdown == pytest.approx(80.0)


class TestMaxDrawdownNoDrawdown:
    def test_only_wins(self):
        """Only winning trades -> max_drawdown = 0."""
        trades = [
            _trade(0, 1.10, 1.11, 1, 2, profit=50.0),
            _trade(0, 1.11, 1.12, 2, 3, profit=30.0),
            _trade(0, 1.12, 1.13, 3, 4, profit=20.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.max_drawdown == 0.0


# ---------------------------------------------------------------------------
# TestProfitFactor
# ---------------------------------------------------------------------------

class TestProfitFactor:
    def test_gross_wins_over_gross_losses(self):
        trades = [
            _trade(0, 1.10, 1.11, 1, 2, profit=200.0),
            _trade(1, 1.11, 1.12, 2, 3, profit=-100.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        # 200 / 100 = 2.0
        assert report.profit_factor == pytest.approx(2.0)

    def test_no_losses_gives_inf(self):
        trades = [_trade(0, 1.10, 1.11, 1, 2, profit=100.0)]
        report = build_report(trades, **_COMMON_KWARGS)
        assert report.profit_factor == float("inf")

    def test_no_wins_gives_zero(self):
        trades = [_trade(0, 1.10, 1.09, 1, 2, profit=-100.0)]
        report = build_report(trades, **_COMMON_KWARGS)
        assert report.profit_factor == 0.0

    def test_no_trades_gives_zero(self):
        report = build_report([], **_COMMON_KWARGS)
        assert report.profit_factor == 0.0


# ---------------------------------------------------------------------------
# TestEquityCurve
# ---------------------------------------------------------------------------

class TestEquityCurve:
    def test_correct_length_and_values(self):
        trades = [
            _trade(0, 1.10, 1.11, 1, 2, profit=100.0),
            _trade(1, 1.11, 1.12, 2, 3, profit=-30.0),
            _trade(0, 1.12, 1.13, 3, 4, profit=50.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert len(report.equity_curve) == 3
        assert report.equity_curve[0].cumulative_pnl == pytest.approx(100.0)
        assert report.equity_curve[1].cumulative_pnl == pytest.approx(70.0)
        assert report.equity_curve[2].cumulative_pnl == pytest.approx(120.0)

    def test_timestamps_match_trade_close_times(self):
        trades = [
            _trade(0, 1.10, 1.11, 1, 3, profit=100.0),
            _trade(0, 1.11, 1.12, 3, 6, profit=50.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.equity_curve[0].timestamp == _ts(3)
        assert report.equity_curve[1].timestamp == _ts(6)

    def test_empty_trades_empty_curve(self):
        report = build_report([], **_COMMON_KWARGS)
        assert report.equity_curve == []


# ---------------------------------------------------------------------------
# TestBreakEvenTrade
# ---------------------------------------------------------------------------

class TestBreakEvenTrade:
    def test_zero_profit_not_counted_as_win_or_loss(self):
        """A trade with profit=0 is neither a win nor a loss."""
        trades = [_trade(0, 1.10, 1.10, 1, 2, profit=0.0)]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.total_trades == 1
        assert report.winning_trades == 0
        assert report.losing_trades == 0
        assert report.win_rate == 0.0


def _trade_with_reason(direction: int, open_price: float, close_price: float,
                       open_hour: int, close_hour: int, profit: float,
                       close_reason: str) -> SimulatedTrade:
    """Helper to build a SimulatedTrade with a specific close_reason."""
    return SimulatedTrade(
        direction=direction, volume=0.01,
        open_price=open_price, close_price=close_price,
        open_time=_ts(open_hour), close_time=_ts(close_hour),
        profit=profit, close_reason=close_reason,
    )


# ---------------------------------------------------------------------------
# TestCloseReasonCounts
# ---------------------------------------------------------------------------

class TestCloseReasonCounts:
    def test_all_signal_closes(self):
        """All trades closed by signal -> signal_closes == total."""
        trades = [
            _trade_with_reason(0, 1.10, 1.11, 1, 2, 100.0, "signal"),
            _trade_with_reason(1, 1.11, 1.10, 2, 3, 100.0, "signal"),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.signal_closes == 2
        assert report.sl_closes == 0
        assert report.tp_closes == 0
        assert report.forced_closes == 0

    def test_all_stop_loss_closes(self):
        """All trades closed by stop-loss."""
        trades = [
            _trade_with_reason(0, 1.10, 1.09, 1, 2, -100.0, "stop_loss"),
            _trade_with_reason(1, 1.11, 1.12, 3, 4, -100.0, "stop_loss"),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.signal_closes == 0
        assert report.sl_closes == 2
        assert report.tp_closes == 0
        assert report.forced_closes == 0

    def test_all_take_profit_closes(self):
        """All trades closed by take-profit."""
        trades = [
            _trade_with_reason(0, 1.10, 1.12, 1, 2, 200.0, "take_profit"),
            _trade_with_reason(1, 1.12, 1.10, 3, 4, 200.0, "take_profit"),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.signal_closes == 0
        assert report.sl_closes == 0
        assert report.tp_closes == 2
        assert report.forced_closes == 0

    def test_mixed_close_reasons(self):
        """Mix of signal, SL, TP, and forced closes."""
        trades = [
            _trade_with_reason(0, 1.10, 1.11, 1, 2, 100.0, "signal"),
            _trade_with_reason(0, 1.10, 1.09, 2, 3, -100.0, "stop_loss"),
            _trade_with_reason(1, 1.12, 1.10, 3, 4, 200.0, "take_profit"),
            _trade_with_reason(0, 1.10, 1.105, 4, 5, 50.0, "forced"),
            _trade_with_reason(1, 1.11, 1.12, 5, 6, -100.0, "stop_loss"),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.signal_closes == 1
        assert report.sl_closes == 2
        assert report.tp_closes == 1
        assert report.forced_closes == 1
        assert (report.signal_closes + report.sl_closes
                + report.tp_closes + report.forced_closes) == report.total_trades

    def test_counts_sum_to_total(self):
        """Close reason counts always sum to total_trades."""
        trades = [
            _trade_with_reason(0, 1.10, 1.11, 1, 2, 100.0, "signal"),
            _trade_with_reason(0, 1.10, 1.12, 2, 3, 200.0, "take_profit"),
            _trade_with_reason(0, 1.10, 1.105, 3, 4, 50.0, "forced"),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        total = (report.signal_closes + report.sl_closes
                 + report.tp_closes + report.forced_closes)
        assert total == report.total_trades


# ---------------------------------------------------------------------------
# TestCloseReasonCountsEmpty
# ---------------------------------------------------------------------------

class TestCloseReasonCountsEmpty:
    def test_empty_trades_all_zeros(self):
        """Empty trades -> all close reason counts are 0."""
        report = build_report([], **_COMMON_KWARGS)

        assert report.signal_closes == 0
        assert report.sl_closes == 0
        assert report.tp_closes == 0
        assert report.forced_closes == 0


# ---------------------------------------------------------------------------
# TestDefaultCloseReason
# ---------------------------------------------------------------------------

class TestDefaultCloseReason:
    def test_trades_without_explicit_reason_count_as_signal(self):
        """Trades built with _trade() helper (no close_reason) default to signal."""
        trades = [
            _trade(0, 1.10, 1.11, 1, 2, profit=100.0),
            _trade(1, 1.11, 1.10, 2, 3, profit=100.0),
        ]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.signal_closes == 2
        assert report.sl_closes == 0
        assert report.tp_closes == 0
        assert report.forced_closes == 0


# ---------------------------------------------------------------------------
# TestBuyAndHold
# ---------------------------------------------------------------------------

class TestBuyAndHold:
    def test_bah_computed_when_prices_provided(self):
        """B&H fields computed correctly from start/end prices."""
        trades = [_trade(0, 1.10, 1.12, 1, 5, profit=200.0)]
        report = build_report(
            trades, **_COMMON_KWARGS,
            start_price=1.1000, end_price=1.1500,
        )

        # bah_pnl = (1.15 - 1.10) * 0.01 * 1.0 = 0.0005
        assert report.bah_pnl == pytest.approx(0.0005)
        # bah_return = (1.15 - 1.10) / 1.10
        assert report.bah_return == pytest.approx(0.05 / 1.10)
        # excess = strategy_pnl - bah_pnl = 200.0 - 0.0005
        assert report.excess_pnl == pytest.approx(200.0 - 0.0005)

    def test_bah_none_when_prices_not_provided(self):
        """All three B&H fields are None when prices omitted."""
        trades = [_trade(0, 1.10, 1.12, 1, 5, profit=200.0)]
        report = build_report(trades, **_COMMON_KWARGS)

        assert report.bah_pnl is None
        assert report.bah_return is None
        assert report.excess_pnl is None

    def test_bah_with_no_trades(self):
        """B&H computed even when there are zero trades."""
        report = build_report(
            [], **_COMMON_KWARGS,
            start_price=1.1000, end_price=1.1500,
        )

        assert report.bah_pnl == pytest.approx(0.0005)
        assert report.bah_return == pytest.approx(0.05 / 1.10)
        # excess = 0.0 (strategy) - 0.0005 (bah)
        assert report.excess_pnl == pytest.approx(-0.0005)

    def test_bah_negative_market_drop(self):
        """B&H return is negative when price drops."""
        trades = [_trade(0, 1.10, 1.08, 1, 5, profit=-200.0)]
        report = build_report(
            trades, **_COMMON_KWARGS,
            start_price=1.1000, end_price=1.0500,
        )

        # bah_pnl = (1.05 - 1.10) * 0.01 * 1.0 = -0.0005
        assert report.bah_pnl == pytest.approx(-0.0005)
        assert report.bah_return == pytest.approx(-0.05 / 1.10)

    def test_bah_with_point_value(self):
        """B&H scales correctly with point_value."""
        kwargs = dict(
            symbol="EURUSD", timeframe="H1",
            start=_ts(0), end=_ts(23),
            fast_period=20, slow_period=50,
            volume=1.0, point_value=100000.0,
        )
        trades = [_trade(0, 1.10, 1.12, 1, 5, profit=2000.0)]
        report = build_report(
            trades, **kwargs,
            start_price=1.1000, end_price=1.1500,
        )

        # bah_pnl = (1.15 - 1.10) * 1.0 * 100000.0 = 5000.0
        assert report.bah_pnl == pytest.approx(5000.0)
        assert report.excess_pnl == pytest.approx(2000.0 - 5000.0)
