"""Tests for backtest.walk_forward — walk-forward validation.

Uses tmp_path for CandleStore and small MA periods (fast=3, slow=5)
to keep test data small. Small windows (is_days=1, oos_days=1) for
fast tests.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtest.simulator import SimulatedTrade
from backtest.walk_forward import (
    WalkForwardResult,
    WindowResult,
    _backtest_on_slice,
    _compute_aggregate,
    _optimize_on_slice,
    generate_windows,
    run_walk_forward,
)
from data.candle_store import CandleStore
from data.indicators import add_sma


FAST = 3
SLOW = 5


def _ts(year=2024, month=1, day=1, hour=0):
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _write_config(tmp_path):
    """Write a minimal config.yaml."""
    config = tmp_path / "config.yaml"
    config.write_text(f"""\
risk_guard:
  max_position_size: 0.10
  max_daily_loss: 100.0
  max_open_trades: 3

strategy:
  name: ma_crossover
  fast_period: {FAST}
  slow_period: {SLOW}
  timeframe: H1
  volume: 0.01
  symbols:
    - EURUSD
""")
    return str(config)


def _save_candles(store, closes, start="2024-01-01", freq="h"):
    """Build a candle DataFrame from close prices and save to store."""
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


def _build_crossover_data(n_days, base_price=1.0, amplitude=0.5):
    """Build alternating up/down close prices to trigger crossovers.

    Returns list of close prices with n_days * 24 hourly candles.
    Pattern: each day alternates between rising and falling.
    """
    closes = []
    for day in range(n_days):
        if day % 2 == 0:
            # Rising day
            for h in range(24):
                closes.append(base_price + (h / 24) * amplitude)
        else:
            # Falling day
            for h in range(24):
                closes.append(base_price + amplitude - (h / 24) * amplitude)
    return closes


# ---------------------------------------------------------------------------
# TestWindowResultFrozen
# ---------------------------------------------------------------------------

class TestWindowResultFrozen:
    def test_immutable(self):
        wr = WindowResult(
            window_index=0,
            is_start=_ts(), is_end=_ts(day=2),
            oos_start=_ts(day=2), oos_end=_ts(day=3),
            best_fast=3, best_slow=5,
            is_total_pnl=100.0, is_total_trades=5,
            oos_report=None,
        )
        with pytest.raises(AttributeError):
            wr.best_fast = 10


# ---------------------------------------------------------------------------
# TestWalkForwardResultFrozen
# ---------------------------------------------------------------------------

class TestWalkForwardResultFrozen:
    def test_immutable(self):
        wfr = WalkForwardResult(
            symbol="EURUSD", timeframe="H1",
            start=_ts(), end=_ts(month=12, day=31),
            is_days=90, oos_days=30, step_days=30,
            fast_range=(5, 50, 5), slow_range=(20, 200, 10),
            windows=[],
            windows_with_trades=0, windows_without_params=0,
            windows_with_positive_oos=0,
            total_oos_trades=0, oos_win_rate=0.0,
            oos_total_pnl=0.0, oos_average_pnl=0.0,
            oos_profit_factor=0.0,
            oos_max_drawdown=0.0, oos_sequential_drawdown=0.0,
            oos_forced_closes=0,
        )
        with pytest.raises(AttributeError):
            wfr.oos_total_pnl = 999.0


# ---------------------------------------------------------------------------
# TestGenerateWindows
# ---------------------------------------------------------------------------

class TestGenerateWindows:
    def test_basic_three_windows(self):
        """360 days, IS=90, OOS=30, step=120 -> 3 windows."""
        start = _ts()
        end = start + timedelta(days=360)
        windows = generate_windows(start, end, is_days=90, oos_days=30,
                                   step_days=120)

        assert len(windows) == 3
        # First window
        assert windows[0][0] == start  # is_start
        assert windows[0][1] == start + timedelta(days=90)  # is_end
        assert windows[0][2] == start + timedelta(days=90)  # oos_start
        assert windows[0][3] == start + timedelta(days=120)  # oos_end

    def test_default_step_equals_oos(self):
        """Omitting step_days defaults to oos_days."""
        start = _ts()
        end = start + timedelta(days=120)  # fits 3 windows with step=30
        windows = generate_windows(start, end, is_days=30, oos_days=30)

        assert len(windows) == 3
        # Second window starts at day 30 (step=oos_days=30)
        assert windows[1][0] == start + timedelta(days=30)
        # Third window starts at day 60
        assert windows[2][0] == start + timedelta(days=60)

    def test_custom_step(self):
        """Custom step_days with overlap."""
        start = _ts()
        end = start + timedelta(days=100)
        windows = generate_windows(start, end, is_days=30, oos_days=30,
                                   step_days=20)

        # Windows at days 0, 20, 40 (40+30+30=100 fits exactly)
        assert len(windows) == 3

    def test_range_too_short_returns_empty(self):
        """Range shorter than is_days + oos_days -> empty."""
        start = _ts()
        end = start + timedelta(days=10)
        windows = generate_windows(start, end, is_days=30, oos_days=30)

        assert windows == []

    def test_exact_fit_one_window(self):
        """Range exactly is_days + oos_days -> 1 window."""
        start = _ts()
        end = start + timedelta(days=60)
        windows = generate_windows(start, end, is_days=30, oos_days=30)

        assert len(windows) == 1

    def test_is_days_zero_raises(self):
        with pytest.raises(ValueError, match="is_days must be > 0"):
            generate_windows(_ts(), _ts(day=10), is_days=0, oos_days=5)

    def test_oos_days_zero_raises(self):
        with pytest.raises(ValueError, match="oos_days must be > 0"):
            generate_windows(_ts(), _ts(day=10), is_days=5, oos_days=0)

    def test_step_days_zero_raises(self):
        with pytest.raises(ValueError, match="step_days must be > 0"):
            generate_windows(_ts(), _ts(day=10), is_days=3, oos_days=3,
                             step_days=0)

    def test_boundaries_are_half_open(self):
        """is_end == oos_start (no gap, no overlap)."""
        start = _ts()
        end = start + timedelta(days=60)
        windows = generate_windows(start, end, is_days=30, oos_days=30)

        for is_start, is_end, oos_start, oos_end in windows:
            assert is_end == oos_start


# ---------------------------------------------------------------------------
# TestOptimizeOnSlice
# ---------------------------------------------------------------------------

class TestOptimizeOnSlice:
    def _make_df(self, closes, start="2024-01-01"):
        """Build a DataFrame with SMA columns precomputed."""
        n = len(closes)
        times = pd.date_range(start, periods=n, freq="h", tz="UTC")
        df = pd.DataFrame({
            "open": closes, "high": closes,
            "low": closes, "close": closes,
        }, index=times)
        fast_periods = list(range(2, 5))
        slow_periods = list(range(4, 7))
        all_periods = sorted(set(fast_periods + slow_periods))
        add_sma(df, periods=all_periods)
        return df, fast_periods, slow_periods

    def test_returns_best_result(self):
        """Crossover data produces a non-None best result."""
        closes = _build_crossover_data(5)
        df, fps, sps = self._make_df(closes)
        target_start = df.index[SLOW]

        result = _optimize_on_slice(
            df, target_start=target_start,
            fast_periods=fps, slow_periods=sps,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            sort_by="total_pnl", min_trades=0,
            stop_loss=None, take_profit=None,
        )

        assert result is not None
        assert result.fast_period < result.slow_period

    def test_flat_data_min_trades_returns_none(self):
        """Flat data with min_trades=1 -> no viable params -> None."""
        closes = [1.0] * 48
        df, fps, sps = self._make_df(closes)

        result = _optimize_on_slice(
            df, target_start=df.index[0],
            fast_periods=fps, slow_periods=sps,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            sort_by="total_pnl", min_trades=1,
            stop_loss=None, take_profit=None,
        )

        assert result is None

    def test_min_trades_zero_returns_result(self):
        """Flat data with min_trades=0 still returns a result."""
        closes = [1.0] * 48
        df, fps, sps = self._make_df(closes)

        result = _optimize_on_slice(
            df, target_start=df.index[0],
            fast_periods=fps, slow_periods=sps,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            sort_by="total_pnl", min_trades=0,
            stop_loss=None, take_profit=None,
        )

        assert result is not None


# ---------------------------------------------------------------------------
# TestBacktestOnSlice
# ---------------------------------------------------------------------------

class TestBacktestOnSlice:
    def _make_df(self, closes, start="2024-01-01"):
        n = len(closes)
        times = pd.date_range(start, periods=n, freq="h", tz="UTC")
        df = pd.DataFrame({
            "open": closes, "high": closes,
            "low": closes, "close": closes,
        }, index=times)
        add_sma(df, periods=[FAST, SLOW])
        return df

    def test_crossover_data_produces_trades(self):
        """Crossover data produces at least 1 trade."""
        closes = _build_crossover_data(5)
        df = self._make_df(closes)
        target_start = df.index[SLOW]

        report = _backtest_on_slice(
            df, target_start=target_start,
            fast_period=FAST, slow_period=SLOW,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            stop_loss=None, take_profit=None,
        )

        assert report.total_trades >= 1

    def test_empty_df_returns_zero_trades(self):
        """Empty DataFrame returns 0 trades."""
        df = pd.DataFrame()

        report = _backtest_on_slice(
            df, target_start=_ts(),
            fast_period=FAST, slow_period=SLOW,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            stop_loss=None, take_profit=None,
        )

        assert report.total_trades == 0

    def test_flat_data_no_trades(self):
        """Flat data produces 0 trades."""
        closes = [1.0] * 48
        df = self._make_df(closes)

        report = _backtest_on_slice(
            df, target_start=df.index[0],
            fast_period=FAST, slow_period=SLOW,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            stop_loss=None, take_profit=None,
        )

        assert report.total_trades == 0


# ---------------------------------------------------------------------------
# TestComputeAggregate
# ---------------------------------------------------------------------------

class TestComputeAggregate:
    def _make_trade(self, profit, close_reason="signal", hour=0):
        return SimulatedTrade(
            direction=0, volume=0.01,
            open_price=1.0, close_price=1.0 + profit,
            open_time=_ts(hour=hour), close_time=_ts(hour=hour + 1),
            profit=profit, close_reason=close_reason,
        )

    def _make_window_with_report(self, trades, index=0):
        """Build a WindowResult with a mock BacktestReport containing trades."""
        from backtest.report import build_report
        report = build_report(
            trades, "EURUSD", "H1",
            _ts(), _ts(hour=23),
            FAST, SLOW, 0.01, 1.0,
        )
        return WindowResult(
            window_index=index,
            is_start=_ts(), is_end=_ts(day=2),
            oos_start=_ts(day=2), oos_end=_ts(day=3),
            best_fast=FAST, best_slow=SLOW,
            is_total_pnl=100.0, is_total_trades=5,
            oos_report=report,
        )

    def test_empty_windows(self):
        """No windows -> all zeros."""
        agg = _compute_aggregate([])
        assert agg["total_oos_trades"] == 0
        assert agg["oos_win_rate"] == 0.0
        assert agg["oos_total_pnl"] == 0.0
        assert agg["oos_profit_factor"] == 0.0
        assert agg["oos_max_drawdown"] == 0.0
        assert agg["oos_sequential_drawdown"] == 0.0
        assert agg["oos_forced_closes"] == 0

    def test_windows_without_params(self):
        """Windows with no viable params counted correctly."""
        w = WindowResult(
            window_index=0,
            is_start=_ts(), is_end=_ts(day=2),
            oos_start=_ts(day=2), oos_end=_ts(day=3),
            best_fast=None, best_slow=None,
            is_total_pnl=None, is_total_trades=None,
            oos_report=None,
        )
        agg = _compute_aggregate([w])
        assert agg["windows_without_params"] == 1
        assert agg["total_oos_trades"] == 0

    def test_single_winning_trade(self):
        """Single win: win_rate=1.0, profit_factor=inf."""
        trades = [self._make_trade(100.0)]
        w = self._make_window_with_report(trades)
        agg = _compute_aggregate([w])

        assert agg["total_oos_trades"] == 1
        assert agg["oos_win_rate"] == pytest.approx(1.0)
        assert agg["oos_profit_factor"] == float("inf")
        assert agg["oos_max_drawdown"] == 0.0

    def test_known_sequence_drawdown(self):
        """Win then loss: sequential drawdown = 80."""
        trades = [
            self._make_trade(100.0, hour=0),
            self._make_trade(-80.0, hour=2),
        ]
        w = self._make_window_with_report(trades)
        agg = _compute_aggregate([w])

        assert agg["oos_sequential_drawdown"] == pytest.approx(80.0)

    def test_forced_close_count(self):
        """Forced-close trades are counted."""
        trades = [
            self._make_trade(50.0, close_reason="signal"),
            self._make_trade(20.0, close_reason="forced"),
        ]
        w = self._make_window_with_report(trades)
        agg = _compute_aggregate([w])

        assert agg["oos_forced_closes"] == 1

    def test_worst_window_drawdown(self):
        """oos_max_drawdown is the worst single-window drawdown."""
        # Window 1: drawdown = 30
        trades1 = [
            self._make_trade(100.0, hour=0),
            self._make_trade(-30.0, hour=2),
        ]
        w1 = self._make_window_with_report(trades1, index=0)

        # Window 2: drawdown = 80
        trades2 = [
            self._make_trade(100.0, hour=0),
            self._make_trade(-80.0, hour=2),
        ]
        w2 = self._make_window_with_report(trades2, index=1)

        agg = _compute_aggregate([w1, w2])
        assert agg["oos_max_drawdown"] == pytest.approx(80.0)

    def test_windows_with_positive_oos(self):
        """Count of windows with positive OOS PnL."""
        # Window 1: positive PnL
        trades1 = [self._make_trade(100.0)]
        w1 = self._make_window_with_report(trades1, index=0)

        # Window 2: negative PnL
        trades2 = [self._make_trade(-50.0)]
        w2 = self._make_window_with_report(trades2, index=1)

        agg = _compute_aggregate([w1, w2])
        assert agg["windows_with_positive_oos"] == 1
        assert agg["windows_with_trades"] == 2


# ---------------------------------------------------------------------------
# TestRunWalkForward
# ---------------------------------------------------------------------------

class TestRunWalkForward:
    def test_full_pipeline(self, tmp_path, monkeypatch):
        """Full pipeline with multiple windows produces valid result."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Need enough data for warmup + at least 2 windows
        # is_days=1, oos_days=1 -> each window = 2 days = 48 candles
        # 2 windows need 3 days = 72 candles, plus warmup
        closes = _build_crossover_data(6)  # 6 days = 144 candles
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-06",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        assert isinstance(result, WalkForwardResult)
        assert len(result.windows) >= 1
        assert result.symbol == "EURUSD"
        assert result.timeframe == "H1"

    def test_single_window(self, tmp_path, monkeypatch):
        """Data for exactly one window."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(5)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-04",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        assert len(result.windows) == 1

    def test_range_too_short_empty_result(self, tmp_path, monkeypatch):
        """Date range too short for any window -> empty result."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * 24
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-01",
            is_days=30,
            oos_days=30,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
        )

        assert len(result.windows) == 0
        assert result.total_oos_trades == 0

    def test_empty_store_no_crash(self, tmp_path, monkeypatch):
        """Empty store returns empty result without crashing."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            is_days=30,
            oos_days=30,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
        )

        assert len(result.windows) == 0
        assert result.total_oos_trades == 0

    def test_flat_data_windows_without_params(self, tmp_path, monkeypatch):
        """Flat data -> no crossovers -> windows_without_params incremented."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * 200
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-08",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=1,
        )

        assert len(result.windows) >= 1
        assert result.windows_without_params >= 1
        assert result.total_oos_trades == 0


# ---------------------------------------------------------------------------
# TestAggregateMatchesPerWindow
# ---------------------------------------------------------------------------

class TestAggregateMatchesPerWindow:
    def test_aggregate_pnl_matches_sum(self, tmp_path, monkeypatch):
        """Sum of per-window OOS PnL matches aggregate oos_total_pnl."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(8)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-08",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        per_window_pnl = sum(
            w.oos_report.total_pnl
            for w in result.windows
            if w.oos_report is not None
        )
        assert result.oos_total_pnl == pytest.approx(per_window_pnl)

    def test_aggregate_trade_count_matches(self, tmp_path, monkeypatch):
        """Sum of per-window OOS trades matches total_oos_trades."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(8)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-08",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        per_window_trades = sum(
            w.oos_report.total_trades
            for w in result.windows
            if w.oos_report is not None
        )
        assert result.total_oos_trades == per_window_trades


# ---------------------------------------------------------------------------
# TestWalkForwardWithSLTP
# ---------------------------------------------------------------------------

class TestWalkForwardWithSLTP:
    def test_sl_tp_runs_without_error(self, tmp_path, monkeypatch):
        """Walk-forward with SL/TP runs without crashing."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Need OHLC data with distinct highs/lows for SL/TP
        n = 144  # 6 days
        times = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
        closes = _build_crossover_data(6)
        df = pd.DataFrame({
            "open": closes,
            "high": [c + 0.2 for c in closes],
            "low": [c - 0.2 for c in closes],
            "close": closes,
            "volume": [100] * n,
            "spread": [2] * n,
            "real_volume": [0] * n,
        }, index=times)
        df.index.name = "time"
        store.save(df, "EURUSD", "H1")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-06",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            stop_loss=0.3,
            take_profit=0.3,
            min_trades=0,
        )

        assert isinstance(result, WalkForwardResult)
        assert len(result.windows) >= 1


# ---------------------------------------------------------------------------
# TestSignalFiltering
# ---------------------------------------------------------------------------

class TestSignalFiltering:
    def test_signals_only_in_target_window(self):
        """Signals from warmup region are filtered out."""
        # Build data with warmup + target region
        closes = _build_crossover_data(4)  # 96 candles
        times = pd.date_range("2024-01-01", periods=len(closes),
                              freq="h", tz="UTC")
        df = pd.DataFrame({
            "open": closes, "high": closes,
            "low": closes, "close": closes,
        }, index=times)
        add_sma(df, periods=[FAST, SLOW])

        # Target starts at day 2 (hour 48)
        target_start = times[48]

        report = _backtest_on_slice(
            df, target_start=target_start,
            fast_period=FAST, slow_period=SLOW,
            volume=0.01, point_value=1.0,
            symbol="EURUSD", timeframe="H1",
            stop_loss=None, take_profit=None,
        )

        # All trades should open at or after target_start
        for trade in report.trades:
            assert trade.open_time >= target_start


# ---------------------------------------------------------------------------
# TestForceCloseTracking
# ---------------------------------------------------------------------------

class TestForceCloseTracking:
    def test_forced_closes_counted_in_aggregate(self, tmp_path, monkeypatch):
        """Forced closes at window boundaries appear in oos_forced_closes."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(6)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-06",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        # Count forced closes from per-window OOS reports
        expected_forced = sum(
            w.oos_report.forced_closes
            for w in result.windows
            if w.oos_report is not None
        )
        assert result.oos_forced_closes == expected_forced


# ---------------------------------------------------------------------------
# TestWindowsWithPositiveOOS
# ---------------------------------------------------------------------------

class TestWindowsWithPositiveOOS:
    def test_count_matches_positive_windows(self, tmp_path, monkeypatch):
        """windows_with_positive_oos matches manual count."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(8)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-08",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        expected = sum(
            1 for w in result.windows
            if w.oos_report is not None and w.oos_report.total_pnl > 0
        )
        assert result.windows_with_positive_oos == expected


# ---------------------------------------------------------------------------
# TestInvalidSortBy
# ---------------------------------------------------------------------------

class TestInvalidSortBy:
    def test_invalid_sort_by_raises(self, tmp_path):
        config_path = _write_config(tmp_path)
        with pytest.raises(ValueError, match="sort_by must be one of"):
            run_walk_forward(
                config_path=config_path,
                start="2024-01-01",
                end="2024-12-31",
                is_days=30,
                oos_days=30,
                fast_range=(5, 10, 5),
                slow_range=(20, 30, 10),
                sort_by="nonexistent",
            )


# ---------------------------------------------------------------------------
# TestBuyAndHoldInWalkForward
# ---------------------------------------------------------------------------

class TestBuyAndHoldInWalkForward:
    def test_oos_reports_have_bah_data(self, tmp_path, monkeypatch):
        """OOS reports have bah_pnl populated when data exists."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = _build_crossover_data(6)
        _save_candles(store, closes, start="2024-01-01")
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.walk_forward.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        result = run_walk_forward(
            config_path=config_path,
            start="2024-01-01",
            end="2024-01-06",
            is_days=2,
            oos_days=1,
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        windows_with_reports = [
            w for w in result.windows
            if w.oos_report is not None
        ]
        assert len(windows_with_reports) >= 1

        for w in windows_with_reports:
            assert w.oos_report.bah_pnl is not None
            assert w.oos_report.bah_return is not None
            assert w.oos_report.excess_pnl is not None
