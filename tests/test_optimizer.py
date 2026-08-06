"""Tests for backtest.optimizer — grid search over MA parameters.

Uses small periods and synthetic candle data. Same patterns as
test_backtest_cli.py and test_signal_runner.py.
"""

import pandas as pd
import pytest

from backtest.optimizer import (
    OptimizationResult,
    _SORTABLE_METRICS,
    _scan_signals,
    run_optimization,
)
from data.candle_store import CandleStore
from data.indicators import add_sma
from strategy.ma_crossover import MACrossoverStrategy
from strategy.signal_runner import SignalRunner


FAST = 3
SLOW = 5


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


def _write_config(tmp_path):
    """Write a minimal config.yaml for testing."""
    config = tmp_path / "config.yaml"
    config.write_text(
        "risk_guard:\n"
        "  max_position_size: 0.10\n"
        "  max_daily_loss: 100.0\n"
        "  max_open_trades: 3\n"
        "\n"
        "strategy:\n"
        "  name: ma_crossover\n"
        f"  fast_period: {FAST}\n"
        f"  slow_period: {SLOW}\n"
        "  timeframe: H1\n"
        "  volume: 0.01\n"
        "  symbols:\n"
        "    - EURUSD\n"
    )
    return str(config)


def _make_df_with_sma(closes, periods, start="2024-01-01", freq="h"):
    """Build a DataFrame with precomputed SMA columns (no store needed)."""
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
    add_sma(df, periods=periods)
    return df


# ---------------------------------------------------------------------------
# TestOptimizationResultFrozen
# ---------------------------------------------------------------------------

class TestOptimizationResultFrozen:
    def test_immutable(self):
        result = OptimizationResult(
            fast_period=5, slow_period=20,
            total_trades=10, winning_trades=6, losing_trades=4,
            win_rate=0.6, total_pnl=100.0, average_pnl=10.0,
            profit_factor=2.0, max_drawdown=30.0,
        )
        with pytest.raises(AttributeError):
            result.total_pnl = 999.0


# ---------------------------------------------------------------------------
# TestScanSignals
# ---------------------------------------------------------------------------

class TestScanSignals:
    def test_buy_detected(self):
        """Upward crossover in precomputed SMA columns produces BUY."""
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        df = _make_df_with_sma(closes, [FAST, SLOW])

        signals = _scan_signals(df, FAST, SLOW)
        buy_signals = [s for s in signals if s.signal == "BUY"]
        assert len(buy_signals) >= 1

    def test_sell_detected(self):
        """Downward crossover produces SELL."""
        closes = [2.0] * (SLOW + 1) + [1.5, 1.0, 0.5]
        df = _make_df_with_sma(closes, [FAST, SLOW])

        signals = _scan_signals(df, FAST, SLOW)
        sell_signals = [s for s in signals if s.signal == "SELL"]
        assert len(sell_signals) >= 1

    def test_flat_data_returns_empty(self):
        """Flat prices produce no crossovers."""
        closes = [1.0] * 20
        df = _make_df_with_sma(closes, [FAST, SLOW])

        signals = _scan_signals(df, FAST, SLOW)
        assert signals == []

    def test_too_few_candles_returns_empty(self):
        """Fewer than slow_period + 1 rows returns []."""
        closes = [1.0] * SLOW
        df = _make_df_with_sma(closes, [FAST, SLOW])

        signals = _scan_signals(df, FAST, SLOW)
        assert signals == []

    def test_only_buy_sell_returned(self):
        """_scan_signals never returns HOLD signals."""
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        df = _make_df_with_sma(closes, [FAST, SLOW])

        signals = _scan_signals(df, FAST, SLOW)
        for sig in signals:
            assert sig.signal in ("BUY", "SELL")


# ---------------------------------------------------------------------------
# TestScanSignalsMatchesSignalRunner
# ---------------------------------------------------------------------------

class TestScanSignalsMatchesSignalRunner:
    def test_same_signals_as_signal_runner(self, tmp_path):
        """_scan_signals produces identical signals as SignalRunner.scan()."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)

        # Get signals via SignalRunner
        strategy = MACrossoverStrategy(fast_period=FAST, slow_period=SLOW)
        runner = SignalRunner(store, strategy, "EURUSD", "H1")
        runner_signals = runner.scan()

        # Get signals via _scan_signals on precomputed DataFrame
        df = store.load("EURUSD", "H1")
        add_sma(df, periods=[FAST, SLOW])
        optimizer_signals = _scan_signals(df, FAST, SLOW)

        store.close()

        assert len(optimizer_signals) == len(runner_signals)
        for opt_sig, run_sig in zip(optimizer_signals, runner_signals):
            assert opt_sig.signal == run_sig.signal
            assert opt_sig.timestamp == run_sig.timestamp
            assert opt_sig.fast_ma == pytest.approx(run_sig.fast_ma)
            assert opt_sig.slow_ma == pytest.approx(run_sig.slow_ma)

    def test_parity_with_different_periods(self, tmp_path):
        """Parity holds for non-default period values too."""
        fast, slow = 2, 4
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * (slow + 1) + [2.0, 3.0, 2.0, 1.0]
        _save_candles(store, closes)

        strategy = MACrossoverStrategy(fast_period=fast, slow_period=slow)
        runner = SignalRunner(store, strategy, "EURUSD", "H1")
        runner_signals = runner.scan()

        df = store.load("EURUSD", "H1")
        add_sma(df, periods=[fast, slow])
        optimizer_signals = _scan_signals(df, fast, slow)

        store.close()

        assert len(optimizer_signals) == len(runner_signals)
        for opt_sig, run_sig in zip(optimizer_signals, runner_signals):
            assert opt_sig.signal == run_sig.signal
            assert opt_sig.timestamp == run_sig.timestamp


# ---------------------------------------------------------------------------
# TestRunOptimization
# ---------------------------------------------------------------------------

class TestRunOptimization:
    def test_returns_sorted_by_total_pnl(self, tmp_path, monkeypatch):
        """Default sort produces descending total_pnl order."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        # Verify descending order
        for i in range(len(results) - 1):
            assert results[i].total_pnl >= results[i + 1].total_pnl

    def test_fast_less_than_slow_only(self, tmp_path, monkeypatch):
        """No results have fast_period >= slow_period."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * 20
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 6, 1),
            slow_range=(3, 7, 1),
            min_trades=0,
        )

        for r in results:
            assert r.fast_period < r.slow_period

    def test_invalid_sort_by_raises(self, tmp_path):
        config_path = _write_config(tmp_path)
        with pytest.raises(ValueError, match="sort_by must be one of"):
            run_optimization(
                config_path=config_path,
                start="2024-01-01",
                end="2024-12-31",
                fast_range=(5, 10, 5),
                slow_range=(20, 30, 10),
                sort_by="nonexistent_metric",
            )


# ---------------------------------------------------------------------------
# TestMinTradesFilter
# ---------------------------------------------------------------------------

class TestMinTradesFilter:
    def test_combos_below_threshold_excluded(self, tmp_path, monkeypatch):
        """Combos with fewer than min_trades are filtered out."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        # Flat data — no crossovers, 0 trades for all combos
        closes = [1.0] * 20
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=1,
        )

        assert results == []

    def test_min_trades_zero_includes_all(self, tmp_path, monkeypatch):
        """min_trades=0 includes combos with 0 trades."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * 20
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        # Should have results even with 0 trades
        assert len(results) > 0


# ---------------------------------------------------------------------------
# TestSortByMaxDrawdown
# ---------------------------------------------------------------------------

class TestSortByMaxDrawdown:
    def test_ascending_sort(self, tmp_path, monkeypatch):
        """max_drawdown sorts ascending (lower drawdown = better)."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            sort_by="max_drawdown",
            min_trades=0,
        )

        for i in range(len(results) - 1):
            assert results[i].max_drawdown <= results[i + 1].max_drawdown


# ---------------------------------------------------------------------------
# TestSortByProfitFactor
# ---------------------------------------------------------------------------

class TestSortByProfitFactor:
    def test_inf_sorts_to_top(self, tmp_path, monkeypatch):
        """Combos with profit_factor=inf sort to top (descending)."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        # Data with crossovers — some combos may have only wins
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            sort_by="profit_factor",
            min_trades=0,
        )

        # Descending order
        for i in range(len(results) - 1):
            assert results[i].profit_factor >= results[i + 1].profit_factor


# ---------------------------------------------------------------------------
# TestEmptyStore
# ---------------------------------------------------------------------------

class TestEmptyStore:
    def test_no_data_returns_empty(self, tmp_path, monkeypatch):
        """No data in store returns empty results, no crash."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(5, 10, 5),
            slow_range=(20, 30, 10),
        )

        assert results == []


# ---------------------------------------------------------------------------
# TestFlatData
# ---------------------------------------------------------------------------

class TestFlatData:
    def test_flat_data_filtered_by_min_trades(self, tmp_path, monkeypatch):
        """Flat data → 0 trades for all combos → filtered by min_trades=1."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * 20
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=1,
        )

        assert results == []


# ---------------------------------------------------------------------------
# TestIntegration
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_full_pipeline(self, tmp_path, monkeypatch):
        """Full pipeline: config + store + optimizer → results."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
        )

        # Should have at least one result with trades
        assert len(results) >= 1
        for r in results:
            assert r.total_trades >= 1

    def test_results_contain_expected_params(self, tmp_path, monkeypatch):
        """All results have fast/slow within specified ranges."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        fast_set = set(range(2, 5, 1))
        slow_set = set(range(4, 7, 1))

        for r in results:
            assert r.fast_period in fast_set
            assert r.slow_period in slow_set
            assert r.fast_period < r.slow_period

    def test_point_value_affects_pnl(self, tmp_path, monkeypatch):
        """Different point_value produces proportionally different P&L."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results_1x, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 3, 1),
            slow_range=(4, 5, 1),
            point_value=1.0,
            min_trades=0,
        )

        # Reset store for second call
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results_10x, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 3, 1),
            slow_range=(4, 5, 1),
            point_value=10.0,
            min_trades=0,
        )

        # Same combos, 10x point_value → 10x P&L
        for r1, r10 in zip(results_1x, results_10x):
            if r1.total_pnl != 0.0:
                assert r10.total_pnl == pytest.approx(r1.total_pnl * 10.0)


def _save_candles_ohlc(store, ohlc_rows, start="2024-01-01", freq="h"):
    """Build a candle DataFrame from OHLC tuples and save to store."""
    n = len(ohlc_rows)
    times = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({
        "open": [r[0] for r in ohlc_rows],
        "high": [r[1] for r in ohlc_rows],
        "low": [r[2] for r in ohlc_rows],
        "close": [r[3] for r in ohlc_rows],
        "volume": [100] * n,
        "spread": [2] * n,
        "real_volume": [0] * n,
    }, index=times)
    df.index.name = "time"
    store.save(df, "EURUSD", "H1")
    return df


# ---------------------------------------------------------------------------
# TestOptimizationWithSLTP
# ---------------------------------------------------------------------------

class TestOptimizationWithSLTP:
    def test_sl_tp_produces_results(self, tmp_path, monkeypatch):
        """Optimizer with SL/TP runs without error and produces results."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # OHLC with crossovers and price movement for SL/TP to trigger
        ohlc = []
        for _ in range(SLOW + 1):
            ohlc.append((1.0, 1.0, 1.0, 1.0))
        # Rising bars triggering BUY crossover
        ohlc.append((1.0, 1.5, 1.0, 1.5))
        ohlc.append((1.5, 2.0, 1.5, 2.0))
        ohlc.append((2.0, 2.5, 2.0, 2.5))
        # Big drop — SL should trigger
        ohlc.append((2.5, 2.5, 1.0, 1.0))
        ohlc.append((1.0, 1.0, 0.5, 0.5))
        ohlc.append((0.5, 0.5, 0.3, 0.3))

        _save_candles_ohlc(store, ohlc)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            stop_loss=0.5,
            take_profit=1.0,
            min_trades=0,
        )

        assert len(results) > 0

    def test_sl_tp_changes_pnl(self, tmp_path, monkeypatch):
        """SL/TP should produce different P&L than no SL/TP."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        ohlc = []
        for _ in range(SLOW + 1):
            ohlc.append((1.0, 1.0, 1.0, 1.0))
        ohlc.append((1.0, 1.5, 1.0, 1.5))
        ohlc.append((1.5, 2.0, 1.5, 2.0))
        ohlc.append((2.0, 2.5, 2.0, 2.5))
        ohlc.append((2.5, 2.5, 1.0, 1.0))
        ohlc.append((1.0, 1.0, 0.5, 0.5))
        ohlc.append((0.5, 0.5, 0.3, 0.3))

        _save_candles_ohlc(store, ohlc)
        store.close()

        config_path = _write_config(tmp_path)

        # Run without SL/TP
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )
        results_no_sl, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 3, 1),
            slow_range=(4, 5, 1),
            min_trades=0,
        )

        # Run with SL
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )
        results_with_sl, _, _ = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 3, 1),
            slow_range=(4, 5, 1),
            stop_loss=0.3,
            min_trades=0,
        )

        # With a tight SL on data that drops heavily, P&L should differ
        # (SL cuts losses earlier → different total P&L)
        if results_no_sl and results_with_sl:
            # At least one combo should have different P&L
            any_different = any(
                r1.total_pnl != pytest.approx(r2.total_pnl)
                for r1, r2 in zip(results_no_sl, results_with_sl)
                if r1.fast_period == r2.fast_period
                and r1.slow_period == r2.slow_period
                and r1.total_trades > 0
            )
            assert any_different


# ---------------------------------------------------------------------------
# TestBuyAndHoldInOptimizer
# ---------------------------------------------------------------------------

class TestBuyAndHoldInOptimizer:
    def test_bah_returned_with_data(self, tmp_path, monkeypatch):
        """B&H pnl and return are returned when data exists."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, bah_pnl, bah_return = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(2, 4, 1),
            slow_range=(4, 6, 1),
            min_trades=0,
        )

        assert bah_pnl is not None
        assert bah_return is not None
        # Data goes from 1.0 to 0.5, volume=0.01, point_value=1.0
        # bah_pnl = (0.5 - 1.0) * 0.01 * 1.0 = -0.005
        assert bah_pnl == pytest.approx(-0.005)
        assert bah_return == pytest.approx(-0.5)

    def test_bah_none_on_empty_data(self, tmp_path, monkeypatch):
        """B&H values are None when store has no data."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        store.close()

        config_path = _write_config(tmp_path)
        monkeypatch.setattr(
            "backtest.optimizer.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        results, bah_pnl, bah_return = run_optimization(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            fast_range=(5, 10, 5),
            slow_range=(20, 30, 10),
        )

        assert results == []
        assert bah_pnl is None
        assert bah_return is None
