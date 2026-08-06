"""Tests for backtest.__main__ — integration tests with synthetic candle data.

Uses tmp_path for CandleStore (same pattern as test_signal_runner.py).
Small MA periods (fast=3, slow=5) to keep test data small.
"""

import pandas as pd
import pytest

from backtest.__main__ import run_backtest
from data.candle_store import CandleStore


FAST = 3
SLOW = 5


def _write_config(tmp_path, db_path):
    """Write a minimal config.yaml pointing at the test database."""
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


# ---------------------------------------------------------------------------
# TestRunBacktestIntegration
# ---------------------------------------------------------------------------

class TestRunBacktestIntegration:
    def test_full_pipeline(self, tmp_path, monkeypatch):
        """Full pipeline: config -> store -> signals -> simulator -> report."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Data with a clear crossover: flat then jump then drop
        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path, db_path)

        # Monkey-patch CandleStore to use our test database
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            symbol="EURUSD",
        )

        # With fast=3, slow=5 and this data, we should get at least 1 trade
        assert report.total_trades >= 1
        assert report.symbol == "EURUSD"
        assert report.timeframe == "H1"
        assert report.fast_period == FAST
        assert report.slow_period == SLOW
        assert report.volume == 0.01
        assert len(report.equity_curve) == report.total_trades

    def test_report_trades_match_equity_curve(self, tmp_path, monkeypatch):
        """Report equity curve length matches trade count."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
        )

        assert len(report.trades) == report.total_trades
        assert len(report.equity_curve) == report.total_trades


# ---------------------------------------------------------------------------
# TestRunBacktestNoSignals
# ---------------------------------------------------------------------------

class TestRunBacktestNoSignals:
    def test_flat_data_no_crash(self, tmp_path, monkeypatch):
        """Flat data produces 0 trades without crashing."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Flat data — no crossovers possible
        closes = [1.0] * 20
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
        )

        assert report.total_trades == 0
        assert report.total_pnl == 0.0
        assert report.equity_curve == []

    def test_empty_store_no_crash(self, tmp_path, monkeypatch):
        """Empty store produces 0 trades without crashing."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
        )

        assert report.total_trades == 0


def _save_candles_ohlc(store, ohlc_rows, start="2024-01-01", freq="h"):
    """Build a candle DataFrame from OHLC tuples and save to store.

    Each element of ohlc_rows is (open, high, low, close).
    """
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
# TestRunBacktestWithSLTP
# ---------------------------------------------------------------------------

class TestRunBacktestWithSLTP:
    def test_stop_loss_triggers(self, tmp_path, monkeypatch):
        """SL triggers when price moves against position."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Build OHLC data: flat period, then upward crossover, then drop
        # fast=3, slow=5 — need at least slow+1=6 bars before crossover
        ohlc = []
        # 6 flat bars (indices 0-5)
        for _ in range(SLOW + 1):
            ohlc.append((1.0, 1.0, 1.0, 1.0))
        # 3 rising bars to trigger BUY crossover (indices 6-8)
        ohlc.append((1.0, 1.5, 1.0, 1.5))
        ohlc.append((1.5, 2.0, 1.5, 2.0))
        ohlc.append((2.0, 2.5, 2.0, 2.5))
        # 4 falling bars — SL should trigger here (indices 9-12)
        ohlc.append((2.5, 2.5, 1.0, 1.0))  # big drop
        ohlc.append((1.0, 1.0, 0.5, 0.5))
        ohlc.append((0.5, 0.5, 0.3, 0.3))
        ohlc.append((0.3, 0.3, 0.2, 0.2))

        _save_candles_ohlc(store, ohlc)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            symbol="EURUSD",
            stop_loss=0.5,
        )

        assert report.total_trades >= 1
        assert report.sl_closes >= 1
        # Close reason counts should sum to total
        total_reasons = (report.signal_closes + report.sl_closes
                         + report.tp_closes + report.forced_closes)
        assert total_reasons == report.total_trades

    def test_take_profit_triggers(self, tmp_path, monkeypatch):
        """TP triggers when price moves in favor of position."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        # Flat period, then crossover producing BUY, then strong rise
        ohlc = []
        for _ in range(SLOW + 1):
            ohlc.append((1.0, 1.0, 1.0, 1.0))
        # Rising bars triggering BUY
        ohlc.append((1.0, 1.5, 1.0, 1.5))
        ohlc.append((1.5, 2.0, 1.5, 2.0))
        ohlc.append((2.0, 2.5, 2.0, 2.5))
        # Further rise — TP should trigger
        ohlc.append((2.5, 4.0, 2.5, 3.5))  # big jump
        ohlc.append((3.5, 4.5, 3.5, 4.0))

        _save_candles_ohlc(store, ohlc)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            symbol="EURUSD",
            take_profit=0.5,
        )

        assert report.total_trades >= 1
        assert report.tp_closes >= 1
        total_reasons = (report.signal_closes + report.sl_closes
                         + report.tp_closes + report.forced_closes)
        assert total_reasons == report.total_trades

    def test_no_sl_tp_gives_zero_counts(self, tmp_path, monkeypatch):
        """Without SL/TP, sl_closes and tp_closes should be 0."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            symbol="EURUSD",
        )

        assert report.sl_closes == 0
        assert report.tp_closes == 0


# ---------------------------------------------------------------------------
# TestBuyAndHoldInBacktest
# ---------------------------------------------------------------------------

class TestBuyAndHoldInBacktest:
    def test_bah_populated_on_non_empty_data(self, tmp_path, monkeypatch):
        """B&H fields are populated when candle data exists."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)

        closes = [1.0] * (SLOW + 1) + [1.5, 2.0, 2.5, 2.0, 1.5, 1.0, 0.5]
        _save_candles(store, closes)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
            symbol="EURUSD",
        )

        assert report.bah_pnl is not None
        assert report.bah_return is not None
        assert report.excess_pnl is not None
        # excess = strategy - bah
        assert report.excess_pnl == pytest.approx(
            report.total_pnl - report.bah_pnl
        )

    def test_bah_none_on_empty_data(self, tmp_path, monkeypatch):
        """B&H fields are None when store has no data."""
        db_path = tmp_path / "test.db"
        store = CandleStore(db_path=db_path)
        store.close()

        config_path = _write_config(tmp_path, db_path)
        monkeypatch.setattr(
            "backtest.__main__.CandleStore",
            lambda: CandleStore(db_path=db_path),
        )

        report = run_backtest(
            config_path=config_path,
            start="2024-01-01",
            end="2024-12-31",
        )

        assert report.bah_pnl is None
        assert report.bah_return is None
        assert report.excess_pnl is None
