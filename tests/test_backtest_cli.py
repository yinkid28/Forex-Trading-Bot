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
