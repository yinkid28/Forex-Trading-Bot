"""Tests for MACrossoverStrategy — all synthetic data, no MT5."""

import logging
from datetime import datetime, timezone

import pandas as pd
import pytest

from strategy.ma_crossover import MACrossoverStrategy, Signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(closes, fast=20, slow=50):
    """Build a DataFrame with precomputed SMA columns from a list of closes.

    The close values should be long enough for the slow MA + 1.
    SMA columns are added manually so the strategy doesn't need to compute them.
    """
    df = pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=len(closes), freq="h"),
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [100] * len(closes),
    })
    df[f"sma_{fast}"] = df["close"].rolling(fast).mean()
    df[f"sma_{slow}"] = df["close"].rolling(slow).mean()
    return df


def _make_crossover_df(direction, fast=20, slow=50):
    """Build a DataFrame where the last two bars form a crossover.

    direction="up": fast crosses above slow (BUY)
    direction="down": fast crosses below slow (SELL)
    direction="none": no crossover (HOLD)
    """
    n = slow + 1  # minimum required rows

    if direction == "up":
        # Flat at 1.0 for the slow period, then a jump to push fast above slow
        closes = [1.0] * (n - 2) + [1.0, 1.5]
    elif direction == "down":
        # Higher values then a drop to push fast below slow
        closes = [2.0] * (n - 2) + [2.0, 1.5]
    else:
        # Flat — no crossover
        closes = [1.0] * n

    df = _make_df(closes, fast, slow)

    # For "up" and "down", we need to manually set the SMA values on the last
    # two rows to guarantee the crossover, since rolling mean over mostly flat
    # data may not produce the exact crossover we want.
    fast_col = f"sma_{fast}"
    slow_col = f"sma_{slow}"

    if direction == "up":
        # Previous bar: fast <= slow, current bar: fast > slow
        df.loc[df.index[-2], fast_col] = 1.0
        df.loc[df.index[-2], slow_col] = 1.0
        df.loc[df.index[-1], fast_col] = 1.10
        df.loc[df.index[-1], slow_col] = 1.05
    elif direction == "down":
        # Previous bar: fast >= slow, current bar: fast < slow
        df.loc[df.index[-2], fast_col] = 2.0
        df.loc[df.index[-2], slow_col] = 2.0
        df.loc[df.index[-1], fast_col] = 1.90
        df.loc[df.index[-1], slow_col] = 1.95

    return df


# ---------------------------------------------------------------------------
# TestSignalDataclass
# ---------------------------------------------------------------------------

class TestSignalDataclass:
    def test_frozen(self):
        sig = Signal(
            signal="BUY", fast_ma=1.10, slow_ma=1.05,
            timestamp=datetime(2024, 6, 1, tzinfo=timezone.utc),
        )
        with pytest.raises(AttributeError):
            sig.signal = "SELL"

    def test_fields_accessible(self):
        ts = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
        sig = Signal(signal="SELL", fast_ma=1.05, slow_ma=1.10, timestamp=ts)

        assert sig.signal == "SELL"
        assert sig.fast_ma == 1.05
        assert sig.slow_ma == 1.10
        assert sig.timestamp == ts


# ---------------------------------------------------------------------------
# TestMACrossoverConstruction
# ---------------------------------------------------------------------------

class TestMACrossoverConstruction:
    def test_default_periods(self):
        strategy = MACrossoverStrategy()
        assert strategy.fast_period == 20
        assert strategy.slow_period == 50

    def test_custom_periods(self):
        strategy = MACrossoverStrategy(fast_period=10, slow_period=30)
        assert strategy.fast_period == 10
        assert strategy.slow_period == 30


# ---------------------------------------------------------------------------
# TestBuySignal
# ---------------------------------------------------------------------------

class TestBuySignal:
    def test_fast_crosses_above_slow(self):
        df = _make_crossover_df("up")
        strategy = MACrossoverStrategy()

        result = strategy.evaluate(df)

        assert result.signal == "BUY"
        assert result.fast_ma == 1.10
        assert result.slow_ma == 1.05


# ---------------------------------------------------------------------------
# TestSellSignal
# ---------------------------------------------------------------------------

class TestSellSignal:
    def test_fast_crosses_below_slow(self):
        df = _make_crossover_df("down")
        strategy = MACrossoverStrategy()

        result = strategy.evaluate(df)

        assert result.signal == "SELL"
        assert result.fast_ma == 1.90
        assert result.slow_ma == 1.95


# ---------------------------------------------------------------------------
# TestHoldSignal
# ---------------------------------------------------------------------------

class TestHoldSignal:
    def test_no_crossover(self):
        df = _make_crossover_df("none")
        strategy = MACrossoverStrategy()

        result = strategy.evaluate(df)

        assert result.signal == "HOLD"

    def test_fast_equals_slow_both_bars(self):
        """When fast == slow on both bars, no crossover → HOLD."""
        df = _make_crossover_df("none")
        fast_col = "sma_20"
        slow_col = "sma_50"
        # Force equality on last two bars
        df.loc[df.index[-2], fast_col] = 1.0
        df.loc[df.index[-2], slow_col] = 1.0
        df.loc[df.index[-1], fast_col] = 1.0
        df.loc[df.index[-1], slow_col] = 1.0

        strategy = MACrossoverStrategy()
        result = strategy.evaluate(df)

        assert result.signal == "HOLD"


# ---------------------------------------------------------------------------
# TestEdgeCases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_too_few_rows_raises(self):
        closes = [1.0] * 10  # way less than slow_period + 1 = 51
        df = _make_df(closes)
        strategy = MACrossoverStrategy()

        with pytest.raises(ValueError, match="Need at least"):
            strategy.evaluate(df)

    def test_single_row_raises(self):
        df = pd.DataFrame({
            "close": [1.0],
            "time": [datetime(2024, 1, 1)],
        })
        strategy = MACrossoverStrategy()

        with pytest.raises(ValueError, match="Need at least"):
            strategy.evaluate(df)

    def test_nan_ma_raises(self):
        """If MAs are NaN on the last two bars (warmup period), raise."""
        n = 51
        closes = [1.0] * n
        df = _make_df(closes)
        # Force NaN on last two bars
        df.loc[df.index[-1], "sma_50"] = float("nan")

        strategy = MACrossoverStrategy()

        with pytest.raises(ValueError, match="NaN"):
            strategy.evaluate(df)

    def test_exactly_minimum_rows(self):
        """Exactly slow_period + 1 rows should work if MAs are valid."""
        df = _make_crossover_df("none")
        assert len(df) == 51  # slow_period(50) + 1

        strategy = MACrossoverStrategy()
        result = strategy.evaluate(df)

        assert result.signal == "HOLD"


# ---------------------------------------------------------------------------
# TestSMAReuse
# ---------------------------------------------------------------------------

class TestSMAReuse:
    def test_computes_sma_if_missing(self):
        """If SMA columns don't exist, evaluate() adds them."""
        n = 51
        closes = [1.0] * n
        df = pd.DataFrame({
            "time": pd.date_range("2024-01-01", periods=n, freq="h"),
            "close": closes,
        })
        assert "sma_20" not in df.columns
        assert "sma_50" not in df.columns

        strategy = MACrossoverStrategy()
        result = strategy.evaluate(df)

        assert "sma_20" in df.columns
        assert "sma_50" in df.columns
        assert result.signal == "HOLD"

    def test_reuses_existing_sma(self):
        """If SMA columns already exist, they aren't recomputed."""
        df = _make_crossover_df("up")
        original_fast = df["sma_20"].copy()
        original_slow = df["sma_50"].copy()

        strategy = MACrossoverStrategy()
        strategy.evaluate(df)

        # Columns should be untouched
        pd.testing.assert_series_equal(df["sma_20"], original_fast)
        pd.testing.assert_series_equal(df["sma_50"], original_slow)


# ---------------------------------------------------------------------------
# TestLogging
# ---------------------------------------------------------------------------

class TestLogging:
    def test_buy_logged_at_info(self, caplog):
        df = _make_crossover_df("up")
        strategy = MACrossoverStrategy()

        with caplog.at_level(logging.INFO, logger="strategy.ma_crossover"):
            strategy.evaluate(df)

        assert "BUY" in caplog.text
        assert "crossed above" in caplog.text

    def test_sell_logged_at_info(self, caplog):
        df = _make_crossover_df("down")
        strategy = MACrossoverStrategy()

        with caplog.at_level(logging.INFO, logger="strategy.ma_crossover"):
            strategy.evaluate(df)

        assert "SELL" in caplog.text
        assert "crossed below" in caplog.text

    def test_hold_logged_at_debug_not_info(self, caplog):
        df = _make_crossover_df("none")
        strategy = MACrossoverStrategy()

        # At INFO level, HOLD should NOT appear
        with caplog.at_level(logging.INFO, logger="strategy.ma_crossover"):
            strategy.evaluate(df)
        assert "HOLD" not in caplog.text

        # At DEBUG level, it should
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="strategy.ma_crossover"):
            strategy.evaluate(df)
        assert "HOLD" in caplog.text
