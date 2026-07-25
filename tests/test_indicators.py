"""Tests for indicator computation — validates output columns and values."""

import pytest
import pandas as pd

from data.mt5_connection import MT5Connection
from data.candle_fetcher import fetch_candles
from data.indicators import (
    add_rsi,
    add_macd,
    add_sma,
    add_atr,
    add_all_indicators,
)


@pytest.fixture(scope="module")
def candle_df():
    """Fetch a chunk of real data to test indicators against."""
    conn = MT5Connection()
    if not conn.connect():
        pytest.skip("MT5 not available — is the terminal running?")
    df = fetch_candles("EURUSD", "H1", num_candles=200)
    conn.disconnect()
    return df


class TestRSI:
    def test_column_created(self, candle_df):
        df = add_rsi(candle_df.copy())
        assert "rsi_14" in df.columns

    def test_values_in_range(self, candle_df):
        df = add_rsi(candle_df.copy())
        valid = df["rsi_14"].dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_custom_period(self, candle_df):
        df = add_rsi(candle_df.copy(), period=7)
        assert "rsi_7" in df.columns


class TestMACD:
    def test_columns_created(self, candle_df):
        df = add_macd(candle_df.copy())
        assert "macd" in df.columns
        assert "macd_signal" in df.columns
        assert "macd_hist" in df.columns

    def test_hist_is_diff(self, candle_df):
        """MACD histogram should be MACD minus signal."""
        df = add_macd(candle_df.copy())
        valid = df.dropna(subset=["macd", "macd_signal", "macd_hist"])
        diff = valid["macd"] - valid["macd_signal"]
        pd.testing.assert_series_equal(
            valid["macd_hist"], diff, check_names=False, atol=1e-10
        )


class TestSMA:
    def test_default_periods(self, candle_df):
        df = add_sma(candle_df.copy())
        assert "sma_20" in df.columns
        assert "sma_50" in df.columns

    def test_custom_periods(self, candle_df):
        df = add_sma(candle_df.copy(), periods=[10, 30])
        assert "sma_10" in df.columns
        assert "sma_30" in df.columns

    def test_sma_is_mean(self, candle_df):
        """SMA(20) at any point should equal the mean of the prior 20 closes."""
        df = add_sma(candle_df.copy(), periods=[20])
        # Check a specific point (row 50 — well past warmup)
        idx = 50
        expected = df["close"].iloc[idx - 19 : idx + 1].mean()
        actual = df["sma_20"].iloc[idx]
        assert abs(actual - expected) < 1e-10


class TestATR:
    def test_column_created(self, candle_df):
        df = add_atr(candle_df.copy())
        assert "atr_14" in df.columns

    def test_values_positive(self, candle_df):
        df = add_atr(candle_df.copy())
        valid = df["atr_14"].dropna()
        assert (valid > 0).all()


class TestAddAll:
    def test_all_indicators_present(self, candle_df):
        df = add_all_indicators(candle_df.copy())
        expected = ["rsi_14", "macd", "macd_signal", "macd_hist",
                    "sma_20", "sma_50", "atr_14"]
        for col in expected:
            assert col in df.columns, f"Missing: {col}"

    def test_original_columns_preserved(self, candle_df):
        df = add_all_indicators(candle_df.copy())
        for col in ["open", "high", "low", "close", "volume"]:
            assert col in df.columns
