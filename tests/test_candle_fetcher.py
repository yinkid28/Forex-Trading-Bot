"""Tests for candle fetching — validates data shape and content."""

import pytest
import pandas as pd

from data.mt5_connection import MT5Connection
from data.candle_fetcher import fetch_candles, TIMEFRAMES


@pytest.fixture(scope="module")
def mt5_conn():
    """Connect to MT5 once for all tests in this module."""
    conn = MT5Connection()
    if not conn.connect():
        pytest.skip("MT5 not available — is the terminal running?")
    yield conn
    conn.disconnect()


class TestFetchCandles:
    def test_returns_dataframe(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=10)
        assert isinstance(df, pd.DataFrame)

    def test_has_ohlcv_columns(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=10)
        for col in ["open", "high", "low", "close", "volume"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_correct_row_count(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=50)
        assert len(df) == 50

    def test_index_is_datetime(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=10)
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_prices_are_positive(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=10)
        assert (df["close"] > 0).all()
        assert (df["high"] >= df["low"]).all()

    def test_high_gte_open_close(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=100)
        assert (df["high"] >= df["open"]).all()
        assert (df["high"] >= df["close"]).all()

    def test_low_lte_open_close(self, mt5_conn):
        df = fetch_candles("EURUSD", "H1", num_candles=100)
        assert (df["low"] <= df["open"]).all()
        assert (df["low"] <= df["close"]).all()

    def test_invalid_timeframe_raises(self, mt5_conn):
        with pytest.raises(ValueError, match="Invalid timeframe"):
            fetch_candles("EURUSD", "INVALID")

    def test_invalid_symbol_raises(self, mt5_conn):
        with pytest.raises(ValueError, match="No data returned"):
            fetch_candles("FAKEPAIR123", "H1", num_candles=10)

    def test_multiple_timeframes(self, mt5_conn):
        """Spot-check a few timeframes to ensure they all work."""
        for tf in ["M15", "H1", "D1"]:
            df = fetch_candles("EURUSD", tf, num_candles=10)
            assert len(df) == 10, f"Failed for timeframe {tf}"
