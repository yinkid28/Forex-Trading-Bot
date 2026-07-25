"""Tests for SQLite candle storage — save, load, upsert, filtering."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from data.candle_store import CandleStore


@pytest.fixture
def store(tmp_path):
    """Create a CandleStore backed by a temporary database."""
    db = tmp_path / "test_candles.db"
    s = CandleStore(db_path=db)
    yield s
    s.close()


def _make_candles(n: int = 5, start: str = "2024-01-01", freq: str = "h"):
    """Build a fake candle DataFrame matching fetch_candles output."""
    times = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    data = {
        "open": [1.1000 + i * 0.0001 for i in range(n)],
        "high": [1.1010 + i * 0.0001 for i in range(n)],
        "low": [1.0990 + i * 0.0001 for i in range(n)],
        "close": [1.1005 + i * 0.0001 for i in range(n)],
        "volume": [100 + i for i in range(n)],
        "spread": [2] * n,
        "real_volume": [0] * n,
    }
    df = pd.DataFrame(data, index=times)
    df.index.name = "time"
    return df


# -- Save & load roundtrip ---------------------------------------------------

class TestSaveAndLoad:
    def test_roundtrip_preserves_data(self, store):
        df = _make_candles(5)
        store.save(df, "EURUSD", "H1")
        loaded = store.load("EURUSD", "H1")

        assert len(loaded) == 5
        assert list(loaded.columns) == [
            "open", "high", "low", "close", "volume", "spread", "real_volume",
        ]
        assert isinstance(loaded.index, pd.DatetimeIndex)
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            loaded.reset_index(drop=True),
            check_dtype=False,
        )

    def test_save_returns_row_count(self, store):
        df = _make_candles(10)
        count = store.save(df, "EURUSD", "H1")
        assert count == 10

    def test_save_empty_dataframe_returns_zero(self, store):
        empty = pd.DataFrame(
            columns=["open", "high", "low", "close",
                      "volume", "spread", "real_volume"],
        )
        count = store.save(empty, "EURUSD", "H1")
        assert count == 0

    def test_symbol_and_timeframe_are_case_insensitive(self, store):
        df = _make_candles(3)
        store.save(df, "eurusd", "h1")
        loaded = store.load("EURUSD", "H1")
        assert len(loaded) == 3


# -- Upsert behaviour --------------------------------------------------------

class TestUpsert:
    def test_overlapping_saves_produce_no_duplicates(self, store):
        df1 = _make_candles(5, start="2024-01-01")
        df2 = _make_candles(5, start="2024-01-01 03:00:00")

        store.save(df1, "EURUSD", "H1")
        store.save(df2, "EURUSD", "H1")

        loaded = store.load("EURUSD", "H1")
        # df1 covers hours 0-4, df2 covers hours 3-7
        # Merged unique timestamps: hours 0,1,2,3,4,5,6,7 = 8
        assert len(loaded) == 8

    def test_latest_values_win_on_upsert(self, store):
        df1 = _make_candles(3)
        store.save(df1, "EURUSD", "H1")

        df2 = df1.copy()
        df2["close"] = 9.9999
        store.save(df2, "EURUSD", "H1")

        loaded = store.load("EURUSD", "H1")
        assert len(loaded) == 3
        assert (loaded["close"] == 9.9999).all()


# -- Load with filters -------------------------------------------------------

class TestLoadFilters:
    def test_date_range_start_and_end(self, store):
        df = _make_candles(10, start="2024-01-01")
        store.save(df, "EURUSD", "H1")

        start = datetime(2024, 1, 1, 3, 0, tzinfo=timezone.utc)
        end = datetime(2024, 1, 1, 6, 0, tzinfo=timezone.utc)
        loaded = store.load("EURUSD", "H1", start=start, end=end)

        assert len(loaded) == 4  # hours 3, 4, 5, 6

    def test_date_range_start_only(self, store):
        df = _make_candles(10, start="2024-01-01")
        store.save(df, "EURUSD", "H1")

        start = datetime(2024, 1, 1, 7, 0, tzinfo=timezone.utc)
        loaded = store.load("EURUSD", "H1", start=start)

        assert len(loaded) == 3  # hours 7, 8, 9

    def test_date_range_end_only(self, store):
        df = _make_candles(10, start="2024-01-01")
        store.save(df, "EURUSD", "H1")

        end = datetime(2024, 1, 1, 2, 0, tzinfo=timezone.utc)
        loaded = store.load("EURUSD", "H1", end=end)

        assert len(loaded) == 3  # hours 0, 1, 2

    def test_load_empty_result_returns_empty_dataframe(self, store):
        loaded = store.load("GBPJPY", "D1")

        assert isinstance(loaded, pd.DataFrame)
        assert loaded.empty
        assert "open" in loaded.columns
        assert "close" in loaded.columns

    def test_different_symbols_dont_mix(self, store):
        df = _make_candles(5)
        store.save(df, "EURUSD", "H1")
        store.save(df, "GBPUSD", "H1")

        assert len(store.load("EURUSD", "H1")) == 5
        assert len(store.load("GBPUSD", "H1")) == 5

    def test_different_timeframes_dont_mix(self, store):
        df_h1 = _make_candles(5, freq="h")
        df_d1 = _make_candles(5, freq="D")
        store.save(df_h1, "EURUSD", "H1")
        store.save(df_d1, "EURUSD", "D1")

        assert len(store.load("EURUSD", "H1")) == 5
        assert len(store.load("EURUSD", "D1")) == 5


# -- Database lifecycle ------------------------------------------------------

class TestDatabaseLifecycle:
    def test_db_file_created_automatically(self, tmp_path):
        db = tmp_path / "new.db"
        assert not db.exists()
        s = CandleStore(db_path=db)
        assert db.exists()
        s.close()

    def test_context_manager_persists_data(self, tmp_path):
        db = tmp_path / "ctx.db"

        with CandleStore(db_path=db) as store:
            store.save(_make_candles(3), "EURUSD", "H1")

        # Reopen — data should survive the close/reopen cycle.
        with CandleStore(db_path=db) as store:
            loaded = store.load("EURUSD", "H1")
            assert len(loaded) == 3


# -- latest_timestamp ---------------------------------------------------------

class TestLatestTimestamp:
    def test_returns_none_when_empty(self, store):
        assert store.latest_timestamp("EURUSD", "H1") is None

    def test_returns_correct_value(self, store):
        df = _make_candles(5, start="2024-01-01")
        store.save(df, "EURUSD", "H1")

        latest = store.latest_timestamp("EURUSD", "H1")
        expected = pd.Timestamp("2024-01-01 04:00:00", tz="UTC").to_pydatetime()
        assert latest == expected

    def test_scoped_to_symbol_and_timeframe(self, store):
        df_early = _make_candles(3, start="2024-01-01")
        df_late = _make_candles(3, start="2024-06-01")

        store.save(df_early, "EURUSD", "H1")
        store.save(df_late, "GBPUSD", "H1")

        eu_latest = store.latest_timestamp("EURUSD", "H1")
        gb_latest = store.latest_timestamp("GBPUSD", "H1")

        assert eu_latest < gb_latest
