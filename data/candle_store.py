"""SQLite storage for historical candle data.

Provides local persistence so backtesting can use years of data without
re-downloading, and the bot stays functional if MT5 briefly disconnects.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from data.candle_fetcher import fetch_candles

# Default database location: candles.db in the project root.
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "candles.db"


class CandleStore:
    """Stores and retrieves historical candle data in a local SQLite database.

    Uses a composite primary key (symbol, timeframe, timestamp) so different
    instruments and timeframes coexist in one table without collisions.
    Upsert via INSERT OR REPLACE handles re-fetched candles cleanly.

    Usage:
        with CandleStore() as store:
            store.save(df, "EURUSD", "H1")
            df = store.load("EURUSD", "H1")
    """

    def __init__(self, db_path: str | Path | None = None):
        """Open (or create) the candle database.

        Args:
            db_path: Path to the SQLite file. Defaults to candles.db
                in the project root.
        """
        if db_path is None:
            db_path = _DEFAULT_DB_PATH
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._create_table()

    def _create_table(self) -> None:
        """Create the candles table if it doesn't already exist."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS candles (
                symbol      TEXT    NOT NULL,
                timeframe   TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL,
                open        REAL    NOT NULL,
                high        REAL    NOT NULL,
                low         REAL    NOT NULL,
                close       REAL    NOT NULL,
                volume      INTEGER NOT NULL,
                spread      INTEGER NOT NULL,
                real_volume INTEGER NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
        """)
        self._conn.commit()

    def save(self, df: pd.DataFrame, symbol: str, timeframe: str) -> int:
        """Save candles to the database (upsert).

        If a candle with the same (symbol, timeframe, timestamp) already
        exists, it gets overwritten — this handles re-fetching the latest
        still-forming candle cleanly.

        Args:
            df: DataFrame with DatetimeIndex and OHLCV columns
                (as returned by fetch_candles).
            symbol: Trading pair, e.g. "EURUSD".
            timeframe: Candle period, e.g. "H1".

        Returns:
            Number of rows written.
        """
        if df.empty:
            return 0

        rows = []
        for ts, row in df.iterrows():
            rows.append((
                symbol.upper(),
                timeframe.upper(),
                ts.isoformat(),
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                int(row["volume"]),
                int(row["spread"]),
                int(row["real_volume"]),
            ))

        self._conn.executemany(
            """INSERT OR REPLACE INTO candles
               (symbol, timeframe, timestamp, open, high, low, close,
                volume, spread, real_volume)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self._conn.commit()
        return len(rows)

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> pd.DataFrame:
        """Load candles from the database.

        Args:
            symbol: Trading pair, e.g. "EURUSD".
            timeframe: Candle period, e.g. "H1".
            start: Only return candles at or after this time (inclusive).
            end: Only return candles at or before this time (inclusive).

        Returns:
            DataFrame matching the format from fetch_candles: DatetimeIndex
            named "time" with columns open/high/low/close/volume/spread/
            real_volume. Empty DataFrame (with correct columns) if no
            matching data.
        """
        query = "SELECT * FROM candles WHERE symbol = ? AND timeframe = ?"
        params: list = [symbol.upper(), timeframe.upper()]

        if start is not None:
            if isinstance(start, datetime):
                start = start.isoformat()
            query += " AND timestamp >= ?"
            params.append(start)

        if end is not None:
            if isinstance(end, datetime):
                end = end.isoformat()
            query += " AND timestamp <= ?"
            params.append(end)

        query += " ORDER BY timestamp ASC"

        rows = self._conn.execute(query, params).fetchall()

        columns = ["open", "high", "low", "close",
                    "volume", "spread", "real_volume"]

        if not rows:
            return pd.DataFrame(columns=columns)

        records = []
        for row in rows:
            # Schema: symbol, timeframe, timestamp, o, h, l, c, vol, spr, rvol
            records.append({
                "time": pd.Timestamp(row[2]),
                "open": row[3],
                "high": row[4],
                "low": row[5],
                "close": row[6],
                "volume": row[7],
                "spread": row[8],
                "real_volume": row[9],
            })

        df = pd.DataFrame(records)
        df.set_index("time", inplace=True)
        return df

    def latest_timestamp(self, symbol: str, timeframe: str) -> datetime | None:
        """Get the most recent candle timestamp for a symbol/timeframe.

        Returns:
            The latest timestamp as a datetime, or None if no data exists.
        """
        row = self._conn.execute(
            "SELECT MAX(timestamp) FROM candles WHERE symbol = ? AND timeframe = ?",
            (symbol.upper(), timeframe.upper()),
        ).fetchone()

        if row is None or row[0] is None:
            return None

        return pd.Timestamp(row[0]).to_pydatetime()

    def fetch_and_store(
        self,
        symbol: str,
        timeframe: str = "H1",
        num_candles: int = 500,
    ) -> pd.DataFrame:
        """Fetch candles from MT5, store them, and return the full dataset.

        Smart sync: if we already have data for this symbol/timeframe,
        fetches from the latest stored timestamp onward to avoid
        re-downloading everything. Falls back to a full fetch if no
        prior data exists.

        Args:
            symbol: Trading pair, e.g. "EURUSD".
            timeframe: Candle period, e.g. "H1".
            num_candles: How many candles to fetch if no prior data exists.
                When syncing incrementally, this caps how many new candles
                to request from the latest stored timestamp.

        Returns:
            Full DataFrame of all stored candles for this symbol/timeframe,
            including the newly fetched ones.
        """
        latest = self.latest_timestamp(symbol, timeframe)

        if latest is not None:
            df = fetch_candles(symbol, timeframe, num_candles, from_date=latest)
        else:
            df = fetch_candles(symbol, timeframe, num_candles)

        self.save(df, symbol, timeframe)
        return self.load(symbol, timeframe)

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
