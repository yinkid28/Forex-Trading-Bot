"""SQLite storage for the trade log.

Records every trade the bot opens and closes so the reconciler can
compare internal state against the broker on startup.  Separate from
candles.db — different concerns, different retention needs.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Default database location: trades.db in the project root.
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "trades.db"


@dataclass(frozen=True)
class TradeRecord:
    """A single row in the trade log — immutable snapshot."""

    ticket: int
    symbol: str
    order_type: int          # 0=BUY, 1=SELL
    volume: float
    open_price: float
    open_time: str           # ISO-8601
    open_order_ticket: int
    open_deal_ticket: int
    close_price: Optional[float]
    close_time: Optional[str]
    close_order_ticket: Optional[int]
    close_deal_ticket: Optional[int]
    profit: Optional[float]
    sl: float
    tp: float
    magic: int
    comment: str
    status: str              # "open" or "closed"
    source: str              # "bot" or "adopted"
    closed_by: Optional[str]  # "bot", "reconciler", or None


class TradeStore:
    """Stores and retrieves trade records in a local SQLite database.

    Usage:
        with TradeStore() as store:
            store.record_open(...)
            trades = store.get_open_trades()
    """

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            db_path = _DEFAULT_DB_PATH
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._create_table()

    def _create_table(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                ticket             INTEGER PRIMARY KEY,
                symbol             TEXT    NOT NULL,
                order_type         INTEGER NOT NULL,
                volume             REAL    NOT NULL,
                open_price         REAL    NOT NULL,
                open_time          TEXT    NOT NULL,
                open_order_ticket  INTEGER NOT NULL,
                open_deal_ticket   INTEGER NOT NULL,
                close_price        REAL,
                close_time         TEXT,
                close_order_ticket INTEGER,
                close_deal_ticket  INTEGER,
                profit             REAL,
                sl                 REAL    NOT NULL DEFAULT 0.0,
                tp                 REAL    NOT NULL DEFAULT 0.0,
                magic              INTEGER NOT NULL DEFAULT 0,
                comment            TEXT    NOT NULL DEFAULT '',
                status             TEXT    NOT NULL DEFAULT 'open',
                source             TEXT    NOT NULL DEFAULT 'bot',
                closed_by          TEXT
            )
        """)
        self._conn.commit()

    def record_open(
        self,
        ticket: int,
        symbol: str,
        order_type: int,
        volume: float,
        open_price: float,
        open_time: str,
        open_order_ticket: int,
        open_deal_ticket: int,
        sl: float = 0.0,
        tp: float = 0.0,
        magic: int = 0,
        comment: str = "",
        source: str = "bot",
    ) -> None:
        """Insert a new trade record. Idempotent — ignores duplicate tickets."""
        self._conn.execute(
            """INSERT OR IGNORE INTO trades
               (ticket, symbol, order_type, volume, open_price, open_time,
                open_order_ticket, open_deal_ticket, sl, tp, magic, comment,
                status, source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
            (ticket, symbol, order_type, volume, open_price, open_time,
             open_order_ticket, open_deal_ticket, sl, tp, magic, comment,
             source),
        )
        self._conn.commit()

    def record_close(
        self,
        ticket: int,
        close_price: float,
        close_time: str,
        close_order_ticket: int,
        close_deal_ticket: int,
        profit: float = 0.0,
        closed_by: str = "bot",
    ) -> None:
        """Mark an open trade as closed. Raises ValueError if not found or already closed."""
        cursor = self._conn.execute(
            """UPDATE trades
               SET close_price = ?, close_time = ?, close_order_ticket = ?,
                   close_deal_ticket = ?, profit = ?, status = 'closed',
                   closed_by = ?
               WHERE ticket = ? AND status = 'open'""",
            (close_price, close_time, close_order_ticket, close_deal_ticket,
             profit, closed_by, ticket),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            # Distinguish between "not found" and "already closed"
            existing = self._conn.execute(
                "SELECT status FROM trades WHERE ticket = ?", (ticket,)
            ).fetchone()
            if existing is None:
                raise ValueError(f"No trade found for ticket {ticket}")
            raise ValueError(
                f"Trade {ticket} is already closed (status='{existing[0]}')"
            )

    def _row_to_record(self, row: tuple) -> TradeRecord:
        return TradeRecord(
            ticket=row[0],
            symbol=row[1],
            order_type=row[2],
            volume=row[3],
            open_price=row[4],
            open_time=row[5],
            open_order_ticket=row[6],
            open_deal_ticket=row[7],
            close_price=row[8],
            close_time=row[9],
            close_order_ticket=row[10],
            close_deal_ticket=row[11],
            profit=row[12],
            sl=row[13],
            tp=row[14],
            magic=row[15],
            comment=row[16],
            status=row[17],
            source=row[18],
            closed_by=row[19],
        )

    def get_open_trades(self) -> list[TradeRecord]:
        """Return all trades with status='open', ordered by open_time."""
        rows = self._conn.execute(
            "SELECT * FROM trades WHERE status = 'open' ORDER BY open_time ASC"
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_trade(self, ticket: int) -> TradeRecord | None:
        """Return a single trade by ticket, or None if not found."""
        row = self._conn.execute(
            "SELECT * FROM trades WHERE ticket = ?", (ticket,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def get_all_trades(self) -> list[TradeRecord]:
        """Return all trades ordered by open_time."""
        rows = self._conn.execute(
            "SELECT * FROM trades ORDER BY open_time ASC"
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def has_ticket(self, ticket: int) -> bool:
        """Check whether a ticket exists in the log (open or closed)."""
        row = self._conn.execute(
            "SELECT 1 FROM trades WHERE ticket = ?", (ticket,)
        ).fetchone()
        return row is not None

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
