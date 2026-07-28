"""
Read-only account and position state from the MT5 terminal.

Queries MT5 for current account metrics and open positions, returning
frozen dataclasses that prevent accidental mutation.  Designed to be
used by the trading engine before placing or managing orders.

The reader does NOT own the MT5 connection lifecycle — the caller
connects first, the reader just reads.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import MetaTrader5 as mt5

from data.mt5_connection import MT5Connection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

POSITION_TYPE_LABELS = {0: "BUY", 1: "SELL"}


def position_type_label(position_type: int) -> str:
    """Human-readable label for a position type integer."""
    return POSITION_TYPE_LABELS.get(position_type, f"UNKNOWN({position_type})")


# ---------------------------------------------------------------------------
# Dataclasses (all frozen — read-only snapshots)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccountInfo:
    login: int
    server: str
    currency: str
    balance: float
    equity: float
    margin: float
    margin_free: float
    profit: float
    leverage: int


@dataclass(frozen=True)
class Position:
    ticket: int
    symbol: str
    type: int
    volume: float
    price_open: float
    price_current: float
    profit: float
    sl: float
    tp: float
    time_open: datetime
    magic: int
    comment: str


@dataclass(frozen=True)
class AccountSnapshot:
    account: AccountInfo
    positions: list[Position]
    timestamp: datetime


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

class AccountStateReader:
    """Reads account info and open positions from an MT5 connection.

    Does not manage the connection — caller must connect first.
    Raises on failure rather than returning stale data.
    """

    def __init__(self, connection: MT5Connection):
        self._connection = connection

    def _ensure_connected(self):
        """Raise ConnectionError if the MT5 connection is down."""
        if not self._connection.is_connected:
            raise ConnectionError(
                "MT5 is not connected — connect before reading account state"
            )

    def get_account_info(self) -> AccountInfo:
        """Fetch current account metrics from MT5."""
        self._ensure_connected()
        info = mt5.account_info()
        if info is None:
            raise RuntimeError(
                f"mt5.account_info() returned None: {mt5.last_error()}"
            )
        return AccountInfo(
            login=info.login,
            server=info.server,
            currency=info.currency,
            balance=info.balance,
            equity=info.equity,
            margin=info.margin,
            margin_free=info.margin_free,
            profit=info.profit,
            leverage=info.leverage,
        )

    def get_positions(self) -> list[Position]:
        """Fetch all open positions from MT5."""
        self._ensure_connected()
        raw = mt5.positions_get()
        if raw is None:
            raise RuntimeError(
                f"mt5.positions_get() returned None: {mt5.last_error()}"
            )
        positions = []
        for p in raw:
            positions.append(Position(
                ticket=p.ticket,
                symbol=p.symbol,
                type=p.type,
                volume=p.volume,
                price_open=p.price_open,
                price_current=p.price_current,
                profit=p.profit,
                sl=p.sl,
                tp=p.tp,
                time_open=datetime.fromtimestamp(p.time, tz=timezone.utc),
                magic=p.magic,
                comment=p.comment,
            ))
        return positions

    def get_snapshot(self) -> AccountSnapshot:
        """Fetch account info + all positions as a single snapshot."""
        account = self.get_account_info()
        positions = self.get_positions()
        return AccountSnapshot(
            account=account,
            positions=positions,
            timestamp=datetime.now(timezone.utc),
        )

    def reconcile(self) -> AccountSnapshot:
        """Fetch a snapshot and log a human-readable summary.

        Intended for startup: confirms what the broker actually sees
        before the engine starts making decisions.
        """
        snapshot = self.get_snapshot()
        acct = snapshot.account

        logger.info(
            "Account %d @ %s | Balance: %.2f %s | Equity: %.2f | "
            "Margin: %.2f | Free: %.2f | Leverage: 1:%d",
            acct.login, acct.server, acct.balance, acct.currency,
            acct.equity, acct.margin, acct.margin_free, acct.leverage,
        )

        if snapshot.positions:
            total_profit = sum(p.profit for p in snapshot.positions)
            logger.info(
                "%d open position(s), floating P/L: %.2f %s",
                len(snapshot.positions), total_profit, acct.currency,
            )
            for pos in snapshot.positions:
                logger.info(
                    "  #%d %s %s %.2f lots @ %.5f → %.5f | P/L: %.2f | "
                    "SL: %.5f TP: %.5f",
                    pos.ticket,
                    position_type_label(pos.type),
                    pos.symbol,
                    pos.volume,
                    pos.price_open,
                    pos.price_current,
                    pos.profit,
                    pos.sl,
                    pos.tp,
                )
        else:
            logger.info("No open positions.")

        return snapshot
