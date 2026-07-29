"""State reconciliation — compares broker positions against the trade log.

On startup, asks the broker "what's my actual position?" and trusts
that over internal memory.  Orphaned positions (at broker but not in
log) get adopted; phantom positions (in log but not at broker) get
marked closed.  Prevents post-crash disasters.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from engine.account_state import AccountStateReader, Position
from engine.trade_store import TradeStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Discrepancy:
    """A single mismatch between broker and trade log."""

    kind: str      # "orphaned" or "phantom"
    ticket: int
    symbol: str
    detail: str


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of a reconciliation run."""

    broker_positions: int
    expected_open: int
    orphaned: list[Discrepancy]
    phantom: list[Discrepancy]
    adopted_count: int
    closed_count: int
    is_clean: bool
    first_run: bool
    timestamp: datetime


class Reconciler:
    """Compares broker positions against the trade log and resolves
    discrepancies by trusting the broker.

    Usage:
        reconciler = Reconciler(state_reader, trade_store)
        report = reconciler.run()
    """

    def __init__(
        self,
        state_reader: AccountStateReader,
        trade_store: TradeStore,
        magic_filter: Optional[int] = None,
    ):
        self._state_reader = state_reader
        self._trade_store = trade_store
        self._magic_filter = magic_filter

    def run(self) -> ReconciliationReport:
        """Run reconciliation: compare broker truth against the trade log.

        1. Fetch broker positions and trade log open trades.
        2. If magic_filter is set, only consider matching broker positions.
        3. Orphaned positions (broker has, log doesn't) → adopt into log.
        4. Phantom positions (log has, broker doesn't) → mark closed.
        5. Return a report summarizing what happened.
        """
        broker_positions = self._state_reader.get_positions()
        log_trades = self._trade_store.get_open_trades()

        # Determine if this is the first run (empty log)
        all_trades = self._trade_store.get_all_trades()
        first_run = len(all_trades) == 0

        # Apply magic filter if set
        if self._magic_filter is not None:
            broker_positions = [
                p for p in broker_positions
                if p.magic == self._magic_filter
            ]

        broker_tickets = {p.ticket for p in broker_positions}
        broker_by_ticket = {p.ticket: p for p in broker_positions}
        log_tickets = {t.ticket for t in log_trades}

        orphaned_tickets = broker_tickets - log_tickets
        phantom_tickets = log_tickets - broker_tickets

        orphaned: list[Discrepancy] = []
        phantom: list[Discrepancy] = []

        # --- Adopt orphaned positions ---
        for ticket in sorted(orphaned_tickets):
            pos = broker_by_ticket[ticket]
            self._trade_store.record_open(
                ticket=pos.ticket,
                symbol=pos.symbol,
                order_type=pos.type,
                volume=pos.volume,
                open_price=pos.price_open,
                open_time=pos.time_open.isoformat(),
                open_order_ticket=pos.ticket,
                open_deal_ticket=0,
                sl=pos.sl,
                tp=pos.tp,
                magic=pos.magic,
                comment=pos.comment,
                source="adopted",
            )
            disc = Discrepancy(
                kind="orphaned",
                ticket=pos.ticket,
                symbol=pos.symbol,
                detail=(
                    f"Broker position #{pos.ticket} {pos.symbol} not in "
                    f"trade log — adopted (source='adopted')"
                ),
            )
            orphaned.append(disc)
            logger.warning("%s", disc.detail)

        # --- Close phantom positions ---
        for ticket in sorted(phantom_tickets):
            trade = self._trade_store.get_trade(ticket)
            now = datetime.now(timezone.utc).isoformat()
            self._trade_store.record_close(
                ticket=ticket,
                close_price=0.0,
                close_time=now,
                close_order_ticket=0,
                close_deal_ticket=0,
                profit=0.0,
                closed_by="reconciler",
            )
            disc = Discrepancy(
                kind="phantom",
                ticket=ticket,
                symbol=trade.symbol,
                detail=(
                    f"Trade log has #{ticket} {trade.symbol} as open but "
                    f"broker does not — marked closed (closed_by='reconciler')"
                ),
            )
            phantom.append(disc)
            logger.warning("%s", disc.detail)

        is_clean = len(orphaned) == 0 and len(phantom) == 0

        if is_clean:
            logger.info(
                "Reconciliation clean: %d broker position(s), "
                "%d in trade log",
                len(broker_positions), len(log_trades),
            )
        else:
            logger.info(
                "Reconciliation done: %d adopted, %d closed",
                len(orphaned), len(phantom),
            )

        return ReconciliationReport(
            broker_positions=len(broker_positions),
            expected_open=len(log_trades),
            orphaned=orphaned,
            phantom=phantom,
            adopted_count=len(orphaned),
            closed_count=len(phantom),
            is_clean=is_clean,
            first_run=first_run,
            timestamp=datetime.now(timezone.utc),
        )
