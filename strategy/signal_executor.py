"""Maps strategy signals to trade actions through the risk guard.

Receives a Signal (BUY/SELL/HOLD) and decides what to do:
- HOLD → nothing
- BUY/SELL with same-direction position → no-op
- BUY/SELL with opposite position → close then open (reversal)
- BUY/SELL with no position → open

Uses TradeStore as the position source (the bot's own ledger), not
AccountStateReader, so it only sees positions the bot opened and
works without an MT5 connection for position checks.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from engine.order_executor import OrderResult
from engine.risk_guard import RiskGuard
from engine.trade_store import TradeRecord, TradeStore
from strategy.ma_crossover import Signal

logger = logging.getLogger(__name__)

# Maps signal strings to order_type ints (matching order_executor constants)
_SIGNAL_TO_ORDER_TYPE = {"BUY": 0, "SELL": 1}
_ORDER_TYPE_LABELS = {0: "BUY", 1: "SELL"}


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of executing a signal."""

    action: str                          # opened_buy, opened_sell, reversed_to_buy,
                                         # reversed_to_sell, hold, no_op,
                                         # close_failed, open_blocked
    signal: str                          # original signal: "BUY"/"SELL"/"HOLD"
    symbol: str
    close_result: Optional[OrderResult]  # result of closing opposite position
    open_result: Optional[OrderResult]   # result of opening new position
    reason: str                          # human-readable explanation


class SignalExecutor:
    """Executes trade signals through the risk guard.

    One executor per symbol. Checks the trade store for existing
    positions and decides whether to open, close, reverse, or skip.
    """

    def __init__(self, risk_guard: RiskGuard, trade_store: TradeStore,
                 symbol: str, volume: float,
                 stop_loss: float | None = None,
                 take_profit: float | None = None):
        self._risk_guard = risk_guard
        self._trade_store = trade_store
        self._symbol = symbol
        self._volume = volume
        self._stop_loss = stop_loss
        self._take_profit = take_profit

    def _get_open_position(self) -> Optional[TradeRecord]:
        """Return the open position for this symbol, or None.

        If multiple open positions exist for the symbol (unexpected),
        logs a warning and returns the first.
        """
        all_open = self._trade_store.get_open_trades()
        matches = [t for t in all_open if t.symbol == self._symbol]

        if not matches:
            return None

        if len(matches) > 1:
            logger.warning(
                "Multiple open positions for %s (%d found), using first "
                "(ticket=%d)",
                self._symbol, len(matches), matches[0].ticket,
            )

        return matches[0]

    def execute(self, signal: Signal) -> ExecutionResult:
        """Map a signal to a trade action and execute it.

        Returns an ExecutionResult describing what happened.
        """
        sig = signal.signal

        # HOLD — do nothing
        if sig == "HOLD":
            logger.debug(
                "HOLD signal for %s — no action", self._symbol,
            )
            return ExecutionResult(
                action="hold",
                signal=sig,
                symbol=self._symbol,
                close_result=None,
                open_result=None,
                reason="Signal is HOLD, no action taken",
            )

        current_pos = self._get_open_position()
        desired_type = _SIGNAL_TO_ORDER_TYPE[sig]

        # Same-direction position already open — no-op
        if current_pos is not None and current_pos.order_type == desired_type:
            logger.debug(
                "%s signal for %s but already have %s position (ticket=%d) "
                "— no-op",
                sig, self._symbol, _ORDER_TYPE_LABELS[current_pos.order_type],
                current_pos.ticket,
            )
            return ExecutionResult(
                action="no_op",
                signal=sig,
                symbol=self._symbol,
                close_result=None,
                open_result=None,
                reason=f"Already have {_ORDER_TYPE_LABELS[current_pos.order_type]} "
                       f"position (ticket={current_pos.ticket})",
            )

        # Opposite position open — close first, then open new
        close_result = None
        if current_pos is not None:
            old_label = _ORDER_TYPE_LABELS[current_pos.order_type]
            logger.info(
                "Closing %s position (ticket=%d) for %s before opening %s",
                old_label, current_pos.ticket, self._symbol, sig,
            )
            close_result = self._risk_guard.close_position(current_pos.ticket)

            if not close_result.success:
                logger.warning(
                    "Failed to close %s position (ticket=%d) for %s — "
                    "aborting open. retcode=%d, comment='%s'",
                    old_label, current_pos.ticket, self._symbol,
                    close_result.retcode, close_result.comment,
                )
                return ExecutionResult(
                    action="close_failed",
                    signal=sig,
                    symbol=self._symbol,
                    close_result=close_result,
                    open_result=None,
                    reason=f"Failed to close {old_label} position "
                           f"(ticket={current_pos.ticket}): "
                           f"{close_result.comment}",
                )

        # Open new position
        sl_tp_kwargs: dict = {}
        if self._stop_loss is not None:
            sl_tp_kwargs["stop_loss"] = self._stop_loss
        if self._take_profit is not None:
            sl_tp_kwargs["take_profit"] = self._take_profit

        open_result = self._risk_guard.open_market_order(
            self._symbol, sig, self._volume, **sl_tp_kwargs,
        )

        if not open_result.success:
            action = "open_blocked"
            reason_prefix = "Risk guard blocked" if close_result is None else (
                "Closed opposite position but risk guard blocked"
            )
            logger.warning(
                "%s %s open for %s: %s",
                reason_prefix, sig, self._symbol, open_result.comment,
            )
            return ExecutionResult(
                action=action,
                signal=sig,
                symbol=self._symbol,
                close_result=close_result,
                open_result=open_result,
                reason=f"{reason_prefix} {sig} open: {open_result.comment}",
            )

        # Success
        if close_result is not None:
            action = f"reversed_to_{sig.lower()}"
            logger.info(
                "Reversed %s position to %s for %s (new ticket=%d)",
                _ORDER_TYPE_LABELS[current_pos.order_type], sig,
                self._symbol, open_result.order_ticket,
            )
        else:
            action = f"opened_{sig.lower()}"
            logger.info(
                "Opened %s position for %s (ticket=%d)",
                sig, self._symbol, open_result.order_ticket,
            )

        return ExecutionResult(
            action=action,
            signal=sig,
            symbol=self._symbol,
            close_result=close_result,
            open_result=open_result,
            reason=f"{'Reversed to' if close_result else 'Opened'} {sig}",
        )
