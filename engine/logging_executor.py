"""Logging wrapper around OrderExecutor that records trades in the trade log.

Delegates all order operations to the underlying executor, then writes
to TradeStore on success.  If the log write fails, the trade still
happened at the broker — we log an error and let the reconciler catch
it on next startup.
"""

import logging
from datetime import datetime, timezone

from engine.order_executor import ORDER_TYPE_BUY, OrderExecutor, OrderResult
from engine.trade_store import TradeStore

logger = logging.getLogger(__name__)


class LoggingOrderExecutor:
    """Wraps an OrderExecutor and records trades in a TradeStore.

    Usage:
        executor = LoggingOrderExecutor(OrderExecutor(conn), trade_store)
        result = executor.open_market_order("EURUSD", "BUY", 0.01)
    """

    def __init__(self, executor: OrderExecutor, trade_store: TradeStore):
        self._executor = executor
        self._trade_store = trade_store

    def open_market_order(self, symbol: str, order_type: str, volume: float,
                          **kwargs) -> OrderResult:
        """Place a market order and log it on success."""
        result = self._executor.open_market_order(
            symbol, order_type, volume, **kwargs
        )

        if result.success:
            # Compute absolute SL/TP from fill price and distances
            sl_dist = kwargs.get("stop_loss")
            tp_dist = kwargs.get("take_profit")
            sl_price = 0.0
            tp_price = 0.0
            if sl_dist is not None and sl_dist > 0:
                sl_price = (result.price - sl_dist) if result.order_type == ORDER_TYPE_BUY else (result.price + sl_dist)
            if tp_dist is not None and tp_dist > 0:
                tp_price = (result.price + tp_dist) if result.order_type == ORDER_TYPE_BUY else (result.price - tp_dist)

            try:
                self._trade_store.record_open(
                    ticket=result.order_ticket,
                    symbol=result.symbol,
                    order_type=result.order_type,
                    volume=result.volume,
                    open_price=result.price,
                    open_time=datetime.now(timezone.utc).isoformat(),
                    open_order_ticket=result.order_ticket,
                    open_deal_ticket=result.deal_ticket,
                    magic=kwargs.get("magic", 0),
                    comment=kwargs.get("comment", ""),
                    sl=sl_price,
                    tp=tp_price,
                )
            except Exception:
                logger.error(
                    "Failed to log open trade #%d in trade store — "
                    "reconciler will catch this on next startup",
                    result.order_ticket,
                    exc_info=True,
                )

        return result

    def close_position(self, ticket: int, **kwargs) -> OrderResult:
        """Close a position and log it on success."""
        result = self._executor.close_position(ticket, **kwargs)

        if result.success:
            try:
                self._trade_store.record_close(
                    ticket=ticket,
                    close_price=result.price,
                    close_time=datetime.now(timezone.utc).isoformat(),
                    close_order_ticket=result.order_ticket,
                    close_deal_ticket=result.deal_ticket,
                    profit=0.0,
                    closed_by="bot",
                )
            except Exception:
                logger.error(
                    "Failed to log close of trade #%d in trade store — "
                    "reconciler will catch this on next startup",
                    ticket,
                    exc_info=True,
                )

        return result
