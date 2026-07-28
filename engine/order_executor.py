"""
Market order execution via the MT5 terminal.

Places BUY/SELL market orders and closes open positions, returning
frozen dataclasses with the outcome.  Designed as the minimal
execution layer — no pending orders, no pre-validation, no retry
logic.

The executor does NOT own the MT5 connection lifecycle — the caller
connects first, the executor just sends orders.
"""

import logging
from dataclasses import dataclass

import MetaTrader5 as mt5

from data.mt5_connection import MT5Connection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRADE_ACTION_DEAL = 1
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1

ORDER_TYPE_MAP = {"BUY": 0, "SELL": 1}
ORDER_TYPE_LABELS = {0: "BUY", 1: "SELL"}
OPPOSITE_TYPE = {0: 1, 1: 0}

ORDER_FILLING_IOC = 1
ORDER_TIME_GTC = 0
TRADE_RETCODE_DONE = 10009

DEFAULT_DEVIATION = 20
DEFAULT_MAGIC = 100000


# ---------------------------------------------------------------------------
# Dataclass (frozen — immutable result snapshot)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrderResult:
    success: bool
    retcode: int
    order_ticket: int
    deal_ticket: int
    symbol: str
    order_type: int
    volume: float
    price: float
    comment: str
    retcode_external: int


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class OrderExecutor:
    """Places market orders and closes positions via an MT5 connection.

    Does not manage the connection — caller must connect first.
    Raises on failure rather than returning ambiguous results.
    """

    def __init__(self, connection: MT5Connection):
        self._connection = connection

    def _ensure_connected(self):
        """Raise ConnectionError if the MT5 connection is down."""
        if not self._connection.is_connected:
            raise ConnectionError(
                "MT5 is not connected — connect before executing orders"
            )

    def open_market_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        deviation: int = DEFAULT_DEVIATION,
        magic: int = DEFAULT_MAGIC,
        comment: str = "",
    ) -> OrderResult:
        """Place a market BUY or SELL order.

        Args:
            symbol: Instrument name, e.g. "EURUSD".
            order_type: "BUY" or "SELL" (case-insensitive).
            volume: Lot size, must be > 0.
            deviation: Max slippage in points.
            magic: Expert advisor identifier.
            comment: Free-text order comment.

        Returns:
            OrderResult with success flag and fill details.

        Raises:
            ValueError: Bad symbol, order_type, or volume.
            ConnectionError: MT5 not connected.
            RuntimeError: MT5 returned None for tick or order_send.
        """
        # --- Validate inputs ---
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")

        order_type_upper = order_type.upper()
        if order_type_upper not in ORDER_TYPE_MAP:
            raise ValueError(
                f"order_type must be 'BUY' or 'SELL', got '{order_type}'"
            )

        if volume <= 0:
            raise ValueError(f"volume must be > 0, got {volume}")

        self._ensure_connected()

        # --- Get current price ---
        type_int = ORDER_TYPE_MAP[order_type_upper]
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(
                f"mt5.symbol_info_tick('{symbol}') returned None: "
                f"{mt5.last_error()}"
            )

        price = tick.ask if type_int == ORDER_TYPE_BUY else tick.bid

        # --- Build and send request ---
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": type_int,
            "price": price,
            "deviation": deviation,
            "magic": magic,
            "comment": comment,
            "type_time": ORDER_TIME_GTC,
            "type_filling": ORDER_FILLING_IOC,
        }

        logger.info(
            "Sending %s %s %.2f lots @ %.5f (deviation=%d, magic=%d)",
            order_type_upper, symbol, volume, price, deviation, magic,
        )

        result = mt5.order_send(request)
        if result is None:
            raise RuntimeError(
                f"mt5.order_send() returned None: {mt5.last_error()}"
            )

        # --- Build outcome ---
        order_result = OrderResult(
            success=result.retcode == TRADE_RETCODE_DONE,
            retcode=result.retcode,
            order_ticket=result.order,
            deal_ticket=result.deal,
            symbol=symbol,
            order_type=type_int,
            volume=result.volume,
            price=result.price,
            comment=result.comment,
            retcode_external=result.retcode_external,
        )

        if order_result.success:
            logger.info(
                "Filled %s %s %.2f lots @ %.5f — order #%d, deal #%d",
                order_type_upper, symbol, order_result.volume,
                order_result.price, order_result.order_ticket,
                order_result.deal_ticket,
            )
        else:
            logger.warning(
                "Rejected %s %s %.2f lots — retcode=%d, comment='%s'",
                order_type_upper, symbol, volume,
                order_result.retcode, order_result.comment,
            )

        return order_result

    def close_position(
        self,
        ticket: int,
        deviation: int = DEFAULT_DEVIATION,
        magic: int = DEFAULT_MAGIC,
        comment: str = "",
    ) -> OrderResult:
        """Close an open position by ticket number.

        Sends an opposite-direction market order for the full volume.

        Args:
            ticket: Position ticket to close.
            deviation: Max slippage in points.
            magic: Expert advisor identifier.
            comment: Free-text order comment.

        Returns:
            OrderResult with success flag and fill details.

        Raises:
            ValueError: Bad ticket or position not found.
            ConnectionError: MT5 not connected.
            RuntimeError: MT5 returned None for tick or order_send.
        """
        # --- Validate inputs ---
        if not isinstance(ticket, int) or ticket <= 0:
            raise ValueError(f"ticket must be a positive integer, got {ticket!r}")

        self._ensure_connected()

        # --- Look up position ---
        positions = mt5.positions_get(ticket=ticket)
        if positions is None or len(positions) == 0:
            raise ValueError(f"No open position found for ticket {ticket}")

        position = positions[0]
        pos_type = position.type
        close_type = OPPOSITE_TYPE[pos_type]
        pos_label = ORDER_TYPE_LABELS[pos_type]
        close_label = ORDER_TYPE_LABELS[close_type]

        # --- Get current price ---
        tick = mt5.symbol_info_tick(position.symbol)
        if tick is None:
            raise RuntimeError(
                f"mt5.symbol_info_tick('{position.symbol}') returned None: "
                f"{mt5.last_error()}"
            )

        # Closing a BUY means selling at bid; closing a SELL means buying at ask
        price = tick.bid if pos_type == ORDER_TYPE_BUY else tick.ask

        # --- Build and send request ---
        request = {
            "action": TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": close_type,
            "price": price,
            "deviation": deviation,
            "magic": magic,
            "comment": comment,
            "type_time": ORDER_TIME_GTC,
            "type_filling": ORDER_FILLING_IOC,
            "position": ticket,
        }

        logger.info(
            "Closing #%d %s %s %.2f lots with %s @ %.5f",
            ticket, pos_label, position.symbol, position.volume,
            close_label, price,
        )

        result = mt5.order_send(request)
        if result is None:
            raise RuntimeError(
                f"mt5.order_send() returned None: {mt5.last_error()}"
            )

        # --- Build outcome ---
        order_result = OrderResult(
            success=result.retcode == TRADE_RETCODE_DONE,
            retcode=result.retcode,
            order_ticket=result.order,
            deal_ticket=result.deal,
            symbol=position.symbol,
            order_type=close_type,
            volume=result.volume,
            price=result.price,
            comment=result.comment,
            retcode_external=result.retcode_external,
        )

        if order_result.success:
            logger.info(
                "Closed #%d %s %s %.2f lots @ %.5f — order #%d, deal #%d",
                ticket, pos_label, position.symbol, order_result.volume,
                order_result.price, order_result.order_ticket,
                order_result.deal_ticket,
            )
        else:
            logger.warning(
                "Close rejected #%d %s %s — retcode=%d, comment='%s'",
                ticket, pos_label, position.symbol,
                order_result.retcode, order_result.comment,
            )

        return order_result
