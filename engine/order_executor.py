"""
Market order execution via the MT5 terminal.

Places BUY/SELL market orders and closes open positions, returning
frozen dataclasses with the outcome.  Includes dynamic fill-mode
detection, order_check() pre-validation, and retry with exponential
backoff on transient failures.

The executor does NOT own the MT5 connection lifecycle — the caller
connects first, the executor just sends orders.
"""

import logging
import time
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

ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
FILLING_FLAG_FOK = 1   # bit 0 in symbol_info().filling_mode
FILLING_FLAG_IOC = 2   # bit 1 in symbol_info().filling_mode

ORDER_TIME_GTC = 0
TRADE_RETCODE_DONE = 10009
ORDER_CHECK_RETCODE_OK = 0

RETRYABLE_RETCODES = {10004, 10006, 10012, 10013}
RETRY_BASE_DELAY = 0.5

DEFAULT_DEVIATION = 20
DEFAULT_MAGIC = 100000


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class OrderPreCheckError(RuntimeError):
    """order_check() rejected the request before it reached the server."""

    def __init__(self, retcode: int, comment: str):
        self.retcode = retcode
        self.comment = comment
        super().__init__(
            f"order_check failed: retcode={retcode}, comment='{comment}'"
        )


# ---------------------------------------------------------------------------
# Filling-mode detection (pure function — no MT5 dependency)
# ---------------------------------------------------------------------------

def _detect_filling_mode(filling_mode_flags: int) -> int:
    """Pick the best fill policy from the symbol's filling_mode bitmask.

    Prefers IOC (bit 1) over FOK (bit 0).  Raises RuntimeError if
    neither is supported.
    """
    if filling_mode_flags & FILLING_FLAG_IOC:
        return ORDER_FILLING_IOC
    if filling_mode_flags & FILLING_FLAG_FOK:
        return ORDER_FILLING_FOK
    raise RuntimeError(
        f"Symbol supports neither IOC nor FOK (filling_mode={filling_mode_flags})"
    )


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

    def _get_filling_mode(self, symbol: str) -> int:
        """Return the best filling mode for *symbol* via symbol_info()."""
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(
                f"mt5.symbol_info('{symbol}') returned None: "
                f"{mt5.last_error()}"
            )
        return _detect_filling_mode(info.filling_mode)

    def _send_order(self, request, max_retries, refresh_price_fn):
        """Check, send, and optionally retry an order request.

        Returns the raw ``mt5.order_send()`` result on success or after
        retries are exhausted.  Raises on pre-check failure or if the
        MT5 bridge returns None.
        """
        for attempt in range(max_retries + 1):
            # --- Pre-check ---
            check = mt5.order_check(request)
            if check is None:
                raise RuntimeError(
                    f"mt5.order_check() returned None: {mt5.last_error()}"
                )
            if check.retcode != ORDER_CHECK_RETCODE_OK:
                raise OrderPreCheckError(check.retcode, check.comment)

            # --- Send ---
            result = mt5.order_send(request)
            if result is None:
                raise RuntimeError(
                    f"mt5.order_send() returned None: {mt5.last_error()}"
                )

            if result.retcode == TRADE_RETCODE_DONE:
                return result

            # --- Retry? ---
            retries_left = max_retries - attempt
            if result.retcode in RETRYABLE_RETCODES and retries_left > 0:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    "Retryable failure retcode=%d, retrying in %.1fs "
                    "(%d left)",
                    result.retcode, delay, retries_left,
                )
                time.sleep(delay)
                request["price"] = refresh_price_fn()
                continue

            # Non-retryable or retries exhausted
            return result

        return result  # pragma: no cover — loop always returns

    def open_market_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        deviation: int = DEFAULT_DEVIATION,
        magic: int = DEFAULT_MAGIC,
        comment: str = "",
        max_retries: int = 3,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> OrderResult:
        """Place a market BUY or SELL order.

        Args:
            symbol: Instrument name, e.g. "EURUSD".
            order_type: "BUY" or "SELL" (case-insensitive).
            volume: Lot size, must be > 0.
            deviation: Max slippage in points.
            magic: Expert advisor identifier.
            comment: Free-text order comment.
            max_retries: Retry count on transient failures (default 3).
            stop_loss: Price distance for stop-loss (e.g. 0.0050).
                None disables. Must be > 0 if set.
            take_profit: Price distance for take-profit (e.g. 0.0100).
                None disables. Must be > 0 if set.

        Returns:
            OrderResult with success flag and fill details.

        Raises:
            ValueError: Bad symbol, order_type, volume, stop_loss,
                or take_profit.
            ConnectionError: MT5 not connected.
            RuntimeError: MT5 returned None for tick, symbol_info, or
                order_send.
            OrderPreCheckError: order_check() rejected the request.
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

        if stop_loss is not None and stop_loss <= 0:
            raise ValueError(f"stop_loss must be > 0, got {stop_loss}")
        if take_profit is not None and take_profit <= 0:
            raise ValueError(f"take_profit must be > 0, got {take_profit}")

        self._ensure_connected()

        # --- Detect filling mode ---
        filling_mode = self._get_filling_mode(symbol)

        # --- Get current price ---
        type_int = ORDER_TYPE_MAP[order_type_upper]
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(
                f"mt5.symbol_info_tick('{symbol}') returned None: "
                f"{mt5.last_error()}"
            )

        price = tick.ask if type_int == ORDER_TYPE_BUY else tick.bid

        # --- Compute SL/TP absolute prices ---
        sl_price = 0.0
        tp_price = 0.0
        if stop_loss is not None:
            sl_price = (price - stop_loss) if type_int == ORDER_TYPE_BUY else (price + stop_loss)
        if take_profit is not None:
            tp_price = (price + take_profit) if type_int == ORDER_TYPE_BUY else (price - take_profit)

        # --- Build request ---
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
            "type_filling": filling_mode,
        }
        if sl_price != 0.0:
            request["sl"] = sl_price
        if tp_price != 0.0:
            request["tp"] = tp_price

        sl_str = f", SL={sl_price:.5f}" if sl_price != 0.0 else ""
        tp_str = f", TP={tp_price:.5f}" if tp_price != 0.0 else ""
        logger.info(
            "Sending %s %s %.2f lots @ %.5f (deviation=%d, magic=%d%s%s)",
            order_type_upper, symbol, volume, price, deviation, magic,
            sl_str, tp_str,
        )

        # --- Price refresh closure for retries ---
        def refresh_price():
            t = mt5.symbol_info_tick(symbol)
            if t is None:
                raise RuntimeError(
                    f"mt5.symbol_info_tick('{symbol}') returned None: "
                    f"{mt5.last_error()}"
                )
            new_price = t.ask if type_int == ORDER_TYPE_BUY else t.bid
            # Recalculate SL/TP for the refreshed price
            if stop_loss is not None:
                request["sl"] = (new_price - stop_loss) if type_int == ORDER_TYPE_BUY else (new_price + stop_loss)
            if take_profit is not None:
                request["tp"] = (new_price + take_profit) if type_int == ORDER_TYPE_BUY else (new_price - take_profit)
            return new_price

        # --- Check, send, retry ---
        result = self._send_order(request, max_retries, refresh_price)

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
        max_retries: int = 3,
    ) -> OrderResult:
        """Close an open position by ticket number.

        Sends an opposite-direction market order for the full volume.

        Args:
            ticket: Position ticket to close.
            deviation: Max slippage in points.
            magic: Expert advisor identifier.
            comment: Free-text order comment.
            max_retries: Retry count on transient failures (default 3).

        Returns:
            OrderResult with success flag and fill details.

        Raises:
            ValueError: Bad ticket or position not found.
            ConnectionError: MT5 not connected.
            RuntimeError: MT5 returned None for tick, symbol_info, or
                order_send.
            OrderPreCheckError: order_check() rejected the request.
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

        # --- Detect filling mode ---
        filling_mode = self._get_filling_mode(position.symbol)

        # --- Get current price ---
        tick = mt5.symbol_info_tick(position.symbol)
        if tick is None:
            raise RuntimeError(
                f"mt5.symbol_info_tick('{position.symbol}') returned None: "
                f"{mt5.last_error()}"
            )

        # Closing a BUY means selling at bid; closing a SELL means buying at ask
        price = tick.bid if pos_type == ORDER_TYPE_BUY else tick.ask

        # --- Build request ---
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
            "type_filling": filling_mode,
            "position": ticket,
        }

        logger.info(
            "Closing #%d %s %s %.2f lots with %s @ %.5f",
            ticket, pos_label, position.symbol, position.volume,
            close_label, price,
        )

        # --- Price refresh closure for retries ---
        def refresh_price():
            t = mt5.symbol_info_tick(position.symbol)
            if t is None:
                raise RuntimeError(
                    f"mt5.symbol_info_tick('{position.symbol}') returned None: "
                    f"{mt5.last_error()}"
                )
            return t.bid if pos_type == ORDER_TYPE_BUY else t.ask

        # --- Check, send, retry ---
        result = self._send_order(request, max_retries, refresh_price)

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
